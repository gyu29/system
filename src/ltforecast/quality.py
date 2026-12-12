"""Automated data-quality checks run on every refresh (plan 1.4)."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from ltforecast.config import Config
from ltforecast.pit.asof import add_usable_from, trading_calendar
from ltforecast.store import Store


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # pass | warn | fail | skip (not evaluated: neither a pass nor a failure)
    detail: str


def _result(name: str, ok: bool, detail: str, *, severity: str = "fail") -> CheckResult:
    return CheckResult(name, "pass" if ok else severity, detail)


def check_no_future_available(fund: pl.DataFrame, macro: pl.DataFrame, today: dt.date) -> CheckResult:
    early = fund.filter(pl.col("available_date") < pl.col("fiscal_period_end")).height
    future = fund.filter(pl.col("available_date") > today).height
    macro_early = macro.filter(pl.col("available_date") < pl.col("observation_date")).height
    ok = early == future == macro_early == 0
    return _result(
        "no_future_available_date",
        ok,
        f"filed before period end: {early}, filed after today: {future}, macro released before observed: {macro_early}",
    )


def check_price_jumps(prices: pl.DataFrame, max_move: float) -> CheckResult:
    """Daily total-return moves beyond max_move on days with no split or dividend."""
    jumps = prices.filter(
        (pl.col("ret").abs() > max_move) & (pl.col("split_factor") == 1.0) & (pl.col("dividend") == 0.0)
    )
    frac = jumps.height / max(prices.height, 1)
    sample = jumps.sort(pl.col("ret").abs(), descending=True).head(5).select("security_id", "date", "ret").rows()
    return _result("price_jumps", frac < 1e-4, f"{jumps.height} moves > {max_move:.0%} without action; top: {sample}", severity="warn")


def check_split_consistency(prices: pl.DataFrame, tol: float = 0.01) -> CheckResult:
    """close_unadj/close may only change on split days; otherwise the split adjustment is broken."""
    ratio = (pl.col("close_unadj") / pl.col("close"))
    bad = (
        prices.sort("security_id", "date")
        .with_columns((ratio / ratio.shift(1) - 1).over("security_id").abs().alias("drift"))
        .filter((pl.col("drift") > tol) & (pl.col("split_factor") == 1.0))
    )
    return _result("split_consistency", bad.height == 0, f"{bad.height} unexplained adjustment-ratio changes", severity="warn")


def check_share_basis(fund: pl.DataFrame, prices: pl.DataFrame, max_err: float = math.log(1.5)) -> CheckResult:
    """SF1 share counts must be on the share basis of their own filing date (every split with ex-date
    before `available_date`), not restated for later splits: the feature helpers
    (`features.investment.split_adjusted_context`, `features.earnings.split_adjusted_eps_context`) rely on it.

    For consecutive first-filed ARQ `sharesbas` values of a security, filed on F_prev < F, with splits of
    combined factor k != 1 dated in [F_prev, F), the raw ratio r = sharesbas(F) / sharesbas(F_prev) should
    be about k. Fails when the median |log(r / k)| over those split events exceeds `max_err`: r of about 1
    means the vendor restates counts, every split-adjusted share and EPS feature is then wrong, and the
    split division in those helpers must go before anything is trained or scored. Skips when no split
    falls between two filings."""
    counts = (
        fund.lazy()
        .filter((pl.col("dimension") == "ARQ") & (pl.col("metric") == "sharesbas") & (pl.col("value") > 0))
        .sort("security_id", "fiscal_period_end", "available_date")
        .group_by("security_id", "fiscal_period_end", maintain_order=True)
        .first()
        .select("security_id", "available_date", "value")
        .sort("security_id", "available_date")
        .with_columns(
            pl.col("available_date").shift(1).over("security_id").alias("prev_date"),
            pl.col("value").shift(1).over("security_id").alias("prev_value"),
        )
        .drop_nulls("prev_date")
        .collect()
    )
    splits = (
        prices.lazy()
        .filter(pl.col("split_factor").is_not_null() & (pl.col("split_factor") != 1.0))
        .select("security_id", pl.col("date").alias("split_date"), "split_factor")
        .sort("security_id", "split_date")
        .with_columns(pl.col("split_factor").log().cum_sum().over("security_id").alias("_cum"))
        .collect()
    )

    def cum_before(df: pl.DataFrame, on: str, name: str) -> pl.DataFrame:
        return (
            df.sort("security_id", on)
            .join_asof(splits.select("security_id", "split_date", "_cum"), left_on=on, right_on="split_date",
                       by="security_id", strategy="backward", allow_exact_matches=False, check_sortedness=False)
            .with_columns(pl.col("_cum").fill_null(0.0).alias(name))
            .drop("split_date", "_cum")
        )

    events = (
        cum_before(cum_before(counts, "available_date", "_now"), "prev_date", "_prev")
        .with_columns((pl.col("_now") - pl.col("_prev")).alias("log_k"))
        .filter(pl.col("log_k").abs() > 1e-9)
        .with_columns(((pl.col("value") / pl.col("prev_value")).log() - pl.col("log_k")).abs().alias("err"))
    )
    if events.height == 0:
        return CheckResult("share_basis", "skip", "no split between two consecutive ARQ filings")
    med = float(events["err"].median())
    return _result(
        "share_basis", med <= max_err,
        f"{events.height} split events; median |log(shares ratio / split factor)| = {med:.3f} (limit {max_err:.3f})",
        severity="fail",
    )


def check_marketcap_unit(mcap: pl.DataFrame, prices: pl.DataFrame, fund: pl.DataFrame, unit: float,
                         max_err: float = math.log(2.0), max_filing_age_days: int = 120) -> CheckResult:
    """Vendor assumption 1: DAILY.marketcap x `universe.marketcap_unit` is market cap in dollars.

    At each month-end close, compares `market_cap` with close_unadj x the latest first-filed ARQ
    `sharesbas` filed within `max_filing_age_days`. The median log ratio is the implied unit error
    (a split between filing and date, or a second share class, moves single rows, not the median).
    Fails when |median| > `max_err`: a wrong unit shifts the $300M universe floor by that factor."""
    shares = (
        fund.filter((pl.col("dimension") == "ARQ") & (pl.col("metric") == "sharesbas") & (pl.col("value") > 0))
        .sort("security_id", "fiscal_period_end", "available_date")
        .group_by("security_id", "fiscal_period_end", maintain_order=True).first()
        .select("security_id", "available_date", pl.col("value").alias("shares"))
        .sort("security_id", "available_date")
    )
    month_ends = (
        prices.select("security_id", "date", "close_unadj")
        .filter(pl.col("date") == pl.col("date").max().over(pl.col("date").dt.truncate("1mo")))
    )
    rows = (
        month_ends.join(mcap.select("security_id", "date", "market_cap"), on=["security_id", "date"])
        .sort("security_id", "date")
        .join_asof(shares, left_on="date", right_on="available_date", by="security_id", strategy="backward",
                   tolerance=f"{max_filing_age_days}d", check_sortedness=False)
        .filter((pl.col("shares") > 0) & (pl.col("close_unadj") > 0) & (pl.col("market_cap") > 0))
        .select((pl.col("market_cap") / (pl.col("close_unadj") * pl.col("shares"))).log().alias("err"))
    )
    if rows.height == 0:
        return CheckResult("marketcap_unit", "skip", "no month-end with a market cap, a price and a recent share count")
    med = float(rows["err"].median())
    return _result(
        "marketcap_unit", abs(med) <= max_err,
        f"{rows.height} stock-months; market cap / (price x shares) median {math.exp(med):.3g} "
        f"(1 = unit right; marketcap_unit={unit:g}, limit x{math.exp(max_err):g})",
    )


def check_volume_split_basis(prices: pl.DataFrame, window: int = 20, min_days: int = 10,
                             min_events: int = 5) -> CheckResult:
    """Vendor assumption 2: SEP.volume is split-adjusted like SEP.close, so close x volume is dollar volume.

    Around each split (split_factor k != 1), the median close x volume over the `window` trading days
    before and after the ex-date is compared: dollar volume is continuous when both are adjusted, and
    jumps by k when volume is not. r = log(after / before) / log(k) is about 0 or about +-1 (either
    split-ratio convention). Fails when the median |r| over events is > 0.5 with at least `min_events`
    events (warns on fewer): ADV, the universe's $1M floor, amihud and turnover all read close x volume."""
    p = (
        prices.select("security_id", "date", "split_factor", (pl.col("close") * pl.col("volume")).alias("dv"))
        .sort("security_id", "date")
        .with_columns(pl.int_range(pl.len()).over("security_id").alias("i"))
    )
    events = p.filter(pl.col("split_factor").is_not_null() & (pl.col("split_factor") > 0)
                      & ((pl.col("split_factor") - 1.0).abs() > 1e-9))
    if events.height == 0:
        return CheckResult("volume_split_basis", "skip", "no split in the price history")
    win = (
        events.select("security_id", pl.col("i").alias("ev_i"), "split_factor")
        .join(p.select("security_id", "i", "dv"), on="security_id")
        .filter(((pl.col("i") - pl.col("ev_i")).abs() <= window) & (pl.col("i") != pl.col("ev_i"))
                & (pl.col("dv") > 0))
        .with_columns((pl.col("i") > pl.col("ev_i")).alias("after"))
        .group_by("security_id", "ev_i", "split_factor")
        .agg(pl.col("dv").filter(~pl.col("after")).median().alias("pre"),
             pl.col("dv").filter(~pl.col("after")).len().alias("n_pre"),
             pl.col("dv").filter(pl.col("after")).median().alias("post"),
             pl.col("dv").filter(pl.col("after")).len().alias("n_post"))
        .filter((pl.col("n_pre") >= min_days) & (pl.col("n_post") >= min_days))
        .select(((pl.col("post") / pl.col("pre")).log() / pl.col("split_factor").log()).abs().alias("r"))
    )
    if win.height == 0:
        return CheckResult("volume_split_basis", "skip", f"no split with {min_days}+ traded days on both sides")
    med = float(win["r"].median())
    detail = (f"{win.height} splits; median |log(dollar volume after / before) / log(split)| = {med:.2f} "
              f"(0 = volume split-adjusted, 1 = not; limit 0.5)")
    if med <= 0.5:
        return CheckResult("volume_split_basis", "pass", detail)
    return CheckResult("volume_split_basis", "fail" if win.height >= min_events else "warn", detail)


def check_actions(actions: pl.DataFrame | None, securities: pl.DataFrame, universe: pl.DataFrame,
                  performance: tuple[str, ...], merger: tuple[str, ...], max_unmatched: float = 0.05,
                  max_unclassified: float = 0.5) -> CheckResult:
    """Vendor assumption 3: ACTIONS rows use the tickers of TICKERS(table=SEP), and delisting codes are
    the ones `config/universe.yaml` classifies.

    - unmatched: split and dividend rows whose ticker is not a SEP ticker, or that fall outside that
      ticker's [first_price_date, last_price_date] (a reused ticker attributes them to the wrong company).
    - unclassified: universe members that were delisted with a reason that is neither a performance nor
      a merger code. They get `unknown_as` (performance: -30%); a renamed merger code would charge
      -30% to every takeover and bias every label that contains one.
    Fails when unmatched > `max_unmatched` or unclassified > `max_unclassified`; warns above a fifth of
    each limit. Skips without raw ACTIONS."""
    if actions is None:
        return CheckResult("actions_coverage", "skip", "no raw ACTIONS table")
    sec = securities.select("ticker", "first_price_date", "last_price_date")
    corp = actions.filter(pl.col("action").is_in(["split", "dividend"])).select("ticker", "date")
    joined = corp.join(sec, on="ticker", how="left")
    unmatched = joined.filter(
        pl.col("first_price_date").is_null()
        | (pl.col("date") < pl.col("first_price_date")) | (pl.col("date") > pl.col("last_price_date"))
    ).height
    u_frac = unmatched / max(corp.height, 1)

    members = universe.filter("in_universe").select("security_id").unique()
    delisted = securities.join(members, on="security_id").filter(pl.col("delisted_date").is_not_null())
    known = (*performance, *merger)
    odd = delisted.filter(pl.col("delist_reason").is_null() | ~pl.col("delist_reason").is_in(known))
    c_frac = odd.height / max(delisted.height, 1)
    codes = odd.group_by(pl.col("delist_reason").fill_null("(none)")).len().sort("len", descending=True).head(5).rows()
    detail = (f"split/dividend rows not matching a listed SEP ticker: {unmatched} of {corp.height} ({u_frac:.1%}, "
              f"limit {max_unmatched:.0%}); delisted universe members without a classified reason: {odd.height} of "
              f"{delisted.height} ({c_frac:.1%}, limit {max_unclassified:.0%}) {codes}")
    if u_frac > max_unmatched or c_frac > max_unclassified:
        return CheckResult("actions_coverage", "fail", detail)
    if u_frac > max_unmatched / 5 or c_frac > max_unclassified / 5:
        return CheckResult("actions_coverage", "warn", detail)
    return CheckResult("actions_coverage", "pass", detail)


def check_sector_coverage(universe: pl.DataFrame, securities: pl.DataFrame, max_missing: float = 0.05) -> CheckResult:
    """Vendor assumption 4 (sector is current-only, not point-in-time) cannot be tested from one snapshot.
    This only measures how many universe stock-months have no sector at all: those get no within-sector
    ranks and fall back to the date mean in the sector-neutral benchmark. Warns above `max_missing`."""
    m = universe.filter("in_universe").select("security_id").join(securities.select("security_id", "sector"),
                                                                    on="security_id", how="left")
    frac = m["sector"].is_null().mean() if m.height else 0.0
    return _result("sector_coverage", frac <= max_missing,
                   f"{frac:.1%} of universe stock-months have no sector (limit {max_missing:.0%}); sectors are the "
                   "vendor's current classification applied to all history", severity="warn")


def universe_counts(universe: pl.DataFrame) -> pl.DataFrame:
    return universe.group_by("date").agg(pl.col("in_universe").sum().alias("n")).sort("date")


def check_universe_counts(universe: pl.DataFrame, max_change: float) -> CheckResult:
    # Months before the universe first has members are ADV/history warm-up, not a vendor coverage change.
    counts = (
        universe_counts(universe)
        .filter((pl.col("n") > 0).cum_max())
        .with_columns((pl.col("n") / pl.col("n").shift(1) - 1).alias("chg"))
    )
    jumps = counts.filter(pl.col("chg").abs() > max_change)
    return _result(
        "universe_count_stability",
        jumps.is_empty(),
        f"{jumps.height} months with |count change| > {max_change:.0%}: {jumps.select('date', 'n', 'chg').head(5).rows()}",
    )


def check_universe_size(universe: pl.DataFrame, lo: int = 2000, hi: int = 3500) -> CheckResult:
    counts = universe_counts(universe)["n"]
    med = counts.median() if counts.len() else 0
    return _result("universe_size", lo <= med <= hi, f"median {med:.0f} stocks/month (expected {lo}-{hi})", severity="warn")


def check_delisted_present(universe: pl.DataFrame, securities: pl.DataFrame) -> CheckResult:
    members = universe.filter("in_universe").select("security_id").unique()
    delisted = members.join(securities.filter(pl.col("delisted_date").is_not_null()), on="security_id").height
    frac = delisted / max(members.height, 1)
    return _result("delisted_present", delisted > 0, f"{delisted} of {members.height} universe members later delisted ({frac:.0%})")


def coverage_report(universe: pl.DataFrame, fund: pl.DataFrame, calendar: pl.Series, lag: int) -> pl.DataFrame:
    """Per year: universe size and % of members with market cap, ADV and a quarterly filing in the last 120 days."""
    members = universe.filter("in_universe")
    filings = add_usable_from(
        fund.filter(pl.col("dimension") == "ARQ").select("security_id", "available_date").unique(), calendar, lag
    ).drop_nulls("usable_from")
    with_filing = members.sort("security_id", "date").join_asof(
        filings.sort("security_id", "usable_from").select("security_id", "usable_from"),
        left_on="date",
        right_on="usable_from",
        by="security_id",
        strategy="backward",
        tolerance="120d",
        check_sortedness=False,
    )
    return (
        with_filing.group_by(pl.col("date").dt.year().alias("year"))
        .agg(
            pl.len().alias("member_months"),
            pl.col("market_cap").is_not_null().mean().alias("pct_market_cap"),
            pl.col("adv").is_not_null().mean().alias("pct_adv"),
            pl.col("usable_from").is_not_null().mean().alias("pct_recent_10q"),
        )
        .sort("year")
    )


def spot_check_sample(prices: pl.DataFrame, securities: pl.DataFrame, n: int = 20, seed: int = 0) -> pl.DataFrame:
    """Random (ticker, date, close) rows to compare by hand against an independent source."""
    ids = prices.select("security_id").unique().sample(min(n, prices["security_id"].n_unique()), seed=seed)
    return (
        prices.join(ids, on="security_id")
        .group_by("security_id")
        .agg(pl.all().sample(1, seed=seed).first())
        .join(securities.select("security_id", "ticker"), on="security_id")
        .select("ticker", "date", "close_unadj", "close", "adj_close", "volume")
        .sort("ticker")
    )


def run_all(store: Store, cfg: Config, report_dir: Path | None = None, *, today: dt.date | None = None
            ) -> list[CheckResult]:
    """Every data-quality check. `today` (default: the clock) bounds "filed after today"; the CLI and the
    monthly job pass their own clock."""
    prices = store.scan("prices_daily").collect()
    securities = store.scan("securities").collect()
    fund = store.scan("fundamentals_pit").collect()
    macro = store.scan("macro_pit").collect()
    universe = store.scan("universe").collect()
    mcap = store.scan("marketcap_daily").collect()
    raw_actions = store.raw_path("sharadar", "ACTIONS")
    actions = pl.read_parquet(raw_actions, columns=["ticker", "date", "action"]) if raw_actions.exists() else None
    q = cfg.quality

    results = [
        check_no_future_available(fund, macro, today or dt.date.today()),
        check_price_jumps(prices, q.max_daily_move_without_action),
        check_split_consistency(prices),
        check_share_basis(fund, prices),
        check_marketcap_unit(mcap, prices, fund, cfg.universe.marketcap_unit),
        check_volume_split_basis(prices),
        check_actions(actions, securities, universe, tuple(cfg.delisting.performance_actions),
                      tuple(cfg.delisting.merger_actions)),
        check_sector_coverage(universe, securities),
        check_universe_counts(universe, q.max_monthly_count_change),
        check_universe_size(universe),
        check_delisted_present(universe, securities),
    ]

    report_dir = report_dir or store.root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    coverage_report(universe, fund, trading_calendar(prices), cfg.pit.fundamental_lag_trading_days).write_csv(
        report_dir / "coverage.csv"
    )
    spot_check_sample(prices, securities).write_csv(report_dir / "spot_check.csv")
    return results

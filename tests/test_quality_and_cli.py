import datetime as dt

import polars as pl
import pytest
from typer.testing import CliRunner

from ltforecast import quality
from ltforecast.cli import app
from ltforecast.store import Store

d = dt.date


def test_universe_count_drop_fails():
    u = pl.DataFrame({
        "date": [d(2020, 1, 31)] * 10 + [d(2020, 2, 28)] * 10,
        "security_id": list(range(10)) * 2,
        "in_universe": [True] * 10 + [True] * 5 + [False] * 5,
    })
    assert quality.check_universe_counts(u, 0.10).status == "fail"
    assert quality.check_universe_counts(u.filter(pl.col("date") == d(2020, 1, 31)), 0.10).status == "pass"


def test_universe_count_warm_up_months_are_ignored():
    # empty first month (ADV window not yet filled), then a stable universe: not a coverage jump
    u = pl.DataFrame({
        "date": [d(2020, 1, 31)] * 10 + [d(2020, 2, 28)] * 10 + [d(2020, 3, 31)] * 10,
        "security_id": list(range(10)) * 3,
        "in_universe": [False] * 10 + [True] * 20,
    })
    assert quality.check_universe_counts(u, 0.10).status == "pass"
    # a universe that later empties out still fails
    gone = u.with_columns(pl.when(pl.col("date") == d(2020, 3, 31)).then(False).otherwise(pl.col("in_universe")).alias("in_universe"))
    assert quality.check_universe_counts(gone, 0.10).status == "fail"


def test_price_jump_without_action_is_flagged():
    p = pl.DataFrame({
        "security_id": [1, 1, 2], "date": [d(2020, 1, 2), d(2020, 1, 3), d(2020, 1, 3)],
        "ret": [None, 0.9, 0.9], "split_factor": [1.0, 1.0, 2.0], "dividend": [0.0, 0.0, 0.0],
    })
    r = quality.check_price_jumps(p, 0.5)
    assert r.status == "warn" and r.detail.startswith("1 moves")


def test_filing_before_period_end_fails():
    fund = pl.DataFrame({"fiscal_period_end": [d(2020, 3, 31)], "available_date": [d(2020, 3, 1)]})
    macro = pl.DataFrame({"observation_date": [d(2020, 1, 1)], "available_date": [d(2020, 2, 15)]})
    assert quality.check_no_future_available(fund, macro, d(2026, 1, 1)).status == "fail"


def _share_frames(counts: list[float], split_day: dt.date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Security 1 files ARQ sharesbas on 2020-02-14, 05-15, 08-14 (and an amendment of the first, ignored);
    it splits 2:1 on `split_day`."""
    filed = [d(2020, 2, 14), d(2020, 5, 15), d(2020, 8, 14), d(2020, 9, 30)]
    periods = [d(2019, 12, 31), d(2020, 3, 31), d(2020, 6, 30), d(2019, 12, 31)]
    fund = pl.DataFrame({
        "security_id": [1] * 5, "dimension": ["ARQ"] * 4 + ["ART"], "metric": ["sharesbas"] * 5,
        "fiscal_period_end": periods + [d(2020, 3, 31)], "available_date": filed + [d(2020, 5, 15)],
        "value": [*counts, 999.0, 5.0],
    })
    prices = pl.DataFrame({
        "security_id": [1, 1, 1], "date": [d(2020, 1, 2), split_day, d(2020, 9, 1)], "split_factor": [1.0, 2.0, 1.0],
    })
    return fund, prices


@pytest.mark.parametrize(
    ("counts", "split_day", "status"),
    [
        ([100.0, 100.0, 210.0], d(2020, 6, 1), "pass"),   # split between the 2nd and 3rd filing, in the 3rd count
        ([100.0, 200.0, 210.0], d(2020, 4, 15), "pass"),  # split after a period end, before its filing: in that count
        ([100.0, 100.0, 210.0], d(2020, 5, 15), "pass"),  # split on a filing day: not yet in that day's count
        ([100.0, 100.0, 105.0], d(2020, 6, 1), "fail"),   # restated for the split: ratio 1.05, not 2
        ([200.0, 200.0, 210.0], d(2020, 6, 1), "fail"),   # earlier count restated to the later basis
    ],
)
def test_share_basis_check(counts, split_day, status):
    fund, prices = _share_frames(counts, split_day)
    r = quality.check_share_basis(fund, prices)
    assert r.status == status, r.detail
    assert r.detail.startswith("1 split events")


def test_share_basis_check_skips_without_splits():
    fund, prices = _share_frames([100.0, 100.0, 105.0], d(2020, 6, 1))
    r = quality.check_share_basis(fund, prices.with_columns(pl.lit(1.0).alias("split_factor")))
    assert r.status == "skip"



# vendor assumptions 1-4 ---------------------------------------------------------------------------

def _mcap_frames(unit_scale: float) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Security 1 trades at $10 with 1e6 shares filed 2020-02-14; market cap is $1e7 x unit_scale."""
    days = [d(2020, 3, 31), d(2020, 4, 30), d(2020, 5, 29)]
    prices = pl.DataFrame({"security_id": [1] * 3, "date": days, "close_unadj": [10.0] * 3})
    mcap = pl.DataFrame({"security_id": [1] * 3, "date": days, "market_cap": [1e7 * unit_scale] * 3})
    fund = pl.DataFrame({"security_id": [1], "dimension": ["ARQ"], "metric": ["sharesbas"],
                         "fiscal_period_end": [d(2019, 12, 31)], "available_date": [d(2020, 2, 14)], "value": [1e6]})
    return mcap, prices, fund


@pytest.mark.parametrize(("scale", "status"), [(1.0, "pass"), (1.5, "pass"), (1e6, "fail"), (1e-3, "fail")])
def test_marketcap_unit_check(scale, status):
    mcap, prices, fund = _mcap_frames(scale)
    assert quality.check_marketcap_unit(mcap, prices, fund, 1e6).status == status


def test_marketcap_unit_check_skips_stale_share_counts():
    mcap, prices, fund = _mcap_frames(1e6)
    old = fund.with_columns(pl.lit(d(2019, 6, 1)).alias("available_date"))
    assert quality.check_marketcap_unit(mcap, prices, old, 1e6).status == "skip"


def _split_prices(n_splits: int, adjusted: bool) -> pl.DataFrame:
    """n_splits securities, 60 days each, 2:1 split on day 30. Dollar volume is $1M a day; with
    `adjusted=False` the pre-split volume is the raw count (half the adjusted one)."""
    rows = []
    days = pl.date_range(d(2020, 1, 1), d(2020, 2, 29), "1d", eager=True).to_list()[:60]
    for s in range(n_splits):
        for i, day in enumerate(days):
            pre = i < 30
            close = 5.0 if pre else 10.0  # adjusted close: same price, half the pre-split level
            vol = 1e6 / close * (0.5 if (pre and not adjusted) else 1.0)
            rows.append({"security_id": s, "date": day, "close": close, "volume": vol,
                         "split_factor": 2.0 if i == 30 else 1.0})
    return pl.DataFrame(rows)


@pytest.mark.parametrize(("n", "adjusted", "status"), [(5, True, "pass"), (5, False, "fail"), (2, False, "warn")])
def test_volume_split_basis_check(n, adjusted, status):
    assert quality.check_volume_split_basis(_split_prices(n, adjusted)).status == status


def test_volume_split_basis_check_skips_without_splits():
    p = _split_prices(5, True).with_columns(pl.lit(1.0).alias("split_factor"))
    assert quality.check_volume_split_basis(p).status == "skip"


PERF, MERGER = ("bankruptcyliquidation",), ("acquisitionby", "mergerfrom")


def _action_frames(reasons: list[str | None], dividend_tickers: list[str]):
    n = len(reasons)
    sec = pl.DataFrame({
        "security_id": list(range(n)), "ticker": [f"T{i}" for i in range(n)],
        "first_price_date": [d(2010, 1, 1)] * n, "last_price_date": [d(2020, 1, 1)] * n,
        "delisted_date": [d(2020, 1, 1)] * n, "delist_reason": reasons, "sector": ["Tech"] * n,
    })
    uni = pl.DataFrame({"date": [d(2015, 1, 30)] * n, "security_id": list(range(n)), "in_universe": [True] * n})
    acts = pl.DataFrame({"ticker": dividend_tickers, "date": [d(2015, 6, 1)] * len(dividend_tickers),
                         "action": ["dividend"] * len(dividend_tickers)})
    return acts, sec, uni


def test_actions_check_pass_warn_fail():
    ok = ["acquisitionby", "bankruptcyliquidation"] * 5
    acts, sec, uni = _action_frames(ok, [f"T{i}" for i in range(10)])
    assert quality.check_actions(acts, sec, uni, PERF, MERGER).status == "pass"
    # 2 of 10 delistings unclassified (20% > 10%): warn
    acts, sec, uni = _action_frames(ok[:8] + ["delisted", None], [f"T{i}" for i in range(10)])
    assert quality.check_actions(acts, sec, uni, PERF, MERGER).status == "warn"
    # merger code renamed by the vendor: every takeover would be charged -30%
    acts, sec, uni = _action_frames(["acquired"] * 8 + ["bankruptcyliquidation"] * 2, [f"T{i}" for i in range(10)])
    assert quality.check_actions(acts, sec, uni, PERF, MERGER).status == "fail"
    # dividends on tickers TICKERS does not know
    acts, sec, uni = _action_frames(ok, ["T0", "OLD1", "OLD2"])
    assert quality.check_actions(acts, sec, uni, PERF, MERGER).status == "fail"
    # a dividend dated outside the ticker's price history (a reused ticker)
    late = acts.with_columns(pl.lit("T0").alias("ticker"), pl.lit(d(2022, 1, 1)).alias("date"))
    assert quality.check_actions(late, sec, uni, PERF, MERGER).status == "fail"
    assert quality.check_actions(None, sec, uni, PERF, MERGER).status == "skip"


def test_sector_coverage_check():
    _, sec, uni = _action_frames(["acquisitionby"] * 10, [])
    assert quality.check_sector_coverage(uni, sec).status == "pass"
    holes = sec.with_columns(pl.when(pl.col("security_id") < 2).then(None).otherwise(pl.col("sector")).alias("sector"))
    assert quality.check_sector_coverage(uni, holes).status == "warn"

def test_end_to_end_build_and_check(cfg, raw_tickers, raw_sep, raw_sf1, raw_daily, raw_actions, macro):
    store = Store(cfg.data_dir)
    raws = {"TICKERS": raw_tickers, "SEP": raw_sep, "SF1": raw_sf1, "DAILY": raw_daily, "ACTIONS": raw_actions}
    for name, df in raws.items():
        store.write_raw("sharadar", name, df)
    store.write_raw("fred", "OBSERVATIONS", macro)
    config = cfg.data_dir.parent / "config" / "universe.yaml"

    runner = CliRunner()
    built = runner.invoke(app, ["build", "--config", str(config)])
    assert built.exit_code == 0, built.output
    assert "securities: 6 (2 delisted)" in built.output

    # partitioned by year, readable from DuckDB
    assert {p.name for p in store.core_path("prices_daily").iterdir()} == {"year=2019", "year=2020"}
    n = store.duckdb().execute("select count(distinct security_id) from universe where in_universe").fetchone()[0]
    assert n == 3

    checked = runner.invoke(app, ["check", "--config", str(config)])
    # Synthetic universe is tiny, so size/stability checks fail; the run itself must still complete.
    assert "[PASS] no_future_available_date" in checked.output
    assert "[PASS] delisted_present" in checked.output
    assert (cfg.data_dir / "reports" / "coverage.csv").exists()
    assert (cfg.data_dir / "reports" / "spot_check.csv").exists()

    labelled = runner.invoke(app, ["labels", "--config", str(config)])
    assert labelled.exit_code == 0, labelled.output
    lab = store.scan("labels").collect()
    bench = dict(store.scan("benchmark_daily").select("date", "bench_level").collect().iter_rows())

    # CCC (bankrupt 2020-06-30, flat at $20): the 12m window from 2019-07-31 contains the delisting.
    # It earns -30% on the next trading day, then holds the benchmark to the window end.
    ccc = lab.filter((pl.col("security_id") == 103) & (pl.col("date") == d(2019, 7, 31))).row(0, named=True)
    end = ccc["label_end_12m"]
    assert ccc["fwd_ret_12m"] == pytest.approx(0.7 * bench[end] / bench[d(2020, 7, 1)] - 1)
    assert lab.filter(pl.col("label_end_12m") > d(2020, 12, 31)).height == 0

    bar = store.scan("barrier_labels").collect()
    n_entries = bar.select("security_id", "date").n_unique()
    assert n_entries > 0 and bar.height == 25 * n_entries
    assert set(bar["outcome"]) <= {"tp", "sl", "time"}

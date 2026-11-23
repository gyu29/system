"""Phase 8: the single-ticker report (plan section 8, DESIGN_710 C).

`resolve_ticker(securities, ticker, date)` -> security_id; `ticker_forecast(store, cfg, mcfg, catalog,
ticker, date=None)` -> TickerForecast; `render_text(f)` -> the plan-8 text layout; `TickerForecast.to_json()`
-> a plain JSON dict (the CLI's --json form).

Conventions
- The date: the latest `features` date on or before both `date` (if given) and the latest COMPLETE
  month-end of the price calendar (`production.latest_month_end`), i.e. the date `monthly` archives as
  official. `features` also holds the running month's last trading day so far; it is never scored here.
- The stock is scored inside the FULL universe cross-section of that date (`pipeline.score` on every row
  of the date, then cut): rank, probability, the universe median sigma and the drivers are relative to
  the whole universe. The stock must be `in_universe` on the date.
- Active model (`models.deploy.read_deployment`, then `effective_deployment`: a holdout / retrain /
  kill-switch decision names its models/final run_id, and any other models/final is NOT DEPLOYED): "ensemble" -> rank_pct / prob; "b2" -> b2_rank_pct /
  b2_prob and the composite's attributions as drivers; "none" -> NOT DEPLOYED: no rank, no probability,
  no drivers, and the levels are shown only as RISK REFERENCE LEVELS.
- Historical calibration of the probability bucket: the walk-forward OOF probabilities of the model in
  models/final (`production.incumbent_sources`: models/oof, or after a promoted `retrain` the candidate's
  models/candidates/<id>/oof) binned like the train report (`metrics.prob_bins` equal-width bins); the bin
  holding today's probability gives the realized share of `calibration.outcome` > 0 and a Wilson 95%
  interval. For B2 the OOF probabilities are rebuilt with `calibrate.walk_forward_isotonic` on the B2 OOF
  (b2_composite.parquet next to that forecast.parquet) on the same folds. Labels: period == "dev" for the
  live train run; for a promoted candidate (which exists only once data/holdout/RESULT.json does) every
  period whose label_end_12m <= the retrain's `through`, the periods that candidate was trained and
  validated on.
- Excess-return range: q10 / q50 / q90 are LOG excess returns (labels: log(1 + r) - log(1 + bench));
  the text shows them as simple relative returns, expm1(q); the JSON keeps the raw log values.
- Levels: entry = UNADJUSTED close on the latest price date <= date (`data_through`); TP / SL prices =
  entry x (1 + tp_level) / (1 + sl_level), the ratios `score` derives from sigma_hat.
- Expected value = `hitprob.expected_value(p, tp_level, sl_level, mean_ret_none, cost)` with the scored
  p_tp / p_sl / p_none and cost = costs_bps / 1e4 (one way, charged in and out). mean_ret_none (the
  mean simple price return when neither barrier is hit within 12 months) comes from the final Monte Carlo
  hit table at the stock's drift (q50 + log(1 + market_return)) and sigma_hat, whatever the hit method.
- Model health: the latest data/reports/monitor_<as_of>.json (fixed schema, `live_ic["3m"]`); without a
  readable one, "not yet measurable".
- Delivery: CLI only (`ltforecast forecast TICKER [--date D] [--json]`); the plan's optional Streamlit
  dashboard is deferred (streamlit is not installed).
- Mode (`tpsl_verdict`): plan 0 criterion 6 must hold in walk-forward AND on the locked holdout. Without
  data/holdout/RESULT.json the walk-forward verdict of models/final stands (basis "walk-forward"). With it,
  when models/final still carries the pair the holdout tested (same k_tp / k_sl), EXIT ORDERS needs the
  walk-forward verdict exit_orders AND RESULT tpsl.beats_hold (basis "walk-forward + holdout"). After a
  promoted retrain picked another pair the holdout says nothing about it: the walk-forward verdict stands
  (basis "walk-forward (holdout tested another pair)"). An unreadable RESULT.json gives risk_reference.
  EXIT ORDERS also needs a deployed model.
- Historical IC (warning line): the train_report.json of the model in models/final
  (`production.incumbent_sources`: a promoted retrain candidate's, else data/reports/train_report.json),
  `evaluation.ic.mean_ic` (ensemble) or the B2 row of `baselines` (b2).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ltforecast.dataset import KEYS
from ltforecast.models.deploy import NOT_DEPLOYED_RUN

if TYPE_CHECKING:
    from pathlib import Path

    from ltforecast.config import Config
    from ltforecast.features.catalog import Catalog
    from ltforecast.modelconfig import ModelConfig
    from ltforecast.store import Store

Z95 = 1.959963984540054
SYNTHETIC_BANNER = "WARNING: SYNTHETIC DATA. Results say nothing about real markets."
MINUS = "−"
WARNING_TAIL = "Treat as one input, not a decision."
EXIT_ORDERS = "EXIT ORDERS"
RISK_REFERENCE = "RISK REFERENCE LEVELS"
B2_NAME = "b2_composite"
BASIS_WALK_FORWARD = "walk-forward"
BASIS_HOLDOUT = "walk-forward + holdout"
BASIS_RETRAINED = "walk-forward (holdout tested another pair)"
BASIS_UNREADABLE = "holdout result unreadable"


class TickerError(ValueError):
    """An unknown or ambiguous ticker, or a stock outside the universe on the date."""


# ticker resolution ---------------------------------------------------------------------------------


def resolve_ticker(securities: pl.DataFrame, ticker: str, date: dt.date, *,
                   universe: pl.DataFrame | None = None) -> int:
    """security_id of `ticker` (case-insensitive, surrounding blanks ignored).

    Several securities with the ticker (a reused ticker): the one in the universe on `date` (`universe`
    rows date, security_id, in_universe; without it, the one whose first_price_date <= date <=
    last_price_date). Exactly one must qualify, else TickerError naming every candidate."""
    want = ticker.strip().upper()
    hits = securities.filter(pl.col("ticker").str.to_uppercase() == want)
    if hits.is_empty():
        raise TickerError(f"unknown ticker {ticker!r}")
    if hits.height == 1:
        return int(hits["security_id"][0])
    if universe is not None:
        live = universe.filter((pl.col("date") == date) & pl.col("in_universe")
                               & pl.col("security_id").is_in(hits["security_id"].implode()))["security_id"]
    else:
        cols = set(hits.columns)
        live = hits["security_id"] if not {"first_price_date", "last_price_date"} <= cols else hits.filter(
            (pl.col("first_price_date") <= date) & (pl.col("last_price_date") >= date))["security_id"]
    live = live.unique()
    if live.len() == 1:
        return int(live[0])
    names = ", ".join(_describe_security(r) for r in hits.sort("security_id").iter_rows(named=True))
    why = "none is" if live.len() == 0 else f"{live.len()} are"
    raise TickerError(f"ticker {ticker!r} is shared by {hits.height} securities and {why} in the universe "
                      f"on {date}: {names}")


def _describe_security(r: dict) -> str:
    span = ""
    if r.get("first_price_date") is not None or r.get("last_price_date") is not None:
        span = f", prices {r.get('first_price_date')} to {r.get('last_price_date')}"
    name = f" {r['name']}" if r.get("name") else ""
    return f"security_id {r['security_id']}{name}{span}"


# historical calibration ----------------------------------------------------------------------------


def wilson_interval(k: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval of k successes in n trials; (nan, nan) when n == 0."""
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class BucketCalibration:
    """The OOF calibration-table bin [bin_lo, bin_hi) holding a probability: n forecasts, the share
    `realized` whose outcome was > 0 (None when n == 0) and its Wilson 95% interval [lo, hi]."""

    bin_lo: float
    bin_hi: float
    n: int
    realized: float | None
    lo: float | None
    hi: float | None


def bucket_calibration(oof: pl.DataFrame, labels: pl.DataFrame, prob: float, *, outcome: str,
                       bins: int = 10) -> BucketCalibration:
    """Calibration of the bin of `prob` among the calibrated OOF rows.

    oof: date, security_id, prob, prob_calibrated (rows with prob_calibrated False are left out);
    labels: date, security_id, `outcome` (realized; > 0 = beat the market). Bins are those of
    `metrics.calibration_table` ([k / bins, (k + 1) / bins), the last includes 1)."""
    from ltforecast.validation import metrics as M

    k = min(max(int(math.floor(prob * bins)), 0), bins - 1)
    ev = (oof.filter(pl.col("prob_calibrated")).select(*KEYS, "prob")
          .join(labels.select(*KEYS, outcome), on=list(KEYS), how="inner")
          .with_columns(pl.when(pl.col(outcome).is_null()).then(None)
                        .otherwise((pl.col(outcome) > 0).cast(pl.Float64)).alias("_beat")))
    table = M.calibration_table(ev, "prob", "_beat", bins)
    row = table.filter((pl.col("bin_lo") - k / bins).abs() < 1e-9)
    if row.is_empty():
        return BucketCalibration(k / bins, (k + 1) / bins, 0, None, None, None)
    n, realized = int(row["n"][0]), float(row["realized"][0])
    lo, hi = wilson_interval(realized * n, n)
    return BucketCalibration(k / bins, (k + 1) / bins, n, realized, lo, hi)


# the forecast --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DriverLine:
    feature: str
    label: str
    percentile: int | None
    contribution: float
    text: str


@dataclass
class TickerForecast:
    """Everything the ticker report shows (module docstring). Missing values are None; JSON via
    `to_json()`. Returns are fractions (0.30 = +30%); q10 / q50 / q90 are log excess returns."""

    ticker: str
    security_id: int
    name: str | None
    date: dt.date
    data_through: dt.date | None
    fundamentals_filed: dt.date | None
    fundamentals_form: str | None          # "10-Q" | "10-K"
    n_universe: int
    active_model: str                      # "ensemble" | "b2" | "none"
    deployment_reason: str
    rank_pct: float | None                 # active model; None when NOT DEPLOYED
    prob: float | None
    prob_calibrated: bool
    calibration: BucketCalibration | None  # the OOF bin holding `prob`
    q10: float
    q50: float
    q90: float
    sigma_hat: float
    sigma_median: float                    # universe median sigma_hat on the date
    entry: float | None                    # unadjusted close on data_through
    tp_pct: float | None                   # TP / entry - 1 (None: no take-profit)
    sl_pct: float | None                   # SL / entry - 1, negative (None: no stop)
    tp_price: float | None
    sl_price: float | None
    p_tp: float
    p_sl: float
    p_none: float
    mean_ret_none: float | None
    reward_risk: float | None
    expected_value: float | None           # after costs
    cost: float                            # one way
    k_tp: float | None
    k_sl: float | None
    verdict: str                           # effective (tpsl_verdict): "exit_orders" | "risk_reference"
    mode: str                              # EXIT_ORDERS | RISK_REFERENCE
    drivers_up: list[DriverLine] = field(default_factory=list)
    drivers_down: list[DriverLine] = field(default_factory=list)
    live_ic_3m: float | None = None
    live_ic_status: str = "not_measurable"   # "ok" | "alert" | "not_measurable"
    live_ic_detail: str = "no monitor report yet"
    monitor_as_of: dt.date | None = None
    last_retrain: dt.date | None = None
    trained_through: dt.date | None = None
    historical_ic: float | None = None
    synthetic: bool = False
    final_run_id: str | None = None
    verdict_basis: str = BASIS_WALK_FORWARD  # which tests the verdict rests on (tpsl_verdict)
    train_verdict: str | None = None         # the walk-forward verdict of models/final (audit)

    @property
    def deployed(self) -> bool:
        return self.active_model != "none"

    @property
    def in_sample(self) -> bool:
        return self.trained_through is not None and self.date <= self.trained_through

    def to_json(self) -> dict:
        from ltforecast.validation.metrics import to_jsonable

        out = to_jsonable(dataclasses.asdict(self))
        out["deployed"], out["in_sample"] = self.deployed, self.in_sample
        out["display"] = {"q10": _simple(self.q10), "q50": _simple(self.q50), "q90": _simple(self.q90)}
        return out


def _simple(q: float | None) -> float | None:
    return None if q is None or not math.isfinite(q) else math.expm1(q)


def _finite(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _resolve_date(store: Store, date: dt.date | None) -> dt.date:
    """The latest features date <= `date` and <= the latest complete month-end (module docstring)."""
    from ltforecast.production import latest_month_end, price_calendar

    dates = store.scan("features").select(pl.col("date").unique()).collect()["date"]
    if dates.is_empty():
        raise ValueError("no features: run `ltforecast features` first")
    cap = latest_month_end(price_calendar(store))
    if date is not None:
        cap = date if cap is None else min(cap, date)
    before = dates if cap is None else dates.filter(dates <= cap)
    if before.is_empty():
        raise ValueError(f"no complete month-end feature date on or before {cap} (first is {dates.min()})")
    return before.max()


def _same_k(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < 1e-9


def tpsl_verdict(store: Store, models: Any) -> tuple[str, str]:
    """(effective TP/SL verdict, basis) of `models` (verdict, k_tp, k_sl): module docstring, "Mode"."""
    from ltforecast.holdout import read_result

    try:
        result = read_result(store)
        if result is None:
            return models.verdict, BASIS_WALK_FORWARD
        t = result["tpsl"]
        if not (_same_k(t["k_tp"], models.k_tp) and _same_k(t["k_sl"], models.k_sl)):
            return models.verdict, BASIS_RETRAINED
        ok = models.verdict == "exit_orders" and t["beats_hold"] is True
    except (OSError, ValueError, KeyError, TypeError):
        return "risk_reference", BASIS_UNREADABLE
    return ("exit_orders" if ok else "risk_reference"), BASIS_HOLDOUT


def _fundamentals_filed(store: Store, cfg: Config, sid: int, date: dt.date, calendar: pl.Series
                        ) -> tuple[dt.date | None, str | None]:
    """(latest available_date usable at `date`, "10-K" if an ARY row was filed that day else "10-Q")."""
    from ltforecast.pit.asof import add_usable_from

    rows = (store.scan("fundamentals_pit").filter(pl.col("security_id") == sid)
            .select("available_date", "dimension").unique().collect())
    if rows.is_empty():
        return None, None
    rows = add_usable_from(rows, calendar, cfg.pit.fundamental_lag_trading_days)
    usable = rows.filter(pl.col("usable_from").is_not_null() & (pl.col("usable_from") <= date))
    if usable.is_empty():
        return None, None
    last = usable["available_date"].max()
    dims = set(usable.filter(pl.col("available_date") == last)["dimension"].to_list())
    return last, "10-K" if "ARY" in dims else "10-Q"


def _calibration_source(store: Store) -> tuple[Path, dt.date | None]:
    """(OOF forecast.parquet of the model in models/final, the promoted retrain's `through` or None for the
    live train run). Follows promotions like `_historical_ic` (`production.incumbent_sources`)."""
    from ltforecast.pipeline import oof_dir
    from ltforecast.production import incumbent_sources, retrain_log_path

    path = incumbent_sources(store)[0]
    if path == oof_dir(store) / "forecast.parquet":
        return path, None
    for line in reversed(retrain_log_path(store).read_text().splitlines()):
        r = json.loads(line) if line.strip() else {}
        if r.get("promoted"):
            return path, dt.date.fromisoformat(str(r["through"])[:10])
    raise ValueError(f"{path}: no promoted row in {retrain_log_path(store)}")  # incumbent_sources found one


def _oof_probs(store: Store, active: str, mcfg: ModelConfig, labels: pl.DataFrame,
               forecast_path: Path | None = None) -> pl.DataFrame | None:
    """Walk-forward OOF (date, security_id, prob, prob_calibrated) of the active model, or None.
    `forecast_path`: the OOF forecast.parquet of the model in models/final (default models/oof); the B2
    OOF is the b2_composite.parquet next to it."""
    from ltforecast.pipeline import oof_dir

    odir = oof_dir(store) if forecast_path is None else forecast_path.parent
    if active == "ensemble":
        path = odir / "forecast.parquet"
        return pl.read_parquet(path, columns=[*KEYS, "prob", "prob_calibrated"]) if path.exists() else None
    if active != "b2":
        return None
    path = odir / f"{B2_NAME}.parquet"
    if not path.exists():
        return None
    from ltforecast.calibrate import walk_forward_isotonic
    from ltforecast.validation.splitter import Fold

    oof = pl.read_parquet(path)
    if "fold" not in oof.columns or oof.is_empty():
        return None
    groups = oof.group_by("fold").agg(pl.col("date").unique().sort()).sort(pl.col("date").list.first())
    folds = [Fold(str(n), (), tuple(ds)) for n, ds in groups.iter_rows()]
    cal = mcfg.calibration
    return walk_forward_isotonic(oof.select(*KEYS, "pred"), labels, folds, min_rows=cal.min_rows,
                                 min_dates=cal.min_dates, outcome=cal.outcome)


def _label_cols(outcome: str) -> list[str]:
    return [*KEYS, outcome] + (["label_end_12m"] if outcome != "label_end_12m" else [])


def _dev_labels(store: Store, outcome: str) -> pl.DataFrame:
    """Development labels only (the holdout stays locked): keys, `outcome`, label_end_12m."""
    return store.scan("labels").filter(pl.col("period") == "dev").select(_label_cols(outcome)).collect()


def _matured_labels(store: Store, outcome: str, through: dt.date) -> pl.DataFrame:
    """Labels of every period matured by `through` (a promoted retrain's training set). Only after the
    holdout evaluation: `holdout.post_holdout_token` raises HoldoutLockedError before RESULT.json exists."""
    from ltforecast.holdout import post_holdout_token

    post_holdout_token(store)
    return (store.scan("labels")
            .filter(pl.col("label_end_12m").is_not_null() & (pl.col("label_end_12m") <= through))
            .select(_label_cols(outcome)).collect())


def _monitor(store: Store) -> dict | None:
    """The latest readable monitor_<as_of>.json (by as_of in its name), or None."""
    from ltforecast.pipeline import reports_dir

    found = []
    for p in reports_dir(store).glob("monitor_*.json"):
        try:
            found.append((dt.date.fromisoformat(p.stem.removeprefix("monitor_")), p))
        except ValueError:
            continue
    for day, path in sorted(found, reverse=True):
        try:
            live = json.loads(path.read_text())["live_ic"]["3m"]
            return {"as_of": day, "mean": _finite(live.get("mean")), "status": str(live.get("status")),
                    "detail": str(live.get("detail") or "")}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def _historical_ic(store: Store, active: str) -> float | None:
    from ltforecast.production import incumbent_sources

    path = incumbent_sources(store)[1]  # the train report of the model in models/final (follows promotions)
    if not path.exists():
        return None
    rep = json.loads(path.read_text())
    if active == "b2":
        for row in rep.get("baselines") or []:
            if row.get("model") == B2_NAME:
                return _finite(row.get("mean_ic"))
        return None
    return _finite(((rep.get("evaluation") or {}).get("ic") or {}).get("mean_ic"))


def _drivers(models, frame: pl.DataFrame, sid: int, active: str, catalog: Catalog
             ) -> tuple[list[DriverLine], list[DriverLine]]:
    """Top 3 up / down drivers of the active model for `sid`, attributions on the full date `frame`."""
    from ltforecast.explain import ensemble_contributions, member_contributions, top_drivers
    from ltforecast.pipeline import b2_model

    if active == "none":
        return [], []
    keep = (frame["security_id"] == sid).to_numpy()
    if active == "b2":
        model = b2_model(models)
        if model is None:
            return [], []
        a = member_contributions(model, frame)
        contrib, names = a.values[keep], a.cols
    else:
        contrib, names = ensemble_contributions(models.ensemble, frame, catalog, security_ids=[sid],
                                                min_cross_section=models.min_cross_section)
    row = frame.filter(pl.col("security_id") == sid).row(0, named=True)
    values = [row.get(c) for c in names]
    up, down = top_drivers(contrib[0], names, values, catalog, k=3)
    conv = lambda ds: [DriverLine(d.feature, d.label, d.percentile, d.contribution, d.text) for d in ds]  # noqa: E731
    return conv(up), conv(down)


def ticker_forecast(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, ticker: str,
                    date: dt.date | None = None) -> TickerForecast:
    """The ticker report's numbers for `ticker` on `date` (module docstring). Reads models/final, the
    OOF and labels of the model in models/final (models/oof + dev labels, or a promoted candidate's), the deployment decision and the latest monitor report."""
    from ltforecast.hitprob import annual_drift, expected_value, reward_risk
    from ltforecast.models.deploy import active_columns, effective_deployment, read_deployment
    from ltforecast.pipeline import final_dir, level_ratios, load_final, provenance, score
    from ltforecast.pit.asof import trading_calendar

    day = _resolve_date(store, date)
    securities = store.scan("securities").collect()
    universe = store.scan("universe").filter(pl.col("date") == day).select(
        "date", "security_id", "in_universe").collect()
    sid = resolve_ticker(securities, ticker, day, universe=universe)
    member = universe.filter((pl.col("security_id") == sid) & pl.col("in_universe"))
    sec = securities.filter(pl.col("security_id") == sid).row(0, named=True)
    if member.is_empty():
        raise TickerError(f"{sec['ticker']} (security_id {sid}) is not in the universe on {day}: no forecast")

    models = load_final(final_dir(store))
    feats = store.scan("features").filter(pl.col("date") == day).collect()
    if feats.filter(pl.col("security_id") == sid).is_empty():
        raise TickerError(f"{sec['ticker']} (security_id {sid}) has no feature row on {day}")
    raw = store.scan("features_raw").filter(pl.col("date") == day).collect()
    prices = store.scan("prices_daily")
    scored = score(models, feats, raw, prices, securities, dates=[day])  # the full cross-section
    me = scored.filter(pl.col("security_id") == sid)
    r = me.row(0, named=True)

    dep = effective_deployment(read_deployment(store), models.meta.get("run_id"))  # NOT DEPLOYED if not that run
    rank_s, prob_s = active_columns(me, dep.active)
    rank, prob = _finite(rank_s[0]), _finite(prob_s[0])
    calibrated = {"ensemble": bool(r["prob_calibrated"]), "b2": bool(r["b2_prob_calibrated"])}.get(dep.active, False)

    px = (prices.filter((pl.col("security_id") == sid) & (pl.col("date") <= day))
          .select("date", "close_unadj").sort("date").last().collect())
    data_through = px["date"][0] if px.height else None
    entry = _finite(px["close_unadj"][0]) if px.height else None
    filed, form = _fundamentals_filed(store, cfg, sid, day, trading_calendar(prices))

    cal = mcfg.calibration
    bucket = None
    if prob is not None and calibrated:
        oof_path, through = _calibration_source(store)  # follows a promoted retrain, as models/final does
        labels = _dev_labels(store, cal.outcome) if through is None else _matured_labels(store, cal.outcome, through)
        oof = _oof_probs(store, dep.active, mcfg, labels, oof_path)
        if oof is not None:
            bucket = bucket_calibration(oof, labels, prob, outcome=cal.outcome, bins=mcfg.metrics.prob_bins)

    tp_pct, sl_pct = _finite(r["tp_level"]), _finite(r["sl_level"])
    sigma = np.array([r["sigma_hat"]], dtype=np.float64)
    tp_ratio, sl_ratio = level_ratios(sigma, models.k_tp, models.k_sl, models.barriers)
    hit = models.hit_table.score(annual_drift(np.array([r["q50"]]), models.market_return), sigma, tp_ratio, sl_ratio)
    mean_none = _finite(np.atleast_1d(hit.mean_ret_none)[0])
    p = np.array([r["p_tp"], r["p_sl"], r["p_none"]], dtype=np.float64)
    nan = math.nan
    cost = mcfg.costs_bps / 1e4
    ev = expected_value(p, nan if tp_pct is None else tp_pct, nan if sl_pct is None else sl_pct,
                        nan if mean_none is None else mean_none, cost)
    rr = reward_risk(nan if tp_pct is None else tp_pct, nan if sl_pct is None else sl_pct)

    frame = feats.select(*KEYS, *models.model_columns).sort(*KEYS)
    up, down = _drivers(models, frame, sid, dep.active, catalog)

    mon = _monitor(store)
    created = str(models.meta.get("created_utc") or "")[:10]
    prov = provenance(store)
    synthetic = bool(prov.get("synthetic")) or bool(models.meta.get("synthetic"))
    verdict, basis = tpsl_verdict(store, models)
    exit_orders = verdict == "exit_orders" and dep.active != "none"
    return TickerForecast(
        ticker=str(sec["ticker"]), security_id=sid, name=sec.get("name"), date=day, data_through=data_through,
        fundamentals_filed=filed, fundamentals_form=form, n_universe=scored.height,
        active_model=dep.active, deployment_reason=dep.reason,
        rank_pct=rank, prob=prob, prob_calibrated=calibrated and prob is not None, calibration=bucket,
        q10=float(r["q10"]), q50=float(r["q50"]), q90=float(r["q90"]),
        sigma_hat=float(r["sigma_hat"]), sigma_median=float(scored["sigma_hat"].median()),
        entry=entry, tp_pct=tp_pct, sl_pct=sl_pct,
        tp_price=None if entry is None or tp_pct is None else entry * (1.0 + tp_pct),
        sl_price=None if entry is None or sl_pct is None else entry * (1.0 + sl_pct),
        p_tp=float(r["p_tp"]), p_sl=float(r["p_sl"]), p_none=float(r["p_none"]), mean_ret_none=mean_none,
        reward_risk=_finite(rr), expected_value=_finite(ev), cost=cost, k_tp=models.k_tp, k_sl=models.k_sl,
        verdict=verdict, mode=EXIT_ORDERS if exit_orders else RISK_REFERENCE,
        drivers_up=up, drivers_down=down,
        live_ic_3m=None if mon is None else mon["mean"],
        live_ic_status="not_measurable" if mon is None else mon["status"],
        live_ic_detail="no monitor report yet" if mon is None else mon["detail"],
        monitor_as_of=None if mon is None else mon["as_of"],
        last_retrain=dt.date.fromisoformat(created) if created else None,
        trained_through=models.trained_through,
        historical_ic=_historical_ic(store, "ensemble" if dep.active == "none" else dep.active),
        synthetic=synthetic, final_run_id=models.meta.get("run_id"),
        verdict_basis=basis, train_verdict=models.verdict,
    )


# text ----------------------------------------------------------------------------------------------


def _pct(x: float | None, signed: bool = False, digits: int = 0) -> str:
    """0.30 -> "30%" (signed: "+30%", -0.19 -> "−19%" with U+2212); None -> "n/a"."""
    if x is None or not math.isfinite(x):
        return "n/a"
    v = round(x * 100, digits)
    if v == 0:
        v = 0.0  # no "-0%"
    body = f"{abs(v):.{digits}f}%"
    if v < 0:
        return MINUS + body
    return ("+" if signed else "") + body


def _price(x: float | None) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:,.2f}"


def _rank_percentile(rank: float) -> int:
    from ltforecast.explain import percentile

    return min(max(percentile(rank - 0.5), 1), 99)


def _calibration_text(f: TickerForecast) -> str:
    c = f.calibration
    if not f.prob_calibrated:
        return "[uncalibrated: too little matured history for a calibration map]"
    if c is None or c.n == 0 or c.lo is None or c.hi is None:
        return "[historical calibration: no past forecasts in this bucket]"
    return f"[historical calibration: {_pct(c.lo).removesuffix('%')}–{_pct(c.hi)} realized for this bucket]"


def _driver_text(ds: list[DriverLine]) -> str:
    return ", ".join(d.text for d in ds) if ds else "none"


def _health(f: TickerForecast) -> tuple[str, str]:
    """(IC text, marker): the live 3m IC with a check mark only when the monitor says ok and IC > 0."""
    if f.live_ic_status == "not_measurable" or f.live_ic_3m is None:
        detail = f.live_ic_detail.strip()
        if detail.startswith("not yet measurable"):
            return detail, "\u26a0"
        return "not yet measurable" + (f" ({detail})" if detail else ""), "\u26a0"
    ok = f.live_ic_status == "ok" and f.live_ic_3m > 0
    return f"{f.live_ic_3m:.2f}", "\u2705" if ok else "\u26a0"


def _skill_line(ic: float | None) -> str:
    if ic is None:
        return f"⚠ Historical skill is unknown (no train report). {WARNING_TAIL}"
    word = "weak" if ic < 0.02 else "modest"
    return f"⚠ Historical skill is {word} (IC ≈ {ic:.2f}). {WARNING_TAIL}"


def _mode_text(f: TickerForecast) -> str:
    """The Mode line after "Mode: ", naming which test the mode rests on (f.verdict_basis)."""
    tail = "a move this large is outside the forecast's normal range"
    if f.mode == EXIT_ORDERS:
        why = {BASIS_HOLDOUT: "in walk-forward and on the locked holdout",
               BASIS_RETRAINED: "in walk-forward; the locked holdout tested a different pair"}
        return f"{EXIT_ORDERS}  (TP/SL beat plain holding {why.get(f.verdict_basis, 'in walk-forward')})"
    if not f.deployed:
        return f"{RISK_REFERENCE}  (no model deployed: {tail})"
    wf_passed = (f.train_verdict or f.verdict) == "exit_orders"
    if f.verdict_basis == BASIS_HOLDOUT and wf_passed:
        return f"{RISK_REFERENCE}  (TP/SL did not beat plain holding on the locked holdout: {tail})"
    if f.verdict_basis == BASIS_UNREADABLE:
        return f"{RISK_REFERENCE}  (the holdout result could not be read: {tail})"
    return f"{RISK_REFERENCE}  (TP/SL did not beat plain holding in walk-forward: {tail})"


def render_text(f: TickerForecast) -> str:
    """The plan section 8 layout. SYNTHETIC banner first when synthetic; NOT DEPLOYED suppresses the
    rank and probability (ranges and levels stay, as risk reference); always ends with the warning."""
    out: list[str] = []
    if f.synthetic:
        out += [SYNTHETIC_BANNER, ""]
    filed = (f"fundamentals from {f.fundamentals_form} filed {f.fundamentals_filed}" if f.fundamentals_filed
             else "no fundamentals filed yet")
    out.append(f"{f.ticker} — Forecast as of {f.date}   (data through {f.data_through or 'n/a'}, {filed})")
    if f.in_sample:
        out.append(f"  (in-sample date: the final models were trained through {f.trained_through})")
    out.append("")
    if not f.deployed:
        why = NOT_DEPLOYED_RUN if f.deployment_reason.startswith(NOT_DEPLOYED_RUN) else "no model passed"
        out.append(f"  Model rank:        NOT DEPLOYED ({why}; rank and probability withheld)")
        out.append("  P(beat market, 12m): NOT DEPLOYED")
    else:
        who = "  (B2 factor composite)" if f.active_model == "b2" else ""
        rank = "n/a" if f.rank_pct is None else f"{_ordinal(_rank_percentile(f.rank_pct))} percentile"
        out.append(f"  Model rank:        {rank} of {f.n_universe:,} US stocks{who}")
        out.append(f"  P(beat market, 12m): {_pct(f.prob)}   {_calibration_text(f)}")
    out.append("  12m excess return range:")
    out.append(f"      10th pct  {_pct(_simple(f.q10), True)}      median  {_pct(_simple(f.q50), True)}"
               f"      90th pct  {_pct(_simple(f.q90), True)}")
    out.append(f"  Forecast 12m volatility: {_pct(f.sigma_hat)}  (universe median {_pct(f.sigma_median)})")
    out.append("")
    out.append(f"  Levels (entry {_price(f.entry)}, scaled to {_pct(f.sigma_hat)} forecast vol):")
    if f.tp_pct is None:
        out.append(f"      Take profit   none              P(hit first) {_pct(f.p_tp)}")
    else:
        out.append(f"      Take profit   {_price(f.tp_price)}  ({_pct(f.tp_pct, True)})   P(hit first) {_pct(f.p_tp)}")
    if f.sl_pct is None:
        out.append(f"      Stop loss     none              P(hit first) {_pct(f.p_sl)}")
    else:
        out.append(f"      Stop loss     {_price(f.sl_price)}  ({_pct(f.sl_pct, True)})   P(hit first) {_pct(f.p_sl)}")
    out.append(f"      Neither within 12 months       {_pct(f.p_none)}")
    rr = "n/a" if f.reward_risk is None else f"{f.reward_risk:.1f}"
    out.append(f"      Reward:risk {rr}  ·  Expected value {_pct(f.expected_value, True, 1)} after costs")
    out.append(f"      Mode: {_mode_text(f)}")
    out.append("")
    if f.deployed:
        out.append(f"  Top drivers ↑  {_driver_text(f.drivers_up)}")
        out.append(f"  Top drivers ↓  {_driver_text(f.drivers_down)}")
        out.append("")
    value, mark = _health(f)
    retrain = f.last_retrain or "n/a"
    out.append(f"  Model health: live 3m IC (last 12 months) = {value}   {mark}  ·  last retrain {retrain}")
    out.append(f"  {_skill_line(f.historical_ic)}")
    return "\n".join(out) + "\n"


def _ordinal(n: int) -> str:
    from ltforecast.explain import ordinal

    return ordinal(n)


def render_json(f: TickerForecast) -> str:
    """The --json form: `f.to_json()` dumped strictly (no NaN), sorted keys."""
    return json.dumps(f.to_json(), indent=2, sort_keys=True, allow_nan=False)


__all__ = [
    "BASIS_HOLDOUT", "BASIS_RETRAINED", "BASIS_UNREADABLE", "BASIS_WALK_FORWARD",
    "BucketCalibration", "DriverLine", "TickerError", "TickerForecast", "bucket_calibration", "render_json",
    "render_text", "resolve_ticker", "ticker_forecast", "tpsl_verdict", "wilson_interval",
]

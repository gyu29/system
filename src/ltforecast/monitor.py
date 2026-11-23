"""Phase 10 live monitoring (plan 10, DESIGN_710 E): `run(store, cfg, mcfg, catalog, *, as_of)`.

Inputs are ONLY what was known by `as_of`:
- the OFFICIAL rows of the immutable prediction log (data/predictions/log.jsonl, written by
  `production.monthly`; re-runs, backfills and runs whose data checks FAILED on real data are archived
  but never read here), each file checked
  against its logged sha256;
- labels whose window ended on or before `as_of` (`label_end_<h> <= as_of`, row by row). Labels of gap /
  holdout prediction dates are read only once data/holdout/RESULT.json exists (the holdout stays locked);
- prices, delistings, the trading calendar, `features_raw` and `universe` truncated to dates <= as_of.

Sections (each "ok" | "alert" | "not_measurable", plus "not_applicable" for TP/SL under a hold rule):
- live_ic 3m / 6m: Spearman IC of the LOGGED active-model rank (`active_rank_pct`) vs excess_<h> per
  prediction date; the last `rolling_months` matured dates give mean and Newey-West t (lags
  nw_lags_3m / nw_lags_6m). Fewer matured dates -> "not yet measurable (needs N more months)".
- psi: per stock feature, on RAW values (`features_raw`; the model's ranks are uniform by construction).
  Reference = development-period (date <= dev_end) values, `psi_bins` bins cut at the reference
  quantiles k / psi_bins (duplicate edges merged), bin i = (edge_{i-1}, edge_i], outer bins open-ended,
  reference shares counted (not assumed 1 / bins). Current = the latest features_raw date <= as_of.
  PSI = sum (cur - ref) * ln(cur / ref) with both shares floored at PSI_EPS; nulls are left out (the
  non-null rate is checked under coverage). Alert when PSI > psi_alert. Context features are excluded.
  The reference is cached in data/models/final/psi_reference.parquet when that directory exists.
- coverage: universe count at the latest universe date <= as_of vs the previous one (alert when the
  relative change > universe_change_alert); per stock feature, the non-null rate of the latest date vs the
  mean of the previous `nonnull_trailing_months` dates (alert when |change| > nonnull_change_alert).
- calibration: over the last `rolling_months` prediction dates with matured 12m labels, the share of
  outcomes inside [q10, q90] (alert outside criteria.coverage_range) and the P(beat) calibration gap of
  the logged active_prob (report only).
- tpsl: barrier outcomes of the logged positions with the frozen levels (`tp_level` / `sl_level` as
  logged = the pair and the logged sigma_hat at entry), walked on daily closes as in
  `levels.barrier_labels` (`exits.position_paths`, stale windows unknown). Realized tp-first / sl-first
  rates of matured windows in the last `rolling_months` matured dates vs the mean logged p_tp / p_sl:
  alert when either misses by > tpsl_drift_alert. Stop cluster: per calendar month, SL hits dated in
  that month / positions open in it (entered before the month end, not exited and window not ended
  before the month start); alert when the as_of month's share > stop_cluster_multiple x the mean share
  of the previous `rolling_months` months (a zero trailing mean included: then any SL hit alerts).
- kill_switch: the rolling 3m IC over >= kill_switch_min_months matured months with mean <
  kill_switch_max_mean_ic and NW t < kill_switch_tstat, computed on the ENSEMBLE's own logged ranks only
  (rows with active_model == "ensemble", dated after the last kill-switch decision: B2 ranks never switch
  the ensemble off, and the months that already fired it never fire it again after a human re-enable).
  When it triggers and the active model is the ensemble, `deploy.write_deployment(active="b2",
  decided_by="kill_switch")` plus a critical alert, but only when as_of is not older than the newest
  official prediction date in the log: a backdated run (backfill, re-run of an old month, `monitor
  --as-of <old>`) reports "would trigger" with action "historical_no_action" and a warning, and never
  changes today's deployment. It never switches b2 (or none) back to the ensemble; that is a human decision.

Writes data/reports/monitor_<as_of>.json (schema below, report.py depends on it) and .md.
`active_model` in the JSON is the model active AFTER this run (after a kill switch: "b2").

{"as_of", "synthetic", "active_model", "live_ic": {"3m": {"mean", "tstat", "n_months", "status",
"detail"}, "6m": {...}}, "psi": [{"feature", "psi", "alert"}], "coverage": {...}, "calibration": {...},
"tpsl": {...}, "kill_switch": {"triggered", "action", "detail"}, "alerts": [{"severity", "name", "detail"}]}
kill_switch.action: "none" | "switched" | "no_change" | "historical_no_action" (see kill_switch above).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ltforecast.validation import metrics as M

if TYPE_CHECKING:
    from ltforecast.config import Config
    from ltforecast.features.catalog import Catalog
    from ltforecast.modelconfig import ModelConfig, MonitorParams
    from ltforecast.store import Store

KEYS = ("date", "security_id")
LIVE_HORIZONS = ("3m", "6m")
_TOL = 1e-12                         # a change exactly at a threshold is not "beyond" it
PSI_EPS = 1e-4                       # floor of a bin share in the PSI (an empty bin would give log(0))
STATUSES = ("ok", "alert", "not_measurable", "not_applicable")
SEVERITIES = ("critical", "warning")
PSI_REFERENCE_FILE = "psi_reference.parquet"
# columns of an archived prediction file that monitoring reads
PRED_COLS = ("date", "security_id", "active_model", "active_rank_pct", "active_prob", "q10", "q90",
             "sigma_hat", "p_tp", "p_sl", "tp_level", "sl_level")


class PredictionLogError(RuntimeError):
    """The prediction log or an archived file is inconsistent (a file changed after it was logged)."""


# paths ---------------------------------------------------------------------------------------------


def predictions_dir(store: Store) -> Path:
    return store.root / "predictions"


def log_path(store: Store) -> Path:
    return predictions_dir(store) / "log.jsonl"


def holdout_result_path(store: Store) -> Path:
    return store.root / "holdout" / "RESULT.json"


def report_paths(store: Store, as_of: dt.date) -> tuple[Path, Path]:
    base = store.root / "reports" / f"monitor_{as_of.isoformat()}"
    return base.with_suffix(".json"), base.with_suffix(".md")


def latest_report(store: Store) -> dict | None:
    """The newest data/reports/monitor_<as_of>.json (by as_of), or None. The ticker report reads it."""
    files = sorted((store.root / "reports").glob("monitor_????-??-??.json"))
    return json.loads(files[-1].read_text()) if files else None


# the prediction log --------------------------------------------------------------------------------


def read_log(store: Store) -> list[dict]:
    """Every row of data/predictions/log.jsonl in file order ([] when there is none)."""
    path = log_path(store)
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def official_predictions(store: Store, as_of: dt.date, columns: Sequence[str] = PRED_COLS) -> pl.DataFrame:
    """The archived rows of every OFFICIAL log entry with date <= as_of (one entry per date: the first),
    each file verified against its logged sha256 (PredictionLogError on a mismatch or a missing file)."""
    rows = [r for r in read_log(store) if r.get("official") and dt.date.fromisoformat(r["date"]) <= as_of]
    seen: set[str] = set()
    frames = []
    for r in rows:
        if r["date"] in seen:
            continue
        seen.add(r["date"])
        path = store.root / r["path"]
        if not path.exists():
            raise PredictionLogError(f"logged prediction file {path} is missing")
        if sha256_file(path) != r["sha256"]:
            raise PredictionLogError(f"{path} does not match its logged sha256: the prediction log is immutable")
        df = pl.read_parquet(path)
        frames.append(df.select([c for c in columns if c in df.columns]))
    if not frames:
        return pl.DataFrame(schema={c: (pl.Date if c == "date" else pl.Int64 if c == "security_id"
                                        else pl.String if c == "active_model" else pl.Float64) for c in columns})
    return pl.concat(frames, how="diagonal_relaxed").sort(*KEYS)


def readable_predictions(store: Store, cfg: Config, as_of: dt.date) -> pl.DataFrame:
    """`official_predictions` without the rows of locked periods: an official row dated in the gap or
    holdout feeds no statistic (labels or realized barrier outcomes) until data/holdout/RESULT.json exists."""
    from ltforecast.labels import period

    preds = official_predictions(store, as_of)
    keep = pl.col("period").is_in(list(readable_periods(store)))
    return preds.with_columns(period(cfg.dates)).filter(keep).drop("period")


# labels ---------------------------------------------------------------------------------------------


def readable_periods(store: Store) -> tuple[str, ...]:
    """Label periods monitoring may read: dev and live always; gap and holdout only after the one-time
    holdout evaluation wrote data/holdout/RESULT.json."""
    return ("dev", "gap", "holdout", "live") if holdout_result_path(store).exists() else ("dev", "live")


def matured_labels(store: Store, keys: pl.DataFrame, as_of: dt.date, columns: Sequence[str]) -> pl.DataFrame:
    """Label `columns` for the (date, security_id) `keys` from the readable periods. Values whose window
    has not ended by `as_of` are not returned: each `<x>_<h>` column is nulled where label_end_<h> is null
    or > as_of (h = the column's horizon suffix); label_end_* columns are kept for that test."""
    ends = sorted({f"label_end_{c.rsplit('_', 1)[1]}" for c in columns})
    if keys.is_empty():
        return keys.select(*KEYS).with_columns(*(pl.lit(None, pl.Float64).alias(c) for c in columns),
                                               *(pl.lit(None, pl.Date).alias(c) for c in ends))
    dates = keys["date"].unique().to_list()
    lab = (
        store.scan("labels")
        .filter(pl.col("period").is_in(list(readable_periods(store))) & pl.col("date").is_in(dates))
        .select(*KEYS, *columns, *ends)
        .collect()
        .join(keys.select(*KEYS), on=list(KEYS), how="semi")
    )
    return lab.with_columns(
        pl.when(pl.col(f"label_end_{c.rsplit('_', 1)[1]}") <= as_of).then(pl.col(c)).alias(c) for c in columns
    )


# live IC and the kill switch -----------------------------------------------------------------------


def not_measurable(n: int, need: int, what: str = "") -> str:
    more = max(need - n, 1)
    return f"not yet measurable (needs {more} more month{'s' if more != 1 else ''}){what}"


def live_ic(preds: pl.DataFrame, labels: pl.DataFrame, *, as_of: dt.date, horizon: str, rolling_months: int,
            lags: int, alert_below: float = 0.0, min_n: int = 10) -> tuple[dict, pl.DataFrame]:
    """(section, ic_by_date) of the logged active rank vs excess_<horizon> on matured rows.

    preds: date, security_id, active_rank_pct. labels: date, security_id, excess_<h>, label_end_<h>.
    A row counts only if label_end_<h> <= as_of; a date needs `min_n` such rows. The section covers the
    last `rolling_months` matured dates: mean, tstat (Newey-West, `lags`), n_months, status, detail.
    `mean`/`tstat` are None when not measurable; tstat may be +/-inf (a constant series)."""
    y, end = f"excess_{horizon}", f"label_end_{horizon}"
    ev = (
        preds.select(*KEYS, "active_rank_pct")
        .join(labels.filter(pl.col(end) <= as_of).select(*KEYS, y), on=list(KEYS), how="inner")
    )
    ics = M.ic_by_date(ev, "active_rank_pct", y, min_n) if ev.height else pl.DataFrame(
        schema={"date": pl.Date, "ic": pl.Float64, "n": pl.Int64})
    window = ics.sort("date").tail(rolling_months)
    n = window.height
    if n < rolling_months:
        so_far = f"; {n} matured month{'s' if n != 1 else ''} so far" + (
            f", mean IC {window['ic'].mean():+.4f}" if n else "")
        return ({"mean": None, "tstat": None, "n_months": n, "status": "not_measurable",
                 "detail": not_measurable(n, rolling_months, so_far)}, ics)
    mean = float(window["ic"].mean())
    t = M.newey_west_tstat(window["ic"], lags)
    status = "alert" if mean < alert_below else "ok"
    detail = (f"last {n} matured prediction months {window['date'].min()} .. {window['date'].max()}: mean IC "
              f"{mean:+.4f}, Newey-West t {t:+.2f} ({lags} lags)")
    return {"mean": mean, "tstat": t, "n_months": n, "status": status, "detail": detail}, ics


def kill_switch_decision(ic3: dict, p: MonitorParams) -> tuple[bool, str]:
    """(triggered, detail): rolling live 3m IC mean < kill_switch_max_mean_ic with NW t < kill_switch_tstat
    over >= kill_switch_min_months matured months."""
    n = int(ic3.get("n_months") or 0)
    if n < p.kill_switch_min_months or ic3.get("mean") is None:
        return False, f"kill switch {not_measurable(n, p.kill_switch_min_months)}"
    mean = float(ic3["mean"])
    t = float(ic3["tstat"]) if ic3.get("tstat") is not None else math.nan
    rule = f"triggers at mean < {p.kill_switch_max_mean_ic} with NW t < {p.kill_switch_tstat}"
    now = f"rolling {n}-month live 3m IC mean {mean:+.4f}, NW t {t:+.2f}"
    if mean < p.kill_switch_max_mean_ic and t < p.kill_switch_tstat:
        return True, f"TRIGGERED: {now} ({rule})"
    return False, f"not triggered: {now} ({rule})"


def latest_official_date(store: Store) -> dt.date | None:
    """The newest prediction date of an OFFICIAL row in the whole log (not truncated to any as_of)."""
    days = [dt.date.fromisoformat(r["date"]) for r in read_log(store) if r.get("official")]
    return max(days) if days else None


def kill_switch_since(store: Store) -> dt.date | None:
    """decided_at of the newest kill-switch decision in the deployment history, else None. It is the
    as_of (a prediction-date, not a wall-clock date) of the run that fired: the ensemble months up to it
    are the evidence already acted on and never count again."""
    from ltforecast.models.deploy import read_history

    days = [d.decided_at for d in read_history(store) if d.decided_by == "kill_switch"]
    return max(days) if days else None


def kill_switch_predictions(preds: pl.DataFrame, since: dt.date | None) -> pl.DataFrame:
    """The rows that judge the ensemble: logged while the ensemble was active (`active_model` ==
    "ensemble"; B2 ranks never switch the ensemble off) and dated after the last kill switch `since`."""
    keep = pl.col("active_model") == "ensemble"
    if since is not None:
        keep &= pl.col("date") > since
    return preds.filter(keep)


def models_in_window(preds: pl.DataFrame, ics: pl.DataFrame, rolling_months: int) -> str:
    """"logged ranks: b2 5, ensemble 7 months" over the last `rolling_months` IC dates; "" when one model."""
    dates = ics.sort("date").tail(rolling_months)["date"]
    if dates.is_empty() or "active_model" not in preds.columns:
        return ""
    per = (preds.filter(pl.col("date").is_in(dates.implode())).select("date", "active_model").unique()
           .group_by("active_model").agg(pl.len().alias("n")).sort("active_model"))
    if per.height < 2:
        return ""
    return "logged ranks: " + ", ".join(f"{m} {n}" for m, n in per.rows()) + " months"


def apply_kill_switch(store: Store, triggered: bool, detail: str, as_of: dt.date) -> tuple[str, str, str]:
    """Act on a kill-switch decision. Returns (active model after, detail, action) with action "none"
    (not triggered), "no_change" (already not the ensemble), "historical_no_action" (as_of is older than
    the newest official prediction date: a backfill, a re-run of an old month or `monitor --as-of <old>`
    never changes today's deployment) or "switched". Writes a deployment only when switched (-> b2);
    never writes "ensemble"."""
    from ltforecast.models.deploy import Deployment, read_deployment, write_deployment

    current = read_deployment(store)
    if not triggered:
        return current.active, detail, "none"
    if current.active != "ensemble":
        return current.active, f"{detail}; active model is already {current.active!r}: no change", "no_change"
    latest = latest_official_date(store)
    if latest is not None and as_of < latest:
        return current.active, (f"{detail}; would trigger, but as_of {as_of} is historical (latest official "
                                f"{latest}): no action, the deployment is unchanged"), "historical_no_action"
    from ltforecast.validation.experiments import git_state

    write_deployment(store, Deployment(
        # the run_id of the decision it replaces: the kill switch changes the active model, never which
        # models/final run is legitimate (deploy.deployment_mismatch)
        active="b2", decided_by="kill_switch", decided_at=as_of, commit=git_state()[0], run_id=current.run_id,
        reason=f"monitor {as_of}: {detail}; fell back from the ensemble to B2 (investigate before any switch back)",
    ))
    return "b2", f"{detail}; switched the active model from ensemble to b2 (deployment.json)", "switched"


# PSI ------------------------------------------------------------------------------------------------


def psi_reference(raw: pl.DataFrame, features: Sequence[str], bins: int) -> pl.DataFrame:
    """Reference bins of every feature in `features` from the non-null values of `raw`.

    Columns: feature, bin (0..), hi (upper edge, +inf for the last bin), share. Inner edges are the
    quantiles k / bins (k = 1..bins-1, linear interpolation), duplicates merged; bin i holds
    (edge_{i-1}, edge_i]. A feature without any non-null value gets no rows."""
    out = []
    for f in features:
        v = raw[f].cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
        if v.size == 0:
            continue
        edges = np.unique(np.quantile(v, np.arange(1, bins) / bins))
        counts = np.bincount(np.searchsorted(edges, v, side="left"), minlength=edges.size + 1)
        out.append(pl.DataFrame({
            "feature": [f] * (edges.size + 1), "bin": np.arange(edges.size + 1, dtype=np.int64),
            "hi": np.append(edges, np.inf), "share": counts / v.size,
        }))
    if not out:
        return pl.DataFrame(schema={"feature": pl.String, "bin": pl.Int64, "hi": pl.Float64, "share": pl.Float64})
    return pl.concat(out)


def psi_value(ref_share: np.ndarray, cur_share: np.ndarray, eps: float = PSI_EPS) -> float:
    """sum (cur - ref) * ln(cur / ref), both shares floored at `eps`."""
    r = np.maximum(np.asarray(ref_share, dtype=float), eps)
    c = np.maximum(np.asarray(cur_share, dtype=float), eps)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_table(reference: pl.DataFrame, current: pl.DataFrame, features: Sequence[str], alert: float) -> list[dict]:
    """[{"feature", "psi", "alert"}] for each feature: `current` values binned on the reference edges.
    psi is None (no alert) when the feature has no reference or no current non-null value."""
    out = []
    for f in features:
        ref = reference.filter(pl.col("feature") == f).sort("bin")
        v = current[f].cast(pl.Float64).drop_nulls().drop_nans().to_numpy() if f in current.columns else np.array([])
        if ref.is_empty() or v.size == 0:
            out.append({"feature": f, "psi": None, "alert": False})
            continue
        edges = ref["hi"].to_numpy()[:-1]
        cur = np.bincount(np.searchsorted(edges, v, side="left"), minlength=ref.height) / v.size
        p = psi_value(ref["share"].to_numpy(), cur)
        out.append({"feature": f, "psi": p, "alert": bool(p > alert)})
    return out


def load_psi_reference(store: Store, cfg: Config, features: Sequence[str], bins: int) -> pl.DataFrame:
    """The cached reference in models/final (rebuilt when it lacks a feature or used other bins), else
    computed from development-period features_raw (date <= dev_end) and cached if models/final exists."""
    from ltforecast.pipeline import final_dir

    cache = final_dir(store) / PSI_REFERENCE_FILE
    if cache.exists():
        ref = pl.read_parquet(cache)
        meta_ok = "bins" in ref.columns and ref.height and int(ref["bins"][0]) == bins
        if meta_ok and set(features) <= set(ref["feature"].unique().to_list()):
            return ref.drop("bins")
    raw = store.scan("features_raw").filter(pl.col("date") <= cfg.dates.dev_end).select(*features).collect()
    ref = psi_reference(raw, features, bins)
    if cache.parent.is_dir():
        tmp = cache.with_name(cache.name + ".tmp")
        ref.with_columns(pl.lit(bins, pl.Int64).alias("bins")).write_parquet(tmp)
        os.replace(tmp, cache)
    return ref


# coverage -------------------------------------------------------------------------------------------


def universe_change(counts: pl.DataFrame, as_of: dt.date, alert: float) -> dict:
    """counts: date, n (universe members). Latest date <= as_of vs the previous date."""
    c = counts.filter(pl.col("date") <= as_of).sort("date").tail(2)
    if c.height < 2:
        return {"status": "not_measurable", "detail": not_measurable(c.height, 2, ": no previous month-end"),
                "alert": False}
    (d0, n0), (d1, n1) = c.rows()
    chg = (n1 / n0 - 1) if n0 else math.inf
    flag = bool(abs(chg) > alert + _TOL)
    return {"date": d1, "n": int(n1), "prev_date": d0, "prev_n": int(n0), "change": chg, "alert": flag,
            "status": "alert" if flag else "ok",
            "detail": f"{n1} stocks on {d1} vs {n0} on {d0} ({chg:+.1%}; alert beyond +/-{alert:.0%})"}


def nonnull_drift(raw: pl.DataFrame, features: Sequence[str], as_of: dt.date, trailing: int, alert: float
                  ) -> list[dict]:
    """Per feature: non-null rate on the latest date of `raw` <= as_of vs the mean rate of the previous
    `trailing` dates. [{"feature", "rate", "trailing_mean", "change", "alert"}]; [] without a previous date."""
    rates = (
        raw.filter(pl.col("date") <= as_of)
        .group_by("date").agg(*(pl.col(f).is_not_null().mean().alias(f) for f in features))
        .sort("date").tail(trailing + 1)
    )
    if rates.height < 2:
        return []
    last, prev = rates.tail(1), rates.head(rates.height - 1)
    out = []
    for f in features:
        r, m = float(last[f][0]), float(prev[f].mean())
        out.append({"feature": f, "rate": r, "trailing_mean": m, "change": r - m, "alert": bool(abs(r - m) > alert + _TOL)})
    return out


# calibration and TP/SL drift --------------------------------------------------------------------------


def add_months(d: dt.date, k: int) -> dt.date:
    """The first day of the month `k` months after the month of `d`."""
    m = d.year * 12 + d.month - 1 + k
    return dt.date(m // 12, m % 12 + 1, 1)


def _last_dates(df: pl.DataFrame, n: int) -> list[dt.date]:
    return df["date"].unique().sort().tail(n).to_list()


def calibration_drift(preds: pl.DataFrame, labels: pl.DataFrame, *, outcome: str, as_of: dt.date,
                      rolling_months: int, coverage_range: Sequence[float], prob_bins: int, min_bin_rows: int) -> dict:
    """Coverage of [q10, q90] and the P(beat) gap of active_prob over the last `rolling_months` prediction
    dates whose 12m labels matured. labels: date, security_id, `outcome`, label_end_12m."""
    lab = labels.filter(pl.col("label_end_12m") <= as_of).drop_nulls(outcome)
    ev = preds.join(lab.select(*KEYS, outcome), on=list(KEYS), how="inner")
    dates = _last_dates(ev, rolling_months)
    if len(dates) < rolling_months:
        return {"status": "not_measurable", "n_months": len(dates), "alert": False,
                "detail": not_measurable(len(dates), rolling_months, " of matured 12m labels")}
    ev = ev.filter(pl.col("date").is_in(dates))
    cov = M.interval_coverage(ev, "q10", "q90", outcome)
    lo, hi = coverage_range
    flag = not (lo <= cov <= hi) if math.isfinite(cov) else False
    beat = ev.filter(pl.col("active_prob").is_not_null()).with_columns(
        (pl.col(outcome) > 0).cast(pl.Float64).alias("_beat"))
    gap = M.max_calibration_gap(M.calibration_table(beat, "active_prob", "_beat", prob_bins), min_bin_rows) \
        if beat.height else math.nan
    return {"status": "alert" if flag else "ok", "alert": flag, "n_months": len(dates), "n_rows": ev.height,
            "first_date": dates[0], "last_date": dates[-1], "coverage": cov, "coverage_range": list(coverage_range),
            "prob_gap": gap,
            "detail": (f"q10-q90 holds {cov:.1%} of {ev.height} matured 12m outcomes over {len(dates)} prediction "
                       f"months (range {lo:.0%}-{hi:.0%}); P(beat) max calibration gap "
                       f"{'n/a' if not math.isfinite(gap) else f'{gap:.3f}'} (report only)")}


def padded_calendar(calendar: pl.Series, extra: int) -> pl.Series:
    """`calendar` followed by `extra` weekdays after its last date (no prices exist there): lets
    `exits.position_paths` keep windows that are still open on the last real date."""
    last = calendar.max()
    days = pl.date_range(last + dt.timedelta(days=1), last + dt.timedelta(days=2 * extra + 10), "1d", eager=True)
    fut = days.filter(days.dt.weekday() <= 5).head(extra)
    return pl.concat([calendar.sort(), fut]).alias("date")


def barrier_outcomes(positions: pl.DataFrame, prices: pl.DataFrame, delist: pl.DataFrame, calendar: pl.Series,
                     horizon: int, stale_days: int | None) -> pl.DataFrame:
    """First barrier crossed by each logged position, from data up to the calendar's last date (as_of).

    positions: security_id, date, tp_level, sl_level (returns vs entry; null = no barrier). prices:
    security_id, date, open, close, adj_close (<= as_of). Daily closes, as `levels.barrier_labels`.
    Columns: security_id, date, outcome ("tp" | "sl" | "time"; null = window still open or stale),
    exit_date (date of the TP/SL close, else the window end for a matured "time"), window_end (calendar
    date of entry + horizon; null when beyond the data), matured (window ended by the last real date)."""
    from ltforecast.exits import position_paths

    schema = {"security_id": pl.Int64, "date": pl.Date, "outcome": pl.String, "exit_date": pl.Date,
              "window_end": pl.Date, "matured": pl.Boolean}
    if positions.is_empty():
        return pl.DataFrame(schema=schema)
    n_real = calendar.len()
    cal = padded_calendar(calendar, horizon + 1)
    paths = position_paths(prices, positions.select("security_id", "date", "tp_level", "sl_level"), delist, cal,
                           horizon, stale_days=stale_days)
    ent = paths.entries
    n, h = paths.close.shape
    close = paths.close

    def first(level: np.ndarray, side: str) -> np.ndarray:
        lv = (1.0 + level)[:, None]
        with np.errstate(invalid="ignore"):
            hit = (close >= lv) if side == "tp" else (close <= lv)
        hit &= ~np.isnan(lv)
        return np.where(hit.any(axis=1), hit.argmax(axis=1), h)

    tp_i = first(ent["tp_level"].cast(pl.Float64).fill_null(np.nan).to_numpy(), "tp")
    sl_i = first(ent["sl_level"].cast(pl.Float64).fill_null(np.nan).to_numpy(), "sl")
    d = ent["d"].to_numpy()
    matured = d + horizon <= n_real - 1
    stale = np.zeros(n, bool) if paths.stale is None else paths.stale
    is_tp, is_sl = tp_i < sl_i, sl_i < tp_i
    outcome = np.where(is_tp, "tp", np.where(is_sl, "sl", np.where(matured & ~stale, "time", None)))
    exit_i = np.where(is_tp, tp_i, np.where(is_sl, sl_i, h - 1)) + 1 + d
    cal_np = cal.to_numpy()
    exit_known = is_tp | is_sl | (matured & ~stale)
    end_i = d + horizon
    return pl.DataFrame({
        "security_id": ent["security_id"].cast(pl.Int64),
        "date": ent["date"],
        "outcome": pl.Series(outcome.tolist(), dtype=pl.String),
        "exit_date": pl.Series(np.where(exit_known, cal_np[np.minimum(exit_i, cal_np.size - 1)],
                                        np.datetime64("NaT", "D")), dtype=pl.Date),
        "window_end": pl.Series(np.where(end_i <= n_real - 1, cal_np[np.minimum(end_i, cal_np.size - 1)],
                                          np.datetime64("NaT", "D")), dtype=pl.Date),
        "matured": pl.Series(matured, dtype=pl.Boolean),
    })


def stop_cluster(outcomes: pl.DataFrame, as_of: dt.date, trailing: int, multiple: float) -> dict:
    """SL-hit share of open logged positions per calendar month; the as_of month vs the mean of the
    previous `trailing` months (module docstring)."""
    month = dt.date(as_of.year, as_of.month, 1)
    rows = []
    o = outcomes
    for k in range(trailing, -1, -1):
        s, e = add_months(month, -k), add_months(month, -k + 1)
        closed = pl.coalesce(pl.col("exit_date"), pl.col("window_end"))
        open_ = o.filter((pl.col("date") < e) & (closed.is_null() | (closed >= s))).height
        hits = o.filter((pl.col("outcome") == "sl") & (pl.col("exit_date") >= s) & (pl.col("exit_date") < e)).height
        rows.append({"month": s, "open": open_, "sl_hits": hits, "share": hits / open_ if open_ else None})
    table = pl.DataFrame(rows, schema={"month": pl.Date, "open": pl.Int64, "sl_hits": pl.Int64, "share": pl.Float64})
    prev = table.head(table.height - 1).drop_nulls("share")
    latest = table.tail(1).row(0, named=True)
    if prev.height < trailing or latest["share"] is None:
        return {"status": "not_measurable", "alert": False, "months": table,
                "detail": not_measurable(prev.height, trailing, " of open logged positions")}
    avg = float(prev["share"].mean())
    # a zero trailing mean is no exemption: after a quiet year any stop hit is a cluster (calm-then-crash)
    flag = bool(latest["share"] > multiple * avg)
    return {"status": "alert" if flag else "ok", "alert": flag, "share": latest["share"], "trailing_mean": avg,
            "months": table,
            "detail": (f"{latest['sl_hits']} of {latest['open']} open positions hit their stop in {month:%Y-%m} "
                       f"({latest['share']:.1%}) vs a trailing {trailing}-month mean of {avg:.1%} "
                       f"(alert above {multiple:g}x)")}


def tpsl_drift(preds: pl.DataFrame, outcomes: pl.DataFrame, *, rolling_months: int, alert: float) -> dict:
    """Realized tp-first / sl-first rates of matured windows (outcome not null) in the last
    `rolling_months` matured prediction dates vs the mean logged p_tp / p_sl of the same rows."""
    ev = preds.join(outcomes.filter(pl.col("matured") & pl.col("outcome").is_not_null()).select(*KEYS, "outcome"),
                    on=list(KEYS), how="inner")
    dates = _last_dates(ev, rolling_months)
    if len(dates) < rolling_months:
        return {"status": "not_measurable", "alert": False, "n_months": len(dates),
                "detail": not_measurable(len(dates), rolling_months, " of matured 12m TP/SL windows")}
    ev = ev.filter(pl.col("date").is_in(dates))
    r = ev.select(
        (pl.col("outcome") == "tp").mean().alias("tp"), (pl.col("outcome") == "sl").mean().alias("sl"),
        pl.col("p_tp").mean().alias("p_tp"), pl.col("p_sl").mean().alias("p_sl"),
    ).row(0, named=True)
    d_tp, d_sl = r["tp"] - r["p_tp"], r["sl"] - r["p_sl"]
    flag = bool(abs(d_tp) > alert + _TOL or abs(d_sl) > alert + _TOL)
    return {"status": "alert" if flag else "ok", "alert": flag, "n_months": len(dates), "n_rows": ev.height,
            "realized_tp": r["tp"], "predicted_tp": r["p_tp"], "realized_sl": r["sl"], "predicted_sl": r["p_sl"],
            "detail": (f"TP first {r['tp']:.1%} realized vs {r['p_tp']:.1%} predicted, SL first {r['sl']:.1%} vs "
                       f"{r['p_sl']:.1%} over {ev.height} matured positions in {len(dates)} prediction months "
                       f"(alert beyond +/-{alert:.0%})")}


# the report -------------------------------------------------------------------------------------------


@dataclass
class MonitorReport:
    as_of: dt.date
    synthetic: bool
    active_model: str
    live_ic: dict
    psi: list
    coverage: dict
    calibration: dict
    tpsl: dict
    kill_switch: dict
    alerts: list
    paths: dict[str, Path] = field(default_factory=dict)

    def to_json(self) -> dict:
        """The fixed schema (module docstring); NaN / inf -> null, dates -> ISO strings."""
        return M.to_jsonable({
            "as_of": self.as_of, "synthetic": bool(self.synthetic), "active_model": self.active_model,
            "live_ic": self.live_ic, "psi": self.psi, "coverage": self.coverage, "calibration": self.calibration,
            "tpsl": self.tpsl, "kill_switch": self.kill_switch, "alerts": self.alerts,
        })


def _fmt(x: Any, spec: str = "+.4f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


KILL_SWITCH_STATES = {"switched": "TRIGGERED, switched to b2",
                      "historical_no_action": "would trigger (historical as_of, no action)",
                      "no_change": "TRIGGERED (already not the ensemble, no change)"}


def kill_switch_state(ks: dict) -> str:
    """One-line state of the report's kill_switch section ({"triggered", "action", "detail"}), shared by
    the markdown report and the `ltforecast monitor` echo: an action names what happened, else
    TRIGGERED / not triggered."""
    return KILL_SWITCH_STATES.get(ks.get("action"), "TRIGGERED" if ks["triggered"] else "not triggered")

def render_markdown(rep: dict) -> str:
    """monitor_<as_of>.md from the JSON form of the report."""
    out = [f"# Live monitoring as of {rep['as_of']}", ""]
    if rep["synthetic"]:
        out += ["**SYNTHETIC DATA.** These numbers say nothing about real markets.", ""]
    out += [f"Active model: **{rep['active_model']}**. Inputs: official logged predictions and labels matured by "
            f"{rep['as_of']} only.", ""]
    out += ["## Alerts", ""]
    out += [f"- **{a['severity'].upper()}** {a['name']}: {a['detail']}" for a in rep["alerts"]] or ["- none"]
    out += ["", "## Live IC (logged active-model rank)", "", "| horizon | status | mean | NW t | months | detail |",
            "|---|---|---|---|---|---|"]
    for h, s in rep["live_ic"].items():
        out.append(f"| {h} | {s['status']} | {_fmt(s['mean'])} | {_fmt(s['tstat'], '+.2f')} | {s['n_months']} | "
                   f"{s['detail']} |")
    ks = rep["kill_switch"]
    out += ["", f"Kill switch: {kill_switch_state(ks)}. {ks['detail']}", ""]
    out += ["## Feature drift (PSI on raw values)", "", "| feature | PSI | alert |", "|---|---|---|"]
    out += [f"| {p['feature']} | {_fmt(p['psi'], '.3f')} | {'ALERT' if p['alert'] else ''} |" for p in rep["psi"]]
    cov = rep["coverage"]
    out += ["", "## Coverage", "", f"- universe: {cov['universe']['detail']}"]
    flagged = [r for r in cov["nonnull"] if r["alert"]]
    out.append(f"- non-null rates: {cov['nonnull_detail']}")
    out += [f"  - {r['feature']}: {r['rate']:.1%} vs trailing {r['trailing_mean']:.1%}" for r in flagged]
    out += ["", "## Calibration", "", f"- {rep['calibration']['detail']}", "", "## TP/SL", "",
            f"- drift: {rep['tpsl']['drift']['detail']}", f"- stop cluster: {rep['tpsl']['stop_cluster']['detail']}", ""]
    return "\n".join(out)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, *, as_of: dt.date) -> MonitorReport:
    """Every monitoring section as of `as_of` (module docstring); acts on the kill switch; writes
    data/reports/monitor_<as_of>.json and .md."""
    from ltforecast.labels import delisting_returns
    from ltforecast.pipeline import provenance

    p = mcfg.monitor
    alerts: list[dict] = []
    preds = readable_predictions(store, cfg, as_of)
    keys = preds.select(*KEYS)

    # live IC
    outcome = mcfg.calibration.outcome
    lab_cols = [*(f"excess_{h}" for h in LIVE_HORIZONS), outcome]
    labels = matured_labels(store, keys, as_of, list(dict.fromkeys(lab_cols)))
    live = {}
    for h, lags in zip(LIVE_HORIZONS, (p.nw_lags_3m, p.nw_lags_6m)):
        live[h], ics = live_ic(preds, labels, as_of=as_of, horizon=h, rolling_months=p.rolling_months, lags=lags,
                               alert_below=p.kill_switch_max_mean_ic, min_n=mcfg.ensemble.ic_min_n)
        mix = models_in_window(preds, ics, p.rolling_months)
        if mix:
            live[h]["detail"] += f" ({mix})"
        if live[h]["status"] == "alert":
            alerts.append({"severity": "warning", "name": f"live_ic_{h}", "detail": live[h]["detail"]})

    # feature drift and coverage (no labels: as of the latest features date)
    stock = catalog.names(kind="stock")
    window = (store.scan("features_raw").filter(pl.col("date") <= as_of).select("date").unique().sort("date")
              .tail(p.nonnull_trailing_months + 1).collect()["date"].to_list())
    raw = store.scan("features_raw").filter(pl.col("date").is_in(window)).select("date", *stock).collect()
    if window:
        ref = load_psi_reference(store, cfg, stock, p.psi_bins)
        psi = psi_table(ref, raw.filter(pl.col("date") == window[-1]), stock, p.psi_alert)
    else:
        psi = [{"feature": f, "psi": None, "alert": False} for f in stock]
    for r in psi:
        if r["alert"]:
            alerts.append({"severity": "warning", "name": f"psi_{r['feature']}",
                           "detail": f"PSI {r['psi']:.3f} > {p.psi_alert} on {window[-1]} vs the development period"})
    counts = (store.scan("universe").filter(pl.col("date") <= as_of).group_by("date")
              .agg(pl.col("in_universe").sum().alias("n")).collect())
    uni = universe_change(counts, as_of, p.universe_change_alert)
    if uni["alert"]:
        alerts.append({"severity": "warning", "name": "universe_count", "detail": uni["detail"]})
    nn = nonnull_drift(raw, stock, as_of, p.nonnull_trailing_months, p.nonnull_change_alert)
    for r in nn:
        if r["alert"]:
            alerts.append({"severity": "warning", "name": f"nonnull_{r['feature']}",
                           "detail": f"non-null rate {r['rate']:.1%} vs trailing mean {r['trailing_mean']:.1%}"})
    nn_detail = (not_measurable(max(len(window) - 1, 0), 1, ": no previous features date") if not nn else
                 f"{sum(r['alert'] for r in nn)} of {len(nn)} features moved > {p.nonnull_change_alert:.0%} points vs "
                 f"the trailing {min(len(window) - 1, p.nonnull_trailing_months)}-date mean")
    coverage = {"status": "alert" if uni["alert"] or any(r["alert"] for r in nn) else
                ("not_measurable" if uni["status"] == "not_measurable" and not nn else "ok"),
                "universe": uni, "nonnull": nn, "nonnull_detail": nn_detail}

    # calibration drift
    calib = calibration_drift(
        preds, labels, outcome=outcome, as_of=as_of, rolling_months=p.rolling_months,
        coverage_range=mcfg.criteria.coverage_range, prob_bins=mcfg.metrics.prob_bins,
        min_bin_rows=mcfg.calibration.min_bin_rows,
    )
    if calib["alert"]:
        alerts.append({"severity": "warning", "name": "interval_coverage", "detail": calib["detail"]})

    # TP/SL drift and stop clusters
    tpsl = _tpsl_section(store, cfg, preds, as_of, p, delisting_returns)
    for name in ("drift", "stop_cluster"):
        if tpsl[name]["alert"]:
            alerts.append({"severity": "warning", "name": f"tpsl_{name}", "detail": tpsl[name]["detail"]})

    # kill switch: judged on the ensemble's own logged ranks after the last kill switch only
    since = kill_switch_since(store)
    ks_ic, _ = live_ic(kill_switch_predictions(preds, since), labels, as_of=as_of, horizon="3m",
                       rolling_months=p.rolling_months, lags=p.nw_lags_3m, alert_below=p.kill_switch_max_mean_ic,
                       min_n=mcfg.ensemble.ic_min_n)
    triggered, detail = kill_switch_decision(ks_ic, p)
    detail += (" [ensemble-logged predictions only" + (f", dated after the kill switch of {since}" if since else "")
               + "]")
    active, detail, action = apply_kill_switch(store, triggered, detail, as_of)
    if action == "historical_no_action":
        alerts.insert(0, {"severity": "warning", "name": "kill_switch_historical", "detail": detail})
    elif triggered:
        alerts.insert(0, {"severity": "critical", "name": "kill_switch", "detail": detail})

    rep = MonitorReport(
        as_of=as_of, synthetic=bool(provenance(store).get("synthetic")), active_model=active, live_ic=live,
        psi=psi, coverage=coverage, calibration=calib, tpsl=tpsl,
        kill_switch={"triggered": triggered, "action": action, "detail": detail}, alerts=alerts,
    )
    js, md = report_paths(store, as_of)
    data = rep.to_json()
    _write_atomic(js, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _write_atomic(md, render_markdown(data))
    rep.paths = {"json": js, "md": md}
    return rep


def _tpsl_section(store: Store, cfg: Config, preds: pl.DataFrame, as_of: dt.date, p: MonitorParams,
                  delisting_returns) -> dict:
    """{"status", "drift", "stop_cluster"} (module docstring)."""
    pos = preds.filter(pl.col("tp_level").is_not_null() | pl.col("sl_level").is_not_null()) \
        if preds.height else preds
    if preds.height and pos.is_empty():
        na = {"status": "not_applicable", "alert": False, "detail": "hold chosen: no TP/SL levels were logged"}
        return {"status": "not_applicable", "drift": na, "stop_cluster": dict(na)}
    horizon = cfg.labels.horizons[cfg.labels.barriers.horizon]
    # positions still relevant: matured windows of the last rolling months and the stop-cluster months
    oldest = add_months(as_of, -(p.rolling_months + 1) - math.ceil(horizon / 21) - 1)
    pos = pos.filter(pl.col("date") >= oldest) if pos.height else pos
    if pos.is_empty():
        outcomes = barrier_outcomes(pos, pl.DataFrame(), pl.DataFrame(), pl.Series([], dtype=pl.Date), horizon, None)
    else:
        calendar = (store.scan("benchmark_daily").filter(pl.col("date") <= as_of).select("date").collect()
                    .to_series().sort())
        sids = pos["security_id"].unique().to_list()
        prices = (store.scan("prices_daily")
                  .filter(pl.col("security_id").is_in(sids) & (pl.col("date") >= pos["date"].min())
                          & (pl.col("date") <= as_of))
                  .select("security_id", "date", "open", "close", "adj_close").collect())
        secs = store.scan("securities").collect()
        delist = delisting_returns(secs, cfg.delisting, calendar).filter(pl.col("date") <= as_of)
        outcomes = barrier_outcomes(pos, prices, delist, calendar, horizon, cfg.labels.stale_price_days)
    drift = tpsl_drift(preds, outcomes, rolling_months=p.rolling_months, alert=p.tpsl_drift_alert)
    cluster = stop_cluster(outcomes, as_of, p.rolling_months, p.stop_cluster_multiple)
    cluster.pop("months", None)
    status = "alert" if drift["alert"] or cluster["alert"] else (
        "ok" if drift["status"] == "ok" or cluster["status"] == "ok" else "not_measurable")
    return {"status": status, "drift": drift, "stop_cluster": cluster}

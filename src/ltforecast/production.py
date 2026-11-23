"""Phase 10 production (plan 10, DESIGN_710 E): the monthly job and the annual retrain.

monthly(store, cfg, mcfg, catalog, *, date=None, refresh=True, now, checks="enforce") -> MonthlyResult
  1. refresh: real (vendor) raw data -> download Sharadar + FRED again; synthetic raw data or
     refresh=False -> skipped, and said so.
  2. build -> check -> labels -> features (`steps.*`). checks="enforce" (default) raises ChecksFailed on
     any FAIL after writing data/reports/checks_<run>.json, before anything is scored or archived;
     checks="warn" (tiny test universes) continues and records the failed checks in the log row and report.
     The history-wide universe_count_stability check is judged on the latest month-end(s) only
     (`scope_universe_check`): an old jump is a warning, a jump into the newest month a FAIL.
  3. score the FULL universe at `date` (default: the latest complete month-end that has features) with
     models/final, plus the active-model columns of the current deployment (`deploy.with_active_columns`).
  4. archive (immutable): data/predictions/date=YYYY-MM-DD/run=<UTC stamp>.parquet, created with an
     exclusive create (an existing file is never overwritten: FileExistsError), plus one index row in
     data/predictions/log.jsonl (appended, fsynced). A run is OFFICIAL only if it is the first logged run
     for that date, the date is the latest complete month-end of the price data at run time, and the final
     models' trained_through < date, and models/final is the deployed run (a holdout / retrain / kill-switch
     decision names the run_id it was taken on: any other models/final scores as NOT DEPLOYED,
     `deploy.deployment_mismatch`). Re-runs (rerun=true) and backfills (backfill=true) are archived with
     official=false. A run whose checks FAILED (continued under checks="warn") on data not marked synthetic
     is never official either, and such a row does not count as an earlier run of its date: the clean run
     after the data is fixed is the official one (`checks_tainted`; on synthetic data, the tiny-universe
     path warn exists for, a warn run is judged by the other rules only).
     Only official rows feed monitoring (live IC, kill switch). The row's `verdict` is the
     effective TP/SL verdict (`report.tpsl_verdict`: walk-forward AND locked holdout), with verdict_basis
     and the walk_forward_verdict of models/final.
  5. monitor.run(as_of=date) -> data/reports/monitor_<date>.{json,md}.
  6. data/reports/monthly_<date>.md: run facts, checks, top / bottom names by the active rank, alerts. A
     non-official run of a date that already has an official run writes
     data/reports/runs/monthly_<date>_run=<stamp>.md instead (the official month's report is kept).
  `now` is passed in (the CLI uses the clock), so every rule is testable.

"Latest complete month-end": the last trading day of each month in the price calendar; the calendar's
final month counts only when its last date is the month's last weekday (a run on the 2nd trading day
of a month sees the previous month as the latest; a month ending on a holiday counts once the next
month's prices exist).

retrain(store, cfg, mcfg, catalog, *, through, now) -> RetrainResult
  Allowed only after the one-time holdout evaluation (data/holdout/RESULT.json, else HoldoutLockedError
  before anything runs); the HoldoutToken comes from `holdout.post_holdout_token`. Trains a candidate on
  every period with labels matured by `through` (`pipeline.train` / `pipeline.fit_final` with the token and
  out_dir = data/models/candidates/<run_id>/; models/final is not touched). Promotion rule (pre-set,
  production.retrain_ic_tolerance): on the prediction dates both the incumbent OOF and the candidate OOF
  cover, candidate mean IC >= incumbent mean IC - tolerance AND the candidate passes at least as many of
  the six criteria (train reports) -> promote: models/final moves to data/models/archive/<incumbent final
  run_id> and a copy of the candidate's final takes its place (renames, rolled back on failure); the
  deployment keeps its active model (decided_by="retrain"; b2 is never switched to the ensemble). Else
  keep. Both outcomes append a row with both models' numbers to data/models/retrain_log.jsonl; the latest
  promoted row names the incumbent OOF / report for the next retrain (default: data/models/oof +
  data/reports/train_report.json).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from ltforecast import monitor
from ltforecast.dataset import KEYS, HoldoutLockedError
from ltforecast.validation import metrics as M

if TYPE_CHECKING:
    from ltforecast.config import Config
    from ltforecast.features.catalog import Catalog
    from ltforecast.modelconfig import ModelConfig
    from ltforecast.quality import CheckResult
    from ltforecast.store import Store

Echo = Callable[[str], None]
CHECK_MODES = ("enforce", "warn")


class ChecksFailed(RuntimeError):
    """A data-quality check FAILED under checks="enforce": nothing was scored or archived."""

    def __init__(self, failed: list, report: Path):
        self.failed, self.report = failed, report
        names = ", ".join(r.name for r in failed)
        super().__init__(f"data-quality checks failed ({names}); report {report}. Fix the data, or run with "
                         "--checks warn only for a tiny test universe")


def _silent(_: str) -> None:
    pass


def _utc(now: dt.datetime) -> dt.datetime:
    """`now` in UTC (naive `now` is taken as UTC)."""
    return now.astimezone(dt.UTC) if now.tzinfo else now.replace(tzinfo=dt.UTC)


def run_stamp(now: dt.datetime) -> str:
    """Colon-free UTC timestamp of a run, e.g. 20261118T093000Z (naive `now` is taken as UTC)."""
    return _utc(now).strftime("%Y%m%dT%H%M%SZ")


# step 1: refresh ----------------------------------------------------------------------------------------


def refresh_data(store: Store, cfg: Config, echo: Echo) -> None:
    """Download every Sharadar table and the FRED series again into data/raw (as `ingest sharadar` and
    `ingest fred` do). Refuses over synthetic raw data (`synthetic.guard_vendor_write`)."""
    from ltforecast.ingest import fred, sharadar, synthetic
    from ltforecast.pit import tables

    synthetic.guard_vendor_write(store, False)
    for t in sharadar.TABLES:
        echo(f"requesting {t} export ...")
        df = sharadar.download_table(t)
        echo(f"{t}: {df.height:,} rows -> {store.write_raw('sharadar', t, df)}")
    start = cfg.dates.history_start.replace(year=cfg.dates.history_start.year - 2)
    frames = [fred.fetch_series(s, start) for s in cfg.macro]
    store.write_raw("fred", "OBSERVATIONS", tables.build_macro(frames))
    echo(f"FRED: {len(frames)} series refreshed")


# step 2: data steps --------------------------------------------------------------------------------------


def _step(name: str) -> Callable:
    def call(cfg: Config, *, echo: Echo | None = None, **kw):
        from ltforecast import steps

        return getattr(steps, name)(cfg, echo=echo, **kw)
    call.__name__ = name
    return call


# the data steps in order; tests replace entries
DATA_STEPS: dict[str, Callable] = {
    "build": _step("build_core"),
    "check": _step("run_checks"),
    "labels": _step("run_labels"),
    "features": _step("run_features"),
}


UNIVERSE_CHECK = "universe_count_stability"


def scope_universe_check(store: Store, cfg: Config, results: list) -> list:
    """The monthly gate judges `universe_count_stability` on what the refresh can have changed: the
    month-over-month count changes INTO the latest complete month-end of the price calendar and any later
    (running-month) universe date. A FAIL caused only by older month-ends (already in the history at the
    previous run; monitoring alerts on the newest change) becomes status "warn", its full-history detail
    kept. A jump in the latest month(s) stays a FAIL. Without a universe / price table: unchanged."""
    from ltforecast.quality import CheckResult

    idx = [i for i, r in enumerate(results) if r.name == UNIVERSE_CHECK and r.status == "fail"]
    if not idx:
        return results
    try:
        counts = (store.scan("universe").group_by("date").agg(pl.col("in_universe").sum().alias("n"))
                  .sort("date").collect())
        latest = latest_month_end(price_calendar(store))
    except FileNotFoundError:
        return results
    # as quality.check_universe_counts: months before the universe first has members are warm-up
    counts = (counts.filter((pl.col("n") > 0).cum_max())
              .with_columns((pl.col("n") / pl.col("n").shift(1) - 1).alias("chg")))
    if counts.is_empty():
        return results
    last = counts["date"].max()
    since = latest if latest is not None and latest <= last else last
    limit = cfg.quality.max_monthly_count_change
    jumps = counts.filter((pl.col("date") >= since) & (pl.col("chg").abs() > limit))
    out = list(results)
    for i in idx:
        hist = results[i].detail
        if jumps.is_empty():
            out[i] = CheckResult(UNIVERSE_CHECK, "warn",
                                 f"history only (not the latest month): {hist}; the count change into month-ends "
                                 f"from {since} is within {limit:.0%}")
        else:
            out[i] = CheckResult(UNIVERSE_CHECK, "fail",
                                 f"latest month-end(s) from {since}: {jumps.height} with |count change| > "
                                 f"{limit:.0%}: {jumps.select('date', 'n', 'chg').rows()}; full history: {hist}")
    return out


def run_data_steps(store: Store, cfg: Config, *, checks: str, stamp: str, echo: Echo,
                   today: dt.date | None = None) -> tuple[list, Path]:
    """build -> check -> labels -> features. The check results go to data/reports/checks_<stamp>.json;
    `today` (the run's clock) bounds the "filed after today" check.
    universe_count_stability is re-judged on the latest month-end(s) (`scope_universe_check`).
    checks="enforce": any FAIL raises ChecksFailed right after the check report is written (labels and
    features are not rebuilt). Returns (check results, check report path)."""
    if checks not in CHECK_MODES:
        raise ValueError(f"checks must be one of {CHECK_MODES}, got {checks!r}")
    DATA_STEPS["build"](cfg, echo=echo)
    results = list(DATA_STEPS["check"](cfg, echo=echo, **({"today": today} if today is not None else {})))
    scoped = scope_universe_check(store, cfg, results)
    for before, after in zip(results, scoped):
        if before.status == "fail" and after.status != "fail":
            echo(f"{after.name}: the FAIL is in older month-ends only; judged on the latest month here -> "
                 f"{after.status} ({after.detail})")
    results = scoped
    failed = [r for r in results if r.status == "fail"]
    path = store.root / "reports" / f"checks_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    aborted = bool(failed) and checks == "enforce"
    path.write_text(json.dumps({
        "run": stamp, "mode": checks, "aborted": aborted,
        "results": [dataclasses.asdict(r) for r in results],
    }, indent=2) + "\n")
    if aborted:
        raise ChecksFailed(failed, path)
    if failed:
        echo(f"WARNING: {len(failed)} data-quality checks FAILED; continuing because checks=warn")
    DATA_STEPS["labels"](cfg, echo=echo)
    DATA_STEPS["features"](cfg, echo=echo)
    return results, path


# step 3: dates and scoring -------------------------------------------------------------------------------


def latest_month_end(calendar: pl.Series) -> dt.date | None:
    """The last trading day of the latest COMPLETE month of `calendar` (module docstring)."""
    from ltforecast.universe import month_end_dates

    cal = calendar.drop_nulls().unique().sort()
    if cal.is_empty():
        return None
    ends = month_end_dates(cal)
    last = cal.max()
    nxt = (last.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    last_weekday = nxt - dt.timedelta(days=1)
    while last_weekday.weekday() >= 5:
        last_weekday -= dt.timedelta(days=1)
    if last < last_weekday:  # the final month is still running
        ends = ends.filter(ends < dt.date(last.year, last.month, 1))
    return ends.max() if ends.len() else None


def price_calendar(store: Store) -> pl.Series:
    return store.scan("prices_daily").select(pl.col("date").unique()).collect().to_series().sort()


def default_date(store: Store, latest: dt.date | None) -> dt.date:
    """The latest features date on or before `latest` (the latest complete month-end)."""
    q = store.scan("features").select(pl.col("date").unique())
    if latest is not None:
        q = q.filter(pl.col("date") <= latest)
    d = q.collect().to_series().max()
    if d is None:
        raise ValueError("no features date to score: run `ltforecast features` first")
    return d


def score_date(store: Store, cfg: Config, date: dt.date) -> tuple[pl.DataFrame, dict]:
    """`pipeline.score` of the full universe cross-section of `date` with models/final, plus the active
    columns of the current deployment. Returns (frame, info) with info: final_run_id, trained_through,
    k_tp, k_sl, tp_bounds, sl_bounds, verdict (effective: `report.tpsl_verdict`), verdict_basis,
    walk_forward_verdict (models/final's own), active_model, deployment (its json) and
    deployment_mismatch (None, or why models/final is not the deployed run: then active_model is "none",
    NOT DEPLOYED, and the run is not official; `deploy.deployment_mismatch`)."""
    from ltforecast.models.deploy import effective_deployment, read_deployment, with_active_columns
    from ltforecast.pipeline import final_dir, load_final, score
    from ltforecast.report import tpsl_verdict

    models = load_final(final_dir(store))
    on_date = pl.col("date") == date
    feats = store.scan("features").filter(on_date).collect()
    if feats.is_empty():
        raise ValueError(f"no features on {date}: score a month-end that `ltforecast features` built")
    raw = store.scan("features_raw").filter(on_date).collect()
    prices = store.scan("prices_daily").filter(pl.col("date") <= date).select("security_id", "date", "adj_close")
    out = score(models, feats, raw, prices, store.scan("securities").collect(), dates=[date])
    run_id = models.meta.get("run_id")
    stored = read_deployment(store)
    dep = effective_deployment(stored, run_id)
    out = with_active_columns(out, dep.active)
    verdict, basis = tpsl_verdict(store, models)
    b = models.meta.get("barriers", {})
    return out, {
        "final_run_id": run_id, "trained_through": models.trained_through,
        "k_tp": models.k_tp, "k_sl": models.k_sl, "tp_bounds": b.get("tp_bounds"), "sl_bounds": b.get("sl_bounds"),
        "verdict": verdict, "verdict_basis": basis, "walk_forward_verdict": models.verdict,
        "active_model": dep.active, "deployment": stored.to_json(),
        "deployment_mismatch": None if dep is stored else dep.reason,
    }


# step 4: the immutable prediction log ------------------------------------------------------------------------


def checks_tainted(checks_failed: Sequence[str] | None, synthetic: bool | None) -> bool:
    """A run whose data checks FAILED (continued under checks="warn") on data not known to be synthetic:
    never official, and it does not take the date from a later clean run (module docstring)."""
    return bool(checks_failed) and synthetic is not True


def official_status(log_rows: list[dict], date: dt.date, latest: dt.date | None, trained_through: dt.date,
                    *, deployment_mismatch: str | None = None, checks_failed: Sequence[str] = (),
                    synthetic: bool | None = None) -> dict:
    """{"official", "rerun", "backfill", "reason"} of a new run for `date` (module docstring).
    `deployment_mismatch` (score_date's info): models/final is not the deployed run -> not official.
    `checks_failed` / `synthetic`: FAILED checks on real (or unknown-provenance) data -> not official
    (`checks_tainted`); such logged rows are not counted as an earlier run of the date."""
    rerun = any(r["date"] == date.isoformat() and not checks_tainted(r.get("checks_failed"), r.get("synthetic"))
                for r in log_rows)
    backfill = latest is None or date != latest
    in_sample = not trained_through < date
    reasons = [] if deployment_mismatch is None else [f"not deployed: {deployment_mismatch}"]
    if checks_tainted(checks_failed, synthetic):
        reasons.append(f"checks failed under --checks warn on real data: {', '.join(checks_failed)}")
    if rerun:
        reasons.append(f"re-run: {date} was already logged")
    if backfill:
        reasons.append(f"backfill: {date} is not the latest month-end of the price data ({latest})")
    if in_sample:
        reasons.append(f"in-sample: the final models were trained through {trained_through}")
    official = not reasons
    return {"official": official, "rerun": rerun, "backfill": backfill,
            "reason": "official: first run on the latest month-end, out of sample" if official else "; ".join(reasons)}


def archive_path(store: Store, date: dt.date, stamp: str) -> Path:
    return monitor.predictions_dir(store) / f"date={date.isoformat()}" / f"run={stamp}.parquet"


def write_exclusive(path: Path, data: bytes) -> None:
    """Create `path` with `data`, then make it read-only; FileExistsError if it exists (an archived
    prediction file is never overwritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o444)


def append_log(store: Store, row: dict) -> None:
    path = monitor.log_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(M.to_jsonable(row), sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def archive_predictions(store: Store, frame: pl.DataFrame, *, date: dt.date, stamp: str, info: dict, status: dict,
                        checks_mode: str, checks_failed: list[str], synthetic: bool | None,
                        commit: str | None = None) -> dict:
    """Write the run's predictions (exclusive create) and append its log row. Returns the row."""
    buf = io.BytesIO()
    frame.write_parquet(buf)
    data = buf.getvalue()
    path = archive_path(store, date, stamp)
    write_exclusive(path, data)
    if commit is None:
        from ltforecast.validation.experiments import git_state

        commit = git_state()[0]
    row = {
        "date": date, "run": stamp, "path": path.relative_to(store.root).as_posix(), "commit": commit,
        "final_run_id": info.get("final_run_id"), "trained_through": info.get("trained_through"),
        "active_model": info.get("active_model"), "n_rows": frame.height,
        "sha256": hashlib.sha256(data).hexdigest(), "checks_mode": checks_mode, "checks_failed": checks_failed,
        "k_tp": info.get("k_tp"), "k_sl": info.get("k_sl"), "tp_bounds": info.get("tp_bounds"),
        "sl_bounds": info.get("sl_bounds"), "verdict": info.get("verdict"),
        "verdict_basis": info.get("verdict_basis"), "walk_forward_verdict": info.get("walk_forward_verdict"),
        "synthetic": synthetic, **status,
    }
    append_log(store, row)
    return M.to_jsonable(row)


# step 6: the monthly report ---------------------------------------------------------------------------------


def monthly_markdown(frame: pl.DataFrame, row: dict, checks: list, mon: monitor.MonitorReport | None, *,
                     tickers: pl.DataFrame | None, top_n: int, refreshed: str) -> str:
    out = [f"# Monthly forecast {row['date']}", ""]
    if row.get("synthetic"):
        out += ["**SYNTHETIC DATA.** Simulated inputs: nothing here describes real stocks.", ""]
    out += [
        f"- run {row['run']} ({'OFFICIAL' if row['official'] else 'not official'}): {row['reason']}",
        f"- data refresh: {refreshed}",
        f"- final models {row['final_run_id']} trained through {row['trained_through']}; commit {row['commit']}",
        f"- active model: {row['active_model']}; {row['n_rows']} stocks scored; archived to {row['path']} "
        f"(sha256 {row['sha256'][:12]})",
        f"- checks ({row['checks_mode']}): "
        + (f"FAILED {', '.join(row['checks_failed'])}" if row["checks_failed"] else "no FAIL")
        + f" ({sum(c.status == 'warn' for c in checks)} warnings)",
        "",
    ]
    if row["active_model"] == "none":
        out += ["## NOT DEPLOYED", "", "No model is deployed: no rank or probability is published.", ""]
    else:
        ranked = frame.drop_nulls("active_rank_pct")
        if tickers is not None:
            ranked = ranked.join(tickers, on="security_id", how="left")
        else:
            ranked = ranked.with_columns(pl.col("security_id").cast(pl.String).alias("ticker"))
        # q10/q50/q90 are LOG excess returns; shown as simple 12m excess returns (expm1), with the ticker
        # report's own formatter so both reports print identical numbers for the same stock and date
        from ltforecast.report import _pct, _simple

        out += ["q10 / q50 / q90: 12-month excess return vs the universe benchmark, simple (not log) returns.", ""]
        for title, desc in ((f"Top {top_n}", True), (f"Bottom {top_n}", False)):
            part = ranked.sort("active_rank_pct", descending=desc).head(top_n)
            out += [f"## {title} by the {row['active_model']} rank", "",
                    "| ticker | rank pct | P(beat) | q10 | q50 | q90 |", "|---|---|---|---|---|---|"]
            out += [f"| {r['ticker']} | {r['active_rank_pct']:.1%} | {_pct(r['active_prob'])} | "
                    f"{_pct(_simple(r['q10']), True)} | {_pct(_simple(r['q50']), True)} | "
                    f"{_pct(_simple(r['q90']), True)} |" for r in part.iter_rows(named=True)]
            out.append("")
    if mon is not None:
        js = mon.to_json()
        out += ["## Alerts", ""]
        out += [f"- **{a['severity'].upper()}** {a['name']}: {a['detail']}" for a in js["alerts"]] or ["- none"]
        ic = js["live_ic"]["3m"]
        out += ["", "## Model health", "", f"- live 3m IC: {ic['detail']}",
                f"- kill switch: {js['kill_switch']['detail']}", f"- monitor report: monitor_{js['as_of']}.md", ""]
    out += ["Treat as one input, not a decision.", ""]
    return "\n".join(out)


def monthly_report_path(store: Store, date: dt.date, stamp: str, *, official: bool, log_rows: list[dict]) -> Path:
    """data/reports/monthly_<date>.md, unless an OFFICIAL run of `date` is already logged (`log_rows`: the
    log before this run) and this run is not official: then data/reports/runs/monthly_<date>_run=<stamp>.md,
    so a re-run never overwrites the official month's report."""
    name = f"monthly_{date.isoformat()}"
    taken = any(r.get("official") and r["date"] == date.isoformat() for r in log_rows)
    if taken and not official:
        return store.root / "reports" / "runs" / f"{name}_run={stamp}.md"
    return store.root / "reports" / f"{name}.md"


# monthly ------------------------------------------------------------------------------------------------------


@dataclass
class MonthlyResult:
    date: dt.date
    run: str
    official: bool
    rerun: bool
    backfill: bool
    prediction_path: Path
    log_row: dict
    checks: list
    checks_report: Path
    monitor: monitor.MonitorReport | None
    report_path: Path
    summary: str = ""


def monthly(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, *, date: dt.date | None = None,
            refresh: bool = True, now: dt.datetime, checks: str = "enforce", echo: Echo | None = None
            ) -> MonthlyResult:
    """The monthly job (module docstring, steps 1-6)."""
    from ltforecast.ingest import synthetic
    from ltforecast.pipeline import provenance

    echo = echo or _silent
    if checks not in CHECK_MODES:
        raise ValueError(f"checks must be one of {CHECK_MODES}, got {checks!r}")
    stamp = run_stamp(now)

    # 1. refresh
    if not refresh:
        refreshed = "skipped (--no-refresh)"
    elif synthetic.raw_is_synthetic(store):
        refreshed = "skipped: synthetic raw data (no vendor download)"
    else:
        refresh_data(store, cfg, echo)
        refreshed = "Sharadar and FRED downloaded"
    echo(f"refresh: {refreshed}")

    # 2. data steps
    results, checks_report = run_data_steps(store, cfg, checks=checks, stamp=stamp, echo=echo,
                                             today=_utc(now).date())
    failed = [r.name for r in results if r.status == "fail"]

    # 3. score
    latest = latest_month_end(price_calendar(store))
    date = default_date(store, latest) if date is None else date
    frame, info = score_date(store, cfg, date)
    trained_through = info["trained_through"]
    if isinstance(trained_through, str):
        trained_through = dt.date.fromisoformat(trained_through)

    # 4. archive
    synth = provenance(store).get("synthetic")
    log_rows = monitor.read_log(store)
    status = official_status(log_rows, date, latest, trained_through,
                             deployment_mismatch=info.get("deployment_mismatch"), checks_failed=failed,
                             synthetic=synth)
    row = archive_predictions(store, frame, date=date, stamp=stamp, info=info, status=status, checks_mode=checks,
                              checks_failed=failed, synthetic=synth)
    pred_path = store.root / row["path"]
    echo(f"predictions -> {pred_path} ({'OFFICIAL' if status['official'] else 'not official'}: {status['reason']})")

    # 5. monitor
    mon = monitor.run(store, cfg, mcfg, catalog, as_of=date)

    # 6. report
    try:
        tickers = store.scan("securities").select("security_id", "ticker").unique("security_id").collect()
    except FileNotFoundError:
        tickers = None
    report = monthly_report_path(store, date, stamp, official=status["official"], log_rows=log_rows)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(monthly_markdown(frame, row, results, mon, tickers=tickers,
                                       top_n=mcfg.production.report_top_n, refreshed=refreshed))
    summary = (f"{date}: {frame.height} stocks scored, active model {info['active_model']}, "
               f"{'OFFICIAL' if status['official'] else 'not official'}; {len(mon.alerts) if mon else 0} alerts; "
               f"report {report}")
    echo(summary)
    return MonthlyResult(date=date, run=stamp, official=status["official"], rerun=status["rerun"],
                         backfill=status["backfill"], prediction_path=pred_path, log_row=row, checks=results,
                         checks_report=checks_report, monitor=mon, report_path=report, summary=summary)


# retrain ------------------------------------------------------------------------------------------------------


@dataclass
class RetrainResult:
    run_id: str
    candidate_dir: Path
    promoted: bool
    decision: dict
    archive_dir: Path | None = None
    deployment: Any | None = None
    log_row: dict = field(default_factory=dict)


def candidates_dir(store: Store) -> Path:
    return store.root / "models" / "candidates"


def archive_dir(store: Store) -> Path:
    return store.root / "models" / "archive"


def retrain_log_path(store: Store) -> Path:
    return store.root / "models" / "retrain_log.jsonl"


def _post_holdout_token(store: Store, experiments_dir: Path | str | None = None):
    """The HoldoutToken for a retrain (holdout.py issues it only after RESULT.json exists). With the
    experiment log, a rebuilt data directory gets the "restore the result, do not re-evaluate" message."""
    from ltforecast.holdout import post_holdout_token

    return post_holdout_token(store, experiments_dir=experiments_dir)


def incumbent_sources(store: Store) -> tuple[Path, Path]:
    """(OOF forecast.parquet, train_report.json) of the model in models/final: the latest promoted
    candidate's (retrain_log.jsonl), else the live train outputs."""
    from ltforecast.pipeline import run_paths

    rp = run_paths(store)
    src = (rp.oof / "forecast.parquet", rp.reports / "train_report.json")
    path = retrain_log_path(store)
    if path.exists():
        for line in reversed(path.read_text().splitlines()):
            r = json.loads(line) if line.strip() else {}
            if r.get("promoted"):
                cand = run_paths(store, store.root / r["candidate_dir"])
                return cand.oof / "forecast.parquet", cand.reports / "train_report.json"
    return src


def criteria_passed(report: dict) -> int:
    """Number of the six criteria with status "pass" in a train_report.json dict."""
    return sum(c.get("status") == "pass" for c in report.get("criteria", []))


def promotion_decision(incumbent_oof: pl.DataFrame, candidate_oof: pl.DataFrame, labels: pl.DataFrame, *,
                       incumbent_passed: int, candidate_passed: int, tolerance: float, target: str = "target",
                       min_n: int = 10) -> dict:
    """The pre-set promotion rule. OOFs: date, security_id, pred; labels: date, security_id, `target`.
    Mean rank IC of each on the prediction dates BOTH cover; promote iff candidate mean IC >= incumbent
    mean IC - `tolerance` and candidate_passed >= incumbent_passed."""
    common = (incumbent_oof.select("date").unique().join(candidate_oof.select("date").unique(), on="date")
              ["date"].sort().to_list())

    def mean_ic(oof: pl.DataFrame) -> tuple[float, int]:
        ev = oof.filter(pl.col("date").is_in(common)).select(*KEYS, "pred").join(
            labels.select(*KEYS, target), on=list(KEYS), how="inner")
        ic = M.ic_by_date(ev, "pred", target, min_n)
        return (float(ic["ic"].mean()) if ic.height else float("nan")), ic.height

    out = {"n_common_dates": len(common), "first_common": common[0] if common else None,
           "last_common": common[-1] if common else None, "tolerance": tolerance,
           "incumbent_criteria_passed": incumbent_passed, "candidate_criteria_passed": candidate_passed}
    if not common:
        return out | {"incumbent_mean_ic": None, "candidate_mean_ic": None, "ic_ok": False,
                      "criteria_ok": candidate_passed >= incumbent_passed, "promote": False,
                      "reason": "keep: the incumbent and candidate OOF share no prediction date"}
    inc, n_inc = mean_ic(incumbent_oof)
    cand, n_cand = mean_ic(candidate_oof)
    ic_ok = cand == cand and inc == inc and cand >= inc - tolerance
    crit_ok = candidate_passed >= incumbent_passed
    promote = bool(ic_ok and crit_ok)
    why = (f"candidate mean IC {cand:+.4f} vs incumbent {inc:+.4f} - {tolerance} on {len(common)} common dates "
           f"({'ok' if ic_ok else 'worse'}); criteria passed {candidate_passed} vs {incumbent_passed} "
           f"({'ok' if crit_ok else 'fewer'})")
    return out | {"incumbent_mean_ic": inc, "candidate_mean_ic": cand, "incumbent_ic_months": n_inc,
                  "candidate_ic_months": n_cand, "ic_ok": bool(ic_ok), "criteria_ok": crit_ok, "promote": promote,
                  "reason": ("promote: " if promote else "keep the incumbent: ") + why}


def promote_final(store: Store, candidate_final: Path) -> Path | None:
    """Replace models/final with a copy of `candidate_final`; the old final moves to
    models/archive/<its run_id>. Each step is a rename; a failure restores the old final. Returns the
    archive path (None when there was no final yet)."""
    from ltforecast.pipeline import final_dir

    if not (candidate_final / "metadata.json").exists():
        raise FileNotFoundError(f"{candidate_final}/metadata.json missing: not a fit_final output")
    live = final_dir(store)
    tag = uuid.uuid4().hex
    tmp = live.with_name(f"{live.name}.promote-{tag}")
    shutil.copytree(candidate_final, tmp)
    dest = None
    try:
        if live.exists():
            meta = live / "metadata.json"
            old_id = json.loads(meta.read_text()).get("run_id") if meta.exists() else None
            dest = archive_dir(store) / (old_id or f"unknown-{tag}")
            if dest.exists():
                dest = dest.with_name(f"{dest.name}-{tag}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(live, dest)
        try:
            os.replace(tmp, live)
        except BaseException:
            if dest is not None and dest.exists():
                os.replace(dest, live)
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest


def retrain(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, *, through: dt.date,
            now: dt.datetime | None = None, echo: Echo | None = None) -> RetrainResult:
    """The annual retrain and promotion (module docstring)."""
    from ltforecast import pipeline
    from ltforecast.dataset import PERIODS
    from ltforecast.models.deploy import Deployment, read_deployment, write_deployment
    from ltforecast.validation.experiments import git_state

    echo = echo or _silent
    if not monitor.holdout_result_path(store).exists():
        raise HoldoutLockedError(
            f"retrain refused: {monitor.holdout_result_path(store)} does not exist. The holdout must stay unseen "
            "until the one-time evaluation (`ltforecast holdout`) has run")
    token = _post_holdout_token(store, mcfg.experiments_dir)
    now = now or dt.datetime.now(dt.UTC)
    run_id = f"{run_stamp(now)}-{uuid.uuid4().hex[:8]}"
    out = candidates_dir(store) / run_id
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    inc_oof_path, inc_report_path = incumbent_sources(store)
    for p in (inc_oof_path, inc_report_path):
        if not p.exists():
            raise FileNotFoundError(f"incumbent {p} missing: run `ltforecast train` and `fit-final` first")

    echo(f"retrain candidate {run_id}: every period with labels matured by {through} -> {out}")
    periods = tuple(PERIODS)
    pipeline.train(store, cfg, mcfg, catalog, through=through, periods=periods, unlock=token, out_dir=out)
    pipeline.fit_final(store, cfg, mcfg, catalog, through=through, periods=periods, unlock=token, out_dir=out)
    cand = pipeline.run_paths(store, out)

    inc_oof = pl.read_parquet(inc_oof_path).select(*KEYS, "pred")
    cand_oof = pl.read_parquet(cand.oof / "forecast.parquet").select(*KEYS, "pred")
    common = inc_oof.select("date").unique().join(cand_oof.select("date").unique(), on="date")["date"].to_list()
    labels = store.scan("labels").filter(pl.col("date").is_in(common)).select(*KEYS, "target").collect()
    inc_rep = json.loads(inc_report_path.read_text())
    cand_rep = json.loads((cand.reports / "train_report.json").read_text())
    decision = promotion_decision(inc_oof, cand_oof, labels, incumbent_passed=criteria_passed(inc_rep),
                                  candidate_passed=criteria_passed(cand_rep),
                                  tolerance=mcfg.production.retrain_ic_tolerance, min_n=mcfg.ensemble.ic_min_n)
    echo(decision["reason"])

    archived, dep = None, None
    cand_meta = json.loads((cand.final / "metadata.json").read_text())
    if decision["promote"]:
        archived = promote_final(store, cand.final)
        current = read_deployment(store)
        dep = Deployment(
            active=current.active, decided_by="retrain", decided_at=now.date(), commit=git_state()[0],
            run_id=cand_meta.get("run_id"),
            reason=(f"retrain {run_id} promoted (trained through {cand_meta.get('trained_through')}); active model "
                    f"kept as {current.active!r}: {decision['reason']}"),
        )
        write_deployment(store, dep)
    row = {
        "run_id": run_id, "created_utc": now, "through": through, "promoted": decision["promote"],
        "candidate_dir": out.relative_to(store.root).as_posix(),
        "candidate_final_run_id": cand_meta.get("run_id"), "candidate_trained_through": cand_meta.get("trained_through"),
        "incumbent_oof": inc_oof_path.relative_to(store.root).as_posix() if inc_oof_path.is_relative_to(store.root)
        else str(inc_oof_path),
        "archive_dir": archived.relative_to(store.root).as_posix() if archived else None,
        "decision": decision, "commit": git_state()[0],
    }
    path = retrain_log_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(M.to_jsonable(row), sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return RetrainResult(run_id=run_id, candidate_dir=out, promoted=decision["promote"], decision=decision,
                         archive_dir=archived, deployment=dep, log_row=M.to_jsonable(row))

"""production.py (Phase 10): the immutable prediction log and the official / re-run / backfill rules,
the monthly job's check modes (with the data steps, scoring and monitoring stubbed), the latest
complete month-end, and the retrain lock, promotion rule and promotion swap."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest
from test_monitor import FakeCatalog, month_ends, pred_frame

from ltforecast import monitor, production
from ltforecast.dataset import HoldoutLockedError
from ltforecast.ingest import synthetic
from ltforecast.modelconfig import DEFAULT_MODEL_CONFIG, load_model_config
from ltforecast.models.deploy import Deployment, read_deployment, read_history, write_deployment
from ltforecast.quality import CheckResult
from ltforecast.store import Store

N = 15
NOW = dt.datetime(2026, 11, 4, 9, 30, tzinfo=dt.UTC)
TRAINED = dt.date(2021, 10, 29)
INFO = {"final_run_id": "final1", "trained_through": TRAINED, "k_tp": 1.0, "k_sl": 0.75, "tp_bounds": [0.1, 1.0],
        "sl_bounds": [0.08, 0.4], "verdict": "risk_reference", "active_model": "ensemble"}


def _official(**kw):
    return {"official": True, "rerun": False, "backfill": False, "reason": "test"} | kw


# the immutable log -----------------------------------------------------------------------------------------


def test_prediction_log_second_write_of_the_same_file_raises(tmp_path):
    store = Store(tmp_path / "data")
    d = dt.date(2026, 10, 30)
    frame = pred_frame(d, np.arange(1, N + 1) / (N + 1))
    row = production.archive_predictions(store, frame, date=d, stamp="20261104T093000Z", info=INFO,
                                         status=_official(), checks_mode="enforce", checks_failed=[],
                                         synthetic=True, commit="abc")
    path = store.root / row["path"]
    assert row["path"] == "predictions/date=2026-10-30/run=20261104T093000Z.parquet"
    assert pl.read_parquet(path).equals(frame) and row["sha256"] == monitor.sha256_file(path)
    assert not path.stat().st_mode & 0o222                       # read-only on disk
    with pytest.raises(FileExistsError):
        production.archive_predictions(store, frame.head(1), date=d, stamp="20261104T093000Z", info=INFO,
                                       status=_official(), checks_mode="enforce", checks_failed=[],
                                       synthetic=True, commit="abc")
    (logged,) = monitor.read_log(store)
    assert logged == row and pl.read_parquet(path).height == N    # the first file and row are untouched
    assert {"date", "run", "commit", "final_run_id", "trained_through", "active_model", "n_rows", "sha256",
            "checks_mode", "official", "backfill", "rerun", "k_tp", "k_sl"} <= set(logged)
    with pytest.raises(FileExistsError):
        production.write_exclusive(path, b"overwrite")


def test_official_status_rules():
    latest = dt.date(2026, 10, 30)
    first = production.official_status([], latest, latest, TRAINED)
    assert first["official"] is True and not first["rerun"] and not first["backfill"]
    logged = [{"date": latest.isoformat()}]
    rerun = production.official_status(logged, latest, latest, TRAINED)
    assert (rerun["official"], rerun["rerun"], rerun["backfill"]) == (False, True, False)
    back = production.official_status([], dt.date(2026, 9, 30), latest, TRAINED)
    assert (back["official"], back["rerun"], back["backfill"]) == (False, False, True)
    ins = production.official_status([], latest, latest, latest)       # trained_through must be < date
    assert ins["official"] is False and "in-sample" in ins["reason"]
    why = "models/final is not the deployed run: final model f2 is not the deployed run f1 (holdout)"
    nd = production.official_status([], latest, latest, TRAINED, deployment_mismatch=why)
    assert nd["official"] is False and not nd["rerun"] and not nd["backfill"]
    assert nd["reason"] == f"not deployed: {why}"


def test_official_status_failed_checks_on_real_data_are_never_official():
    latest = dt.date(2026, 10, 30)
    # warn + FAIL on real (or unknown-provenance) data: not official, with the failed names in the reason
    for synth in (False, None):
        bad = production.official_status([], latest, latest, TRAINED, checks_failed=["price_jumps"], synthetic=synth)
        assert (bad["official"], bad["rerun"], bad["backfill"]) == (False, False, False)
        assert bad["reason"] == "checks failed under --checks warn on real data: price_jumps"
    # on synthetic data (the tiny-universe path warn exists for) the other rules decide
    ok = production.official_status([], latest, latest, TRAINED, checks_failed=["price_jumps"], synthetic=True)
    assert ok["official"] is True
    # a logged real-data row that failed checks does not take the date: the clean run after it is official
    tainted = [{"date": latest.isoformat(), "official": False, "checks_failed": ["price_jumps"], "synthetic": False}]
    clean = production.official_status(tainted, latest, latest, TRAINED, synthetic=False)
    assert (clean["official"], clean["rerun"]) == (True, False)
    # rows unofficial for any other reason (or clean, or synthetic warn rows) still make a later run a re-run
    for row in ({"official": False, "checks_failed": [], "synthetic": False},
                {"official": False, "checks_failed": ["price_jumps"], "synthetic": True},
                {"official": True, "checks_failed": []}):
        again = production.official_status([{"date": latest.isoformat(), **row}], latest, latest, TRAINED)
        assert (again["official"], again["rerun"]) == (False, True)


def test_latest_complete_month_end():
    def cal(start, end):
        days = pl.date_range(start, end, "1d", eager=True)
        return days.filter(days.dt.weekday() <= 5)

    # the job runs on the 2nd trading day of November: October is the latest complete month
    assert production.latest_month_end(cal(dt.date(2026, 9, 1), dt.date(2026, 11, 3))) == dt.date(2026, 10, 30)
    # prices end on October's last weekday: October is complete
    assert production.latest_month_end(cal(dt.date(2026, 9, 1), dt.date(2026, 10, 30))) == dt.date(2026, 10, 30)
    # mid-October: September
    assert production.latest_month_end(cal(dt.date(2026, 9, 1), dt.date(2026, 10, 15))) == dt.date(2026, 9, 30)


# monthly with stubbed steps -----------------------------------------------------------------------------------


@pytest.fixture
def job(cfg, monkeypatch):
    """A store with a price calendar (through 2026-11-03) and features for month-ends Jul-Oct 2026; the data
    steps, scoring and monitor are stubbed and record their calls."""
    store = Store(cfg.data_dir)
    days = pl.date_range(dt.date(2026, 6, 1), dt.date(2026, 11, 3), "1d", eager=True)
    days = days.filter(days.dt.weekday() <= 5)
    store.write("prices_daily", pl.DataFrame({"security_id": [1] * days.len(), "date": days,
                                              "adj_close": [1.0] * days.len()}))
    ends = month_ends(dt.date(2026, 7, 1), 4)
    store.write("features", pl.DataFrame({"date": [d for d in ends for _ in range(N)],
                                          "security_id": list(range(1, N + 1)) * len(ends)}))
    calls: list[str] = []
    check_status = {"value": "pass"}

    def step(name):
        def run(cfg, *, echo=None, **kw):
            calls.append(name)
            if kw:
                check_status[f"{name}_kw"] = kw
            if name == "check":
                return [CheckResult("universe_size", "warn", "small"), CheckResult("price_jumps", check_status["value"], "x")]
            return {}
        return run

    for name in production.DATA_STEPS:
        monkeypatch.setitem(production.DATA_STEPS, name, step(name))

    def fake_score(store, cfg, date):
        calls.append(f"score {date}")
        return pred_frame(date, np.arange(1, N + 1) / (N + 1)), dict(INFO)

    def fake_monitor(store, cfg, mcfg, catalog, *, as_of):
        calls.append(f"monitor {as_of}")
        return None

    def no_refresh(*a, **k):
        raise AssertionError("refresh must not run")

    monkeypatch.setattr(production, "score_date", fake_score)
    monkeypatch.setattr(monitor, "run", fake_monitor)
    monkeypatch.setattr(production, "refresh_data", no_refresh)
    return store, calls, check_status


def test_monthly_official_then_rerun_then_backfill(cfg, job):
    store, calls, seen = job
    mcfg = load_model_config(DEFAULT_MODEL_CONFIG)
    r1 = production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW)
    assert r1.date == dt.date(2026, 10, 30)                     # latest complete month-end with features
    assert (r1.official, r1.rerun, r1.backfill) == (True, False, False)
    assert calls == ["build", "check", "labels", "features", "score 2026-10-30", "monitor 2026-10-30"]
    assert r1.prediction_path.name == "run=20261104T093000Z.parquet" and r1.report_path.exists()
    assert r1.report_path == store.root / "reports" / "monthly_2026-10-30.md"
    # the check step gets the run's clock (`quality`'s "filed after today" bound), not the machine's
    assert seen["check_kw"] == {"today": dt.date(2026, 11, 4)}
    assert "OFFICIAL" in r1.report_path.read_text() and "Treat as one input" in r1.report_path.read_text()

    official_report = r1.report_path.read_text()
    r2 = production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW + dt.timedelta(hours=1))
    assert (r2.official, r2.rerun, r2.backfill) == (False, True, False)
    # the re-run gets its own report: the official month's report is not overwritten
    assert r2.report_path == store.root / "reports" / "runs" / "monthly_2026-10-30_run=20261104T103000Z.md"
    assert r2.report_path.exists() and "not official" in r2.report_path.read_text()
    assert r1.report_path.read_text() == official_report and "run 20261104T093000Z (OFFICIAL)" in official_report
    r3 = production.monthly(store, cfg, mcfg, FakeCatalog(), date=dt.date(2026, 8, 31), refresh=False,
                            now=NOW + dt.timedelta(hours=2))
    assert (r3.official, r3.rerun, r3.backfill) == (False, False, True)
    # a backfilled date has no official run: its report keeps the date's own name
    assert r3.report_path == store.root / "reports" / "monthly_2026-08-31.md"
    log = monitor.read_log(store)
    assert [r["official"] for r in log] == [True, False, False] and len({r["path"] for r in log}) == 3
    # only the official file reaches monitoring
    assert monitor.official_predictions(store, dt.date(2026, 12, 31))["date"].unique().to_list() == [r1.date]
    # the same clock second twice: the archive refuses to overwrite
    with pytest.raises(FileExistsError):
        production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW)
    assert len(monitor.read_log(store)) == 3


def test_monthly_checks_enforce_aborts_and_warn_continues(cfg, job):
    store, calls, check_status = job
    check_status["value"] = "fail"
    mcfg = load_model_config(DEFAULT_MODEL_CONFIG)
    with pytest.raises(production.ChecksFailed, match="price_jumps") as err:
        production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW)
    assert calls == ["build", "check"]                         # nothing rebuilt, scored or archived
    assert not monitor.predictions_dir(store).exists() and monitor.read_log(store) == []
    rep = json.loads(err.value.report.read_text())
    assert rep["aborted"] is True and rep["mode"] == "enforce"
    assert [r["status"] for r in rep["results"]] == ["warn", "fail"]

    calls.clear()
    _mark_synthetic(store)                                     # warn is for tiny synthetic test universes
    r = production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW, checks="warn")
    assert calls[:4] == ["build", "check", "labels", "features"] and r.official is True
    assert r.log_row["checks_mode"] == "warn" and r.log_row["checks_failed"] == ["price_jumps"]
    assert "FAILED price_jumps" in r.report_path.read_text()
    assert json.loads(r.checks_report.read_text())["aborted"] is False
    with pytest.raises(ValueError, match="checks"):
        production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW, checks="ignore")


def _mark_synthetic(store, synthetic=True):
    path = store.root / "core" / "PROVENANCE.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"synthetic": synthetic}))


@pytest.mark.parametrize("synthetic", [False, None])
def test_monthly_warn_with_failed_checks_on_real_data_is_not_official(cfg, job, synthetic):
    store, calls, check_status = job
    if synthetic is not None:
        _mark_synthetic(store, synthetic)
    mcfg = load_model_config(DEFAULT_MODEL_CONFIG)
    check_status["value"] = "fail"
    bad = production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW, checks="warn")
    assert (bad.official, bad.rerun, bad.backfill) == (False, False, False)
    assert bad.log_row["official"] is False and bad.log_row["checks_failed"] == ["price_jumps"]
    assert "checks failed under --checks warn on real data: price_jumps" in bad.log_row["reason"]
    # archived, but it never reaches monitoring (live IC, calibration, TP/SL, kill switch)
    assert (store.root / bad.log_row["path"]).exists()
    assert monitor.official_predictions(store, dt.date(2026, 12, 31)).is_empty()
    assert monitor.latest_official_date(store) is None

    # the data is fixed: the clean run on the same date is the official one, not a re-run
    check_status["value"] = "pass"
    clean = production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW + dt.timedelta(hours=1))
    assert (clean.official, clean.rerun, clean.backfill) == (True, False, False)
    assert clean.report_path == store.root / "reports" / "monthly_2026-10-30.md"
    assert "(OFFICIAL)" in clean.report_path.read_text()
    preds = monitor.official_predictions(store, dt.date(2026, 12, 31))
    assert preds["date"].unique().to_list() == [clean.date] and preds.height == N
    assert monitor.latest_official_date(store) == clean.date
    # and a third run is a re-run
    third = production.monthly(store, cfg, mcfg, FakeCatalog(), refresh=False, now=NOW + dt.timedelta(hours=2))
    assert (third.official, third.rerun) == (False, True)
    assert [r["official"] for r in monitor.read_log(store)] == [False, True, False]


# the monthly gate judges the history-wide universe-count check on the latest month only ------------------


def _universe_store(cfg, counts: dict) -> Store:
    """prices through 2026-11-03 (October complete, November running); universe counts per date."""
    store = Store(cfg.data_dir)
    days = pl.date_range(dt.date(2026, 1, 1), dt.date(2026, 11, 3), "1d", eager=True)
    days = days.filter(days.dt.weekday() <= 5)
    store.write("prices_daily", pl.DataFrame({"security_id": [1] * days.len(), "date": days,
                                              "adj_close": [1.0] * days.len()}))
    store.write("universe", pl.DataFrame([{"date": d, "security_id": s, "in_universe": True}
                                          for d, n in counts.items() for s in range(n)]))
    return store


def _real_universe_check(monkeypatch):
    from ltforecast import quality

    calls = []

    def check(cfg, *, echo=None, **kw):
        uni = Store(cfg.data_dir).scan("universe").collect()
        return [CheckResult("price_jumps", "pass", "ok"),
                quality.check_universe_counts(uni, cfg.quality.max_monthly_count_change)]

    def step(name):
        return lambda cfg, *, echo=None, **kw: calls.append(name)

    for name in ("build", "labels", "features"):
        monkeypatch.setitem(production.DATA_STEPS, name, step(name))
    monkeypatch.setitem(production.DATA_STEPS, "check", check)
    return calls


def test_monthly_gate_ignores_an_old_universe_jump_but_aborts_on_a_new_one(cfg, monkeypatch):
    calls = _real_universe_check(monkeypatch)
    ends = month_ends(dt.date(2026, 1, 1), 10)                 # Jan .. Oct 2026
    running = dt.date(2026, 11, 3)                             # the running month's last trading day so far
    counts = {d: 100 for d in ends} | {running: 100}
    counts[dt.date(2026, 4, 30)] = 80                          # April: -20% then May +25%: history only
    store = _universe_store(cfg, counts)
    assert cfg.quality.max_monthly_count_change == pytest.approx(0.10)
    results, path = production.run_data_steps(store, cfg, checks="enforce", stamp="s1", echo=lambda _: None)
    assert calls == ["build", "labels", "features"]          # not aborted: labels and features rebuilt
    (u,) = [r for r in results if r.name == "universe_count_stability"]
    assert u.status == "warn" and u.detail.startswith("history only") and "2026, 4, 30" in u.detail
    rep = json.loads(path.read_text())
    assert rep["aborted"] is False and [r["status"] for r in rep["results"]] == ["pass", "warn"]

    # a jump INTO the latest complete month-end (October 100 -> 85: -15%) still aborts
    store = _universe_store(cfg, counts | {ends[-1]: 85, running: 85})
    calls.clear()
    with pytest.raises(production.ChecksFailed, match="universe_count_stability") as err:
        production.run_data_steps(store, cfg, checks="enforce", stamp="s2", echo=lambda _: None)
    assert calls == ["build"]
    (u,) = [r for r in err.value.failed]
    assert u.status == "fail" and "latest month-end(s) from 2026-10-30: 1 with" in u.detail

    # so does a drop in the running month's universe (November 100 -> 70)
    store = _universe_store(cfg, counts | {running: 70})
    with pytest.raises(production.ChecksFailed, match="universe_count_stability"):
        production.run_data_steps(store, cfg, checks="enforce", stamp="s3", echo=lambda _: None)

    # exactly at the limit (October -10%) is not beyond it: history only
    store = _universe_store(cfg, counts | {ends[-1]: 90, running: 90})
    results, _ = production.run_data_steps(store, cfg, checks="enforce", stamp="s4", echo=lambda _: None)
    assert [r.status for r in results] == ["pass", "warn"]


def test_scope_universe_check_leaves_other_results_and_missing_tables_alone(cfg):
    store = Store(cfg.data_dir)
    res = [CheckResult("universe_count_stability", "fail", "x"), CheckResult("price_jumps", "fail", "y")]
    assert production.scope_universe_check(store, cfg, res) == res          # no universe table yet
    other = [CheckResult("universe_count_stability", "pass", "x")]
    assert production.scope_universe_check(store, cfg, other) == other


def test_monthly_skips_refresh_on_synthetic_raw_data(cfg, job):
    store, calls, _ = job
    synthetic.marker_path(store).parent.mkdir(parents=True)
    synthetic.marker_path(store).write_text("{}")
    lines: list[str] = []
    production.monthly(store, cfg, load_model_config(DEFAULT_MODEL_CONFIG), FakeCatalog(), refresh=True, now=NOW,
                       echo=lines.append)
    assert "refresh: skipped: synthetic raw data (no vendor download)" in lines


# retrain ------------------------------------------------------------------------------------------------------


def _oof(dates, pred_sign: dict) -> pl.DataFrame:
    rows = []
    for d in dates:
        for s in range(1, N + 1):
            rows.append({"date": d, "security_id": s, "pred": float(s) * pred_sign.get(d, 1.0)})
    return pl.DataFrame(rows)


def _labels(dates) -> pl.DataFrame:
    return pl.DataFrame([{"date": d, "security_id": s, "target": s / (N + 1)} for d in dates for s in range(1, N + 1)])


def test_promotion_rule_on_hand_built_oof():
    dates = month_ends(dt.date(2015, 1, 1), 6)
    extra = month_ends(dt.date(2023, 1, 1), 2)              # candidate-only dates: not compared
    labels = _labels(dates + extra)
    inc = _oof(dates, {dates[0]: -1.0})                      # IC: -1, then +1 x5 -> mean 4/6
    good = _oof(dates + extra, {d: -1.0 for d in extra})     # +1 on every common date
    d = production.promotion_decision(inc, good, labels, incumbent_passed=4, candidate_passed=4, tolerance=0.005)
    assert d["n_common_dates"] == 6 and d["incumbent_mean_ic"] == pytest.approx(4 / 6)
    assert d["candidate_mean_ic"] == pytest.approx(1.0) and d["promote"] is True

    # better IC but fewer criteria: keep
    d = production.promotion_decision(inc, good, labels, incumbent_passed=5, candidate_passed=4, tolerance=0.005)
    assert d["promote"] is False and d["criteria_ok"] is False and d["reason"].startswith("keep")

    # IC within the tolerance below the incumbent: promote; beyond it: keep
    worse = _oof(dates, {dates[0]: -1.0, dates[1]: -1.0})    # mean 2/6
    d = production.promotion_decision(inc, worse, labels, incumbent_passed=3, candidate_passed=3, tolerance=0.005)
    assert d["candidate_mean_ic"] == pytest.approx(2 / 6) and d["promote"] is False and d["ic_ok"] is False
    d = production.promotion_decision(inc, worse, labels, incumbent_passed=3, candidate_passed=3, tolerance=0.34)
    assert d["promote"] is True
    # no common date: keep
    d = production.promotion_decision(inc, _oof(extra, {}), labels, incumbent_passed=0, candidate_passed=6,
                                      tolerance=0.005)
    assert d["promote"] is False and d["n_common_dates"] == 0


def test_retrain_refuses_before_the_holdout_result_exists(cfg, monkeypatch):
    store = Store(cfg.data_dir)
    mcfg = load_model_config(DEFAULT_MODEL_CONFIG)

    def boom(*a, **k):
        raise AssertionError("nothing may run before the holdout was evaluated")

    monkeypatch.setattr(production, "_post_holdout_token", boom)
    from ltforecast import pipeline
    monkeypatch.setattr(pipeline, "train", boom)
    with pytest.raises(HoldoutLockedError, match="RESULT.json"):
        production.retrain(store, cfg, mcfg, FakeCatalog(), through=dt.date(2026, 6, 30), now=NOW)
    assert not production.candidates_dir(store).exists()


def _final(path, run_id, through):
    path.mkdir(parents=True)
    (path / "metadata.json").write_text(json.dumps({"run_id": run_id, "trained_through": through}))
    (path / "ensemble.pkl").write_bytes(run_id.encode())


@pytest.mark.parametrize("candidate_sign", [1.0, -1.0])
def test_retrain_promotes_or_keeps_and_logs_both(cfg, monkeypatch, candidate_sign):
    from ltforecast import pipeline
    from ltforecast.dataset import PERIODS

    store = Store(cfg.data_dir)
    mcfg = load_model_config(DEFAULT_MODEL_CONFIG)
    dates = month_ends(dt.date(2015, 1, 1), 6)
    store.write("labels", _labels(dates).with_columns(pl.lit("dev").alias("period")))
    rp = pipeline.run_paths(store)
    rp.oof.mkdir(parents=True)
    _oof(dates, {dates[0]: -1.0}).write_parquet(rp.oof / "forecast.parquet")
    rp.reports.mkdir(parents=True)
    crit = lambda k: {"criteria": [{"status": "pass"}] * k + [{"status": "fail"}] * (6 - k)}  # noqa: E731
    (rp.reports / "train_report.json").write_text(json.dumps(crit(3)))
    _final(rp.final, "old", "2021-10-29")
    write_deployment(store, Deployment("b2", "kill_switch", "test", dt.date(2026, 3, 31)))
    monitor.holdout_result_path(store).parent.mkdir(parents=True)
    monitor.holdout_result_path(store).write_text("{}")
    token = object()
    token_args = []
    monkeypatch.setattr(production, "_post_holdout_token", lambda s, *a: token_args.append(a) or token)
    seen = []

    def fake_train(store_, cfg_, mcfg_, cat, *, through, periods, unlock, out_dir):
        assert unlock is token and periods == tuple(PERIODS)
        seen.append(("train", through, out_dir))
        p = pipeline.run_paths(store_, out_dir)
        p.oof.mkdir(parents=True)
        _oof(dates, {d: candidate_sign for d in dates}).write_parquet(p.oof / "forecast.parquet")
        p.reports.mkdir(parents=True)
        (p.reports / "train_report.json").write_text(json.dumps(crit(3)))

    def fake_fit_final(store_, cfg_, mcfg_, cat, *, through, periods, unlock, out_dir):
        assert unlock is token
        seen.append(("fit_final", through, out_dir))
        _final(pipeline.run_paths(store_, out_dir).final, "new", "2025-06-30")

    monkeypatch.setattr(pipeline, "train", fake_train)
    monkeypatch.setattr(pipeline, "fit_final", fake_fit_final)
    res = production.retrain(store, cfg, mcfg, FakeCatalog(), through=dt.date(2026, 6, 30), now=NOW)

    assert [s[0] for s in seen] == ["train", "fit_final"] and seen[0][2] == res.candidate_dir
    assert token_args == [(mcfg.experiments_dir,)]   # a rebuilt data dir gets the "restore, do not re-run" text
    assert res.candidate_dir.parent == production.candidates_dir(store)
    assert (res.candidate_dir / "final" / "metadata.json").exists()      # candidate kept as written
    (logged,) = [json.loads(s) for s in production.retrain_log_path(store).read_text().splitlines()]
    assert logged["decision"]["incumbent_mean_ic"] == pytest.approx(4 / 6)
    assert logged["promoted"] is res.promoted
    live_id = json.loads((rp.final / "metadata.json").read_text())["run_id"]
    if candidate_sign > 0:
        assert res.promoted is True and live_id == "new"
        assert res.archive_dir == production.archive_dir(store) / "old"
        assert json.loads((res.archive_dir / "metadata.json").read_text())["run_id"] == "old"
        dep = read_deployment(store)
        assert (dep.active, dep.decided_by, dep.run_id) == ("b2", "retrain", "new")   # b2 stays b2
        assert len(read_history(store)) == 2
        # the next retrain compares against the promoted candidate's OOF
        assert production.incumbent_sources(store)[0] == res.candidate_dir / "oof" / "forecast.parquet"
    else:
        assert res.promoted is False and live_id == "old" and res.archive_dir is None
        assert read_deployment(store).decided_by == "kill_switch" and len(read_history(store)) == 1
        assert production.incumbent_sources(store)[0] == rp.oof / "forecast.parquet"


def test_promote_final_without_a_live_final(tmp_path):
    store = Store(tmp_path / "data")
    cand = tmp_path / "cand" / "final"
    _final(cand, "c1", "2025-01-31")
    assert production.promote_final(store, cand) is None
    from ltforecast.pipeline import final_dir
    assert json.loads((final_dir(store) / "metadata.json").read_text())["run_id"] == "c1"
    with pytest.raises(FileNotFoundError):
        production.promote_final(store, tmp_path / "nothing")


def test_no_holdout_token_is_issued_outside_holdout():
    from pathlib import Path

    src = Path(production.__file__).read_text() + Path(monitor.__file__).read_text()
    assert "_issue" not in src


def test_run_stamp_is_utc_and_colon_free():
    assert production.run_stamp(dt.datetime(2026, 11, 4, 4, 30, tzinfo=dt.timezone(dt.timedelta(hours=-5)))) \
        == "20261104T093000Z"
    assert production.run_stamp(dt.datetime(2026, 11, 4, 9, 30)) == "20261104T093000Z"
    assert dataclasses.is_dataclass(production.MonthlyResult)


# the monthly report -------------------------------------------------------------------------------------------


def test_monthly_report_prints_the_range_as_simple_returns_like_the_ticker_report():
    import math

    from ltforecast import report

    d = dt.date(2026, 10, 30)
    frame = pred_frame(d, np.arange(1, N + 1) / (N + 1)).with_columns(
        pl.when(pl.col("security_id") == N).then(pl.lit(v)).otherwise(pl.col(c)).alias(c)
        for c, v in (("q10", -0.47), ("q50", 0.05), ("q90", 0.69)))
    frame = frame.with_columns(pl.when(pl.col("security_id") == 1).then(None).otherwise(pl.col("q50")).alias("q50"))
    row = {"date": d.isoformat(), "synthetic": True, "run": "20261104T093000Z", "official": True, "reason": "x",
           "final_run_id": "f", "trained_through": TRAINED.isoformat(), "commit": "c", "active_model": "ensemble",
           "n_rows": N, "path": "p", "sha256": "0" * 64, "checks_mode": "enforce", "checks_failed": []}
    text = production.monthly_markdown(frame, row, [], None, tickers=None, top_n=1, refreshed="skipped")
    top = next(s for s in text.splitlines() if s.startswith(f"| {N} |"))
    cells = [c.strip() for c in top.strip("|").split("|")]
    # log excess -0.47 / +0.05 / +0.69 are simple excess expm1(.) = -37.5% / +5.1% / +99.4%
    assert math.expm1(-0.47) == pytest.approx(-0.3750, abs=1e-4) and math.expm1(0.69) == pytest.approx(0.9937, abs=1e-4)
    assert cells[3:6] == ["−37%", "+5%", "+99%"]
    # exactly the strings the ticker report prints for the same values
    assert cells[3:6] == [report._pct(report._simple(q), True) for q in (-0.47, 0.05, 0.69)]
    assert "-47.0%" not in text and "+69.0%" not in text
    assert "simple" in text
    # a null quantile prints n/a instead of crashing
    bottom = next(s for s in text.splitlines() if s.startswith("| 1 |"))
    assert [c.strip() for c in bottom.strip("|").split("|")][4] == "n/a"

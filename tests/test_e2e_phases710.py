"""End to end through the CLI on simulated data, Phases 7-10 (DESIGN_710 F):
train --fast -> fit-final --fast -> robustness --fast -> forecast -> holdout (twice) -> monthly x2 -> monitor
-> retrain.

60 stocks, prices 2000-01-03 -> 2016-12-30, seed 1. A tmp universe.yaml shrinks the periods: development
through 2012 (folds 2010, 2011, 2012), gap 2013, holdout 2014 (12m labels matured by the end of 2015), live
2015-2016. The tmp root is its own git repository (config/, a stand-in src/ and pyproject.toml committed;
data/ and experiments/ ignored): the holdout freezes THAT tree (`cli._repo_dir` points at it) and
`pipeline.git_state` reports its commit, so the project repository is never frozen or tagged.

Every model fit from train to the holdout is spied on: none may see a prediction date after dev_end, and
the HoldoutToken is issued once, after the last fit. The retrain at the end runs after the spy (it is
allowed every period by design).

Monthly on one static data set: only the latest complete month-end (2016-12-30) can be OFFICIAL; the run
for the month-end before it is archived as a backfill (official=false).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import time

import polars as pl
import pytest
import yaml
from conftest import run_synthetic_pipeline
from test_holdout import git, make_repo, small_model_yaml, spy
from typer.testing import CliRunner

import ltforecast.cli as cli_mod
import ltforecast.pipeline as pipeline_mod
from ltforecast import holdout as H
from ltforecast import monitor as monitor_mod
from ltforecast import production, robustness
from ltforecast.config import REPO_ROOT
from ltforecast.models import deploy
from ltforecast.report import B2_NAME
from ltforecast.store import Store
from ltforecast.validation import experiments

START, END = dt.date(2000, 1, 3), dt.date(2016, 12, 30)
DEV_END, HOLDOUT_START, HOLDOUT_END = dt.date(2012, 12, 31), dt.date(2014, 1, 1), dt.date(2014, 12, 31)


def _stat(path):
    return (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    t0 = time.perf_counter()
    root = tmp_path_factory.mktemp("e2e710")
    real_runs = REPO_ROOT / "experiments" / "runs.csv"
    real_runs_before = _stat(real_runs)
    cfg, _ = run_synthetic_pipeline(
        root, n_stocks=60, start=START, end=END, seed=1, dev_end=DEV_END,
        holdout_start=HOLDOUT_START, holdout_end=HOLDOUT_END,
    )
    small_model_yaml(root / "config" / "model.yaml")
    # robustness on the shrunken OOF (test years 2010-2012, ~60 names): sub-periods inside it and a per-date
    # name floor a size tercile of the small universe can meet, so tests 1-3 reach a verdict (not not_run)
    raw = yaml.safe_load((root / "config" / "model.yaml").read_text())
    raw["robustness"].update(sub_periods=[[2010, 2011], [2012, 2012]], optional_sub_periods=[], min_ic_names=5)
    (root / "config" / "model.yaml").write_text(yaml.safe_dump(raw))
    commit = make_repo(root)
    store = Store(cfg.data_dir)
    args = ["--config", str(root / "config" / "universe.yaml")]
    runner = CliRunner()
    out: dict = {"root": root, "cfg": cfg, "store": store, "commit": commit, "real_runs_before": real_runs_before}

    def invoke(*cmd: str):
        return runner.invoke(cli_mod.app, [*cmd, *args])

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(pipeline_mod, "git_state", lambda *a, **kw: (commit, False))
        # train / fit-final stamp the hash of the code that ran; here that is the frozen tmp tree
        tree_hash = experiments.code_hash(root=root)
        mp.setattr(pipeline_mod, "code_hash", lambda *a, **kw: tree_hash)
        mp.setattr(cli_mod, "_repo_dir", lambda: root)
        assert cli_mod._repo_dir() == root != REPO_ROOT

        events: list = []
        with pytest.MonkeyPatch.context() as spied:
            spy(spied, events)
            for name, cmd in (("train", ("train", "--fast")), ("fit_final", ("fit-final", "--fast")),
                              ("robustness", ("robustness", "--fast"))):
                out[name] = invoke(*cmd)
                assert out[name].exit_code == 0, f"{name}:\n{out[name].output}\n{out[name].exception!r}"

            # the ticker report: a stock in the universe on the latest features date
            day = store.scan("features").select(pl.col("date").max()).collect().item()
            sid = (store.scan("universe").filter((pl.col("date") == day) & pl.col("in_universe"))
                   .select("security_id").collect()["security_id"].min())
            ticker = store.scan("securities").filter(pl.col("security_id") == sid).collect()["ticker"].item()
            out.update(day=day, ticker=ticker)
            out["forecast"] = invoke("forecast", ticker.lower())
            out["forecast_json"] = invoke("forecast", ticker, "--json", "--date", day.isoformat())
            out["forecast_unknown"] = invoke("forecast", "NO-SUCH-TICKER")

            # the holdout: refused without the flag; retrain refused before it; then the one evaluation
            out["holdout_plan"] = invoke("holdout")
            out["result_after_plan"] = H.result_path(store).exists()
            out["retrain_locked"] = invoke("retrain", "--through", "2015-12-31", "--fast")
            out["candidates_after_locked"] = production.candidates_dir(store).exists()
            out["holdout"] = invoke("holdout", "--i-understand-this-runs-once", "--fast")
            assert out["holdout"].exit_code == 0, f"holdout:\n{out['holdout'].output}\n{out['holdout'].exception!r}"

            out["result_bytes"] = H.result_path(store).read_bytes()
            out["holdout_again"] = invoke("holdout", "--i-understand-this-runs-once", "--fast")
            out["result_bytes_after"] = H.result_path(store).read_bytes()
            # after the holdout the live models are the evaluated run: train / fit-final refuse, nothing changes
            final_meta = pipeline_mod.final_dir(store) / "metadata.json"
            meta_before = final_meta.read_bytes()
            out["fit_final_locked"] = invoke("fit-final", "--fast")
            out["train_locked"] = invoke("train", "--fast")
            out["final_unchanged"] = final_meta.read_bytes() == meta_before

            # monthly for the two latest feature month-ends (the earlier one is a backfill), then monitor
            ends = store.scan("features").select(pl.col("date").unique()).collect()["date"].sort().to_list()
            out["months"] = ends[-2:]
            out["monthly_backfill"] = invoke("monthly", "--no-refresh", "--checks", "warn",
                                             "--date", ends[-2].isoformat())
            out["monthly"] = invoke("monthly", "--no-refresh", "--checks", "warn")
            for k in ("monthly_backfill", "monthly"):
                assert out[k].exit_code == 0, f"{k}:\n{out[k].output}\n{out[k].exception!r}"
            out["monitor"] = invoke("monitor")
            assert out["monitor"].exit_code == 0, f"monitor:\n{out['monitor'].output}\n{out['monitor'].exception!r}"
            # the ticker report now reads the holdout deployment and the monitor report
            out["forecast_live"] = invoke("forecast", ticker)
            out["forecast_live_json"] = invoke("forecast", ticker, "--json")
        out["events"] = events

        # the annual retrain, now allowed (every period, labels matured by the as-of date); not spied
        out["retrain"] = invoke("retrain", "--through", "2016-06-30", "--fast")
        assert out["retrain"].exit_code == 0, f"retrain:\n{out['retrain'].output}\n{out['retrain'].exception!r}"
        out["forecast_after_retrain"] = invoke("forecast", ticker, "--json")
        out["seconds"] = time.perf_counter() - t0
        yield out
    finally:
        mp.undo()


# Phase 7 ----------------------------------------------------------------------------------------------------


def test_robustness_writes_twelve_results_and_logs_trials_in_tmp(world):
    js = json.loads((world["store"].root / "reports" / "robustness.json").read_text())
    assert [t["name"] for t in js["tests"]] == list(robustness.TEST_NAMES)
    assert all(t["status"] in robustness.STATUSES for t in js["tests"])
    assert not [t for t in js["tests"] if t["detail"].startswith("error:")], js["tests"]
    status = {t["name"]: t["status"] for t in js["tests"]}
    for name in ("sub_periods", "size_terciles", "sectors"):   # configured to be testable on this OOF
        assert status[name] in {"pass", "fail"}, next(t for t in js["tests"] if t["name"] == name)
    assert js["synthetic"] is True
    assert next(t for t in js["tests"] if t["name"] == "vendor_swap")["status"] == "not_run"
    md = (world["store"].root / "reports" / "robustness.md").read_text()
    assert "SYNTHETIC" in md and "What failed" in md
    assert "SYNTHETIC DATA" in world["robustness"].output
    runs = pl.read_csv(world["root"] / "experiments" / "runs.csv")
    assert runs["name"].str.starts_with("robustness/").any()
    assert _stat(REPO_ROOT / "experiments" / "runs.csv") == world["real_runs_before"]  # nothing logged in the repo


# Phase 8 ----------------------------------------------------------------------------------------------------


def test_forecast_text_json_and_unknown_ticker(world):
    text = world["forecast"]
    assert text.exit_code == 0, text.output
    assert text.output.count("SYNTHETIC DATA") == 1  # the CLI does not repeat render_text's banner
    assert world["ticker"] in text.output
    assert text.output.rstrip().endswith("Treat as one input, not a decision.")
    js = world["forecast_json"]
    assert js.exit_code == 0, js.output
    f = json.loads(js.output)
    assert f["ticker"] == world["ticker"] and f["date"] == world["day"].isoformat()
    assert f["synthetic"] is True and f["n_universe"] > 0
    assert world["forecast_unknown"].exit_code == 1
    assert "NO-SUCH-TICKER" in world["forecast_unknown"].output
    assert "no monitor report yet" in text.output


def test_forecast_follows_the_holdout_deployment_monitor_and_retrain(world):
    decided = H.DECISION_TO_ACTIVE[json.loads(world["result_bytes"])["decision"]]
    last = world["months"][-1].isoformat()
    live = world["forecast_live"]
    assert live.exit_code == 0, live.output
    assert "no monitor report yet" not in live.output and "not yet measurable" in live.output
    f = json.loads(world["forecast_live_json"].output)
    assert f["active_model"] == decided and f["monitor_as_of"] == last
    assert f["live_ic_status"] == "not_measurable"
    after = world["forecast_after_retrain"]
    assert after.exit_code == 0, after.output
    g = json.loads(after.output)
    assert g["active_model"] == decided and g["monitor_as_of"] == last
    log = [json.loads(x) for x in production.retrain_log_path(world["store"]).read_text().splitlines() if x.strip()]
    rep_path = production.incumbent_sources(world["store"])[1]
    assert ("candidates" in rep_path.as_posix()) == bool(log[0]["promoted"])
    rep = json.loads(rep_path.read_text())  # the report of the model now in models/final
    if decided == "b2":
        expected = next(r["mean_ic"] for r in rep["baselines"] if r["model"] == B2_NAME)
    else:
        expected = rep["evaluation"]["ic"]["mean_ic"]
    assert g["historical_ic"] == pytest.approx(expected)


# Phase 9 ----------------------------------------------------------------------------------------------------


def test_holdout_needs_the_flag_and_retrain_waits_for_it(world):
    assert world["holdout_plan"].exit_code == 2
    assert "--i-understand-this-runs-once" in world["holdout_plan"].output
    assert not world["result_after_plan"]
    assert world["retrain_locked"].exit_code == 1
    assert "RESULT.json" in world["retrain_locked"].output
    assert not world["candidates_after_locked"]


def test_holdout_decides_once_and_records_the_deployment(world):
    store = world["store"]
    res = json.loads(world["result_bytes"])
    assert res["decision"] in H.DECISIONS
    assert f"decision: {res['decision']}" in world["holdout"].output
    assert res["freeze"]["commit"] == world["commit"] and res["freeze"]["tag"] is None
    assert res["final_models"]["reused"] is True  # fit-final ran on the same commit, config and data
    assert (H.holdout_dir(store) / "forecast.parquet").exists()
    assert (store.root / "reports" / "holdout_report.md").exists()
    assert "holdout-" not in git(world["root"], "tag", "--list")  # synthetic: no tag, even in the tmp repo
    history = deploy.read_history(store)
    assert any(d.decided_by == "holdout" and d.active == H.DECISION_TO_ACTIVE[res["decision"]] for d in history)
    # the second call refuses, prints the stored result and changes nothing
    again = world["holdout_again"]
    assert again.exit_code == 1
    assert json.loads(again.output[again.output.index("{"):])["decision"] == res["decision"]
    assert world["result_bytes_after"] == world["result_bytes"]
    for k in ("fit_final_locked", "train_locked"):
        assert world[k].exit_code == 1 and "ltforecast retrain" in world[k].output, world[k].output
    assert world["final_unchanged"]


def test_no_fit_sees_a_row_after_dev_end_and_the_token_comes_last(world):
    events = world["events"]
    fits = [e for e in events if e[0] == "fit"]
    assert any(name == "walk_forward" for _, name, _ in fits)   # train and the robustness ablations
    assert any(name == "fit_on_all" for _, name, _ in fits)     # fit-final
    late = [(name, d) for _, name, d in fits if d is not None and d > DEV_END]
    assert not late, late
    tokens = [i for i, e in enumerate(events) if e[0] == "token"]
    assert len(tokens) == 1
    assert all(i < tokens[0] for i, e in enumerate(events) if e[0] == "fit")


# Phase 10 ---------------------------------------------------------------------------------------------------


def test_monthly_archives_immutably_and_only_the_latest_month_is_official(world):
    store = world["store"]
    rows = monitor_mod.read_log(store)
    assert [r["date"] for r in rows] == [d.isoformat() for d in world["months"]]
    backfill, official = rows
    assert backfill["backfill"] is True and backfill["official"] is False
    assert official["official"] is True and official["backfill"] is False and official["rerun"] is False
    assert official["checks_mode"] == "warn" and official["synthetic"] is True
    for r in rows:
        path = store.root / r["path"]
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["sha256"]
        assert not path.stat().st_mode & 0o222  # read-only
        with pytest.raises(FileExistsError):
            production.write_exclusive(path, b"overwrite")
        assert path.read_bytes() == data
        frame = pl.read_parquet(path)
        assert frame.height == r["n_rows"] and {"active_model", "active_rank_pct", "active_prob"} <= set(frame.columns)
        # the holdout decision is the deployment (one official month: the kill switch cannot fire)
        assert r["active_model"] == H.DECISION_TO_ACTIVE[json.loads(world["result_bytes"])["decision"]]
    for d in world["months"]:
        assert (store.root / "reports" / f"monthly_{d.isoformat()}.md").exists()


def test_monitor_reports_with_the_fixed_schema(world):
    store, last = world["store"], world["months"][-1]
    js = json.loads((store.root / "reports" / f"monitor_{last.isoformat()}.json").read_text())
    assert set(js) == {"as_of", "synthetic", "active_model", "live_ic", "psi", "coverage", "calibration", "tpsl",
                       "kill_switch", "alerts"}
    assert js["as_of"] == last.isoformat() and js["synthetic"] is True
    assert js["live_ic"]["3m"]["status"] == "not_measurable"  # one official month, no matured live label
    assert js["kill_switch"]["triggered"] is False
    assert "live 3m IC [not_measurable]" in world["monitor"].output


def test_retrain_writes_a_candidate_and_logs_the_decision(world):
    store = world["store"]
    log = [json.loads(x) for x in production.retrain_log_path(store).read_text().splitlines() if x.strip()]
    assert len(log) == 1
    row = log[0]
    cand = store.root / row["candidate_dir"]
    assert (cand / "final" / "metadata.json").exists() and (cand / "oof" / "forecast.parquet").exists()
    assert ("PROMOTED" if row["promoted"] else "kept the incumbent") in world["retrain"].output
    assert (store.root / "models" / "final" / "metadata.json").exists()
    if row["promoted"]:
        assert deploy.read_deployment(store).decided_by == "retrain"


def test_the_project_repository_is_untouched_and_the_run_is_quick(world):
    tags = subprocess.run(["git", "--no-optional-locks", "tag", "--list", "holdout-*"],
                                        cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    assert tags.strip() == ""
    assert world["seconds"] < 120, world["seconds"]

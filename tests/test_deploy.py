"""models/deploy.py: the deployment decision file, its append-only history and the active-model columns."""

from __future__ import annotations

import datetime as dt
import json

import polars as pl
import pytest

from ltforecast.models.deploy import (
    ACTIVE_COLS,
    Deployment,
    active_columns,
    deployment_mismatch,
    deployment_path,
    effective_deployment,
    history_path,
    read_deployment,
    read_history,
    with_active_columns,
    write_deployment,
)
from ltforecast.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


def _train_report(store, rec, created="2024-03-05T10:00:00+00:00"):
    path = store.root / "reports" / "train_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"recommendation": rec, "created_utc": created, "git_commit": "abc123"}))


def test_without_any_file_nothing_is_deployed(store):
    d = read_deployment(store)
    assert d.active == "none" and d.decided_by == "train" and "nothing trained" in d.reason
    assert not deployment_path(store).exists()  # reading never writes


@pytest.mark.parametrize("rec,active", [("ship ensemble", "ensemble"), ("ship B2", "b2")])
def test_fallback_to_the_train_recommendation(store, rec, active):
    _train_report(store, rec)
    d = read_deployment(store)
    assert (d.active, d.decided_by, d.decided_at, d.commit, d.run_id) == (active, "train", dt.date(2024, 3, 5), "abc123", None)
    assert rec in d.reason
    assert not deployment_path(store).exists() and not history_path(store).exists()


def test_opened_holdout_without_result_is_not_deployed(store):
    from ltforecast import holdout as H

    _train_report(store, "ship ensemble")
    # the literal paths in deploy.py are holdout.py's
    assert H.opened_path(store) == store.root / "holdout" / "LABELS_OPENED.json"
    assert H.result_path(store) == store.root / "holdout" / "RESULT.json"
    H.opened_path(store).parent.mkdir(parents=True)
    H.opened_path(store).write_text(json.dumps({"opened_utc": "2026-01-07T09:00:00+00:00"}))
    d = read_deployment(store)
    assert (d.active, d.decided_by, d.decided_at) == ("none", "holdout", dt.date(2026, 1, 7))
    assert "not concluded" in d.reason
    assert not deployment_path(store).exists()          # reading never writes
    # once RESULT.json exists (and deployment.json is still missing) the train fallback applies again
    H.result_path(store).write_text("{}")
    assert read_deployment(store).decided_by == "train"


def test_unknown_recommendation_raises(store):
    _train_report(store, "ship everything")
    with pytest.raises(ValueError, match="recommendation"):
        read_deployment(store)


def test_write_appends_history_and_replaces_the_current_decision(store):
    _train_report(store, "ship ensemble")
    a = Deployment("ensemble", "holdout", "passes all six and beats B2", dt.date(2025, 11, 30), "c1", "run1")
    b = Deployment("b2", "kill_switch", "live 3m IC mean -0.03, NW t -2.4", dt.date(2026, 6, 30), "c2", "run1")
    write_deployment(store, a)
    assert read_deployment(store) == a  # the file wins over the train report
    write_deployment(store, b)
    assert read_deployment(store) == b
    assert read_history(store) == [a, b]
    lines = history_path(store).read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["decided_at"] == "2025-11-30"
    assert json.loads(deployment_path(store).read_text())["active"] == "b2"
    assert not list(deployment_path(store).parent.glob("*.tmp"))


@pytest.mark.parametrize("kw", [{"active": "lgbm"}, {"decided_by": "me"}, {"decided_at": "2025-01-01"},
                                {"decided_at": dt.datetime(2025, 1, 1)}])
def test_invalid_decisions_are_refused(kw):
    base = {"active": "b2", "decided_by": "holdout", "reason": "r", "decided_at": dt.date(2025, 1, 1)}
    with pytest.raises(ValueError):
        Deployment(**(base | kw))


def test_a_record_with_unknown_keys_is_refused(store):
    deployment_path(store).parent.mkdir(parents=True)
    deployment_path(store).write_text(json.dumps({"active": "b2", "decided_by": "train", "reason": "r",
                                                  "decided_at": "2025-01-01", "extra": 1}))
    with pytest.raises(ValueError, match="extra"):
        read_deployment(store)


@pytest.fixture
def scored():
    return pl.DataFrame({
        "date": [dt.date(2025, 1, 31)] * 3, "security_id": [1, 2, 3],
        "rank_pct": [1 / 6, 0.5, 5 / 6], "prob": [0.4, 0.5, 0.6], "prob_calibrated": [True] * 3,
        "b2_rank_pct": [5 / 6, 1 / 6, 0.5], "b2_prob": [0.5] * 3, "b2_prob_calibrated": [False] * 3,
    })


def test_active_columns(scored):
    r, p = active_columns(scored, "ensemble")
    assert r.to_list() == scored["rank_pct"].to_list() and p.to_list() == [0.4, 0.5, 0.6]
    assert (r.name, p.name) == ("active_rank_pct", "active_prob")
    r, p = active_columns(scored, "b2")
    assert r.to_list() == scored["b2_rank_pct"].to_list() and p.to_list() == [0.5] * 3
    r, p = active_columns(scored, "none")
    assert r.null_count() == 3 and p.null_count() == 3 and r.dtype == pl.Float64
    with pytest.raises(ValueError, match="active"):
        active_columns(scored, "lgbm")
    with pytest.raises(ValueError, match="b2_rank_pct"):
        active_columns(scored.drop("b2_rank_pct"), "b2")


@pytest.mark.parametrize("active,cal", [("ensemble", True), ("b2", False), ("none", False)])
def test_with_active_columns(scored, active, cal):
    out = with_active_columns(scored, active)
    assert out.columns == [*scored.columns, *ACTIVE_COLS]
    assert out["active_model"].to_list() == [active] * 3
    assert out["active_prob_calibrated"].to_list() == [cal] * 3


@pytest.mark.parametrize(("decided_by", "run_id", "final", "bound"), [
    ("train", None, "f1", False),          # the walk-forward recommendation names no run
    ("holdout", "f1", "f1", False),
    ("holdout", "f1", "f2", True),         # a later fit-final replaced the evaluated run
    ("holdout", "f1", None, True),
    ("retrain", "c1", "c1", False),
    ("retrain", "c1", "f1", True),
    ("kill_switch", "f1", "f1", False),    # inherits the run of the decision it replaced
    ("kill_switch", "f1", "f2", True),
    ("kill_switch", None, "f2", False),    # fired before any bound decision: binds nothing
])
def test_deployment_mismatch_binds_holdout_retrain_and_kill_switch_to_their_run(decided_by, run_id, final, bound):
    d = Deployment("ensemble", decided_by, "test", dt.date(2024, 1, 31), "abc", run_id)
    why = deployment_mismatch(d, final)
    eff = effective_deployment(d, final)
    if bound:
        assert why is not None and f"final model {final} is not the deployed run {run_id}" in why
        assert eff.active == "none" and eff.reason == why
        assert (eff.decided_by, eff.run_id, eff.decided_at) == (d.decided_by, d.run_id, d.decided_at)
    else:
        assert why is None and eff is d

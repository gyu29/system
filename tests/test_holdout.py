"""holdout.py (Phase 9): the one-time holdout evaluation, on small simulated data inside a tmp git repo.

60 stocks, prices 2000-2016. Dates: dev through 2012, gap 2013, holdout 2014 (labels matured by end
2015). The tmp root holds config/ (the frozen universe.yaml and model.yaml), a stand-in src/ and
pyproject.toml, all committed in its own git repository; data/ and experiments/ are ignored. The real
repository is never touched by git here.

The module fixture runs, in order: a dirty-tree attempt, an immature-labels attempt (a hand-built store),
the token before the evaluation, the one successful evaluation (every fit spied on), a second call, and
a write race on a copy of the data directory. Tests assert on what it captured.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from conftest import run_synthetic_pipeline

from ltforecast import calibrate as calibrate_mod
from ltforecast import holdout as H
from ltforecast import pipeline as pipeline_mod
from ltforecast.dataset import HoldoutLockedError, HoldoutToken
from ltforecast.features.catalog import load_catalog
from ltforecast.hitprob import HitClassifier
from ltforecast.models import deploy
from ltforecast.models.baselines import FactorComposite, Ridge
from ltforecast.models.ensemble import Ensemble
from ltforecast.models.lgbm import LGBM, SeedAverage
from ltforecast.models.quantile import QuantileModel
from ltforecast.models.vol import VolModel
from ltforecast.modelconfig import DEFAULT_MODEL_CONFIG, load_model_config
from ltforecast.store import Store
from ltforecast.validation import experiments
from ltforecast.validation.metrics import CheckResult

CATALOG = load_catalog()
START, END = dt.date(2000, 1, 3), dt.date(2016, 12, 30)
DEV_END, HOLDOUT_START, HOLDOUT_END = dt.date(2012, 12, 31), dt.date(2014, 1, 1), dt.date(2014, 12, 31)
NOW = dt.datetime(2016, 12, 31, 12, 0, tzinfo=dt.UTC)
SRC = Path(__file__).resolve().parents[1] / "src"


def small_model_yaml(path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text())
    raw["validation"].update(first_test_year=2010, min_train_months=36, inner_valid_months=12)
    for sec in ("lgbm", "quantile", "hit_classifier"):
        raw[sec]["min_data_in_leaf"] = 50
    raw["calibration"].update(min_rows=200, min_bin_rows=20)
    raw["ensemble"]["importance_max_rows"] = 300
    for sec in ("lgbm", "quantile", "hit_classifier"):
        raw["fast"][sec].update(n_estimators=60, early_stopping_rounds=10)
    raw["fast"]["lgbm"]["seeds"] = [0]
    raw["fast"]["levels"].update(mc_paths=200)
    path.write_text(yaml.safe_dump(raw))


def git(repo: Path, *args: str) -> str:
    """git in a TMP repo only (never the project repository)."""
    assert repo.resolve() != SRC.parent.resolve()
    done = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
         "-c", "tag.gpgsign=false", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout


def make_repo(root: Path) -> str:
    """git init `root` with config/ (already there), a stand-in src/ and pyproject.toml; data/ and
    experiments/ ignored. Returns the commit."""
    (root / "src" / "ltforecast").mkdir(parents=True, exist_ok=True)
    (root / "src" / "ltforecast" / "__init__.py").write_text("# frozen stand-in\n")
    (root / "pyproject.toml").write_text("[project]\nname = 'stand-in'\n")
    (root / ".gitignore").write_text("data/\nexperiments/\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "freeze")
    return git(root, "rev-parse", "HEAD").strip()


def snapshot(*dirs: Path) -> dict[str, tuple[int, int]]:
    """{path: (size, mtime_ns)} of every file under `dirs` (git internals included)."""
    out = {}
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                st = p.stat()
                out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def immature_store(path: Path) -> Store:
    """Hand-built labels / benchmark / prices: holdout 2014, prices only through 2015-06-30, so the
    12m (252-day) windows of the late-2014 dates have not ended. Labels carry only what step 3 reads."""
    store = Store(path)
    days = pl.date_range(dt.date(2013, 1, 1), dt.date(2015, 6, 30), "1d", eager=True)
    cal = days.filter(days.dt.weekday() <= 5)
    month = pl.col("date").dt.truncate("1mo").alias("month")
    month_ends = cal.to_frame("date").group_by(month).agg(pl.col("date").max())["date"]
    hd = month_ends.filter(month_ends.is_between(HOLDOUT_START, HOLDOUT_END)).sort()
    c = cal.to_list()
    rows = []
    for d in hd.to_list():
        i = c.index(d) + 252
        for sid in range(1, 6):
            rows.append({"date": d, "security_id": sid, "period": "holdout",
                         "label_end_12m": c[i] if i < len(c) else None, "excess_12m": 0.1})
    store.write("labels", pl.DataFrame(rows))
    store.write("benchmark_daily", cal.to_frame("date").with_columns(pl.lit(0.0).alias("bench_ret")))
    store.write("prices_daily", cal.to_frame("date").with_columns(pl.lit(1, dtype=pl.Int64).alias("security_id")))
    # hand-built, hence synthetic (the fixture's --fast config is refused on unknown provenance)
    (store.root / "core").mkdir(parents=True, exist_ok=True)
    (store.root / "core" / "PROVENANCE.json").write_text('{"synthetic": true}\n')
    return store


def _max_date(obj):
    if isinstance(obj, pl.DataFrame) and "date" in obj.columns and obj.height:
        return obj["date"].max()
    return None


def spy(mp: pytest.MonkeyPatch, events: list) -> None:
    """Record every model fit (max date of each frame it receives), every pipeline fitting driver and
    calibration fit, and the moment the HoldoutToken is issued, in call order."""
    def wrap_method(cls):
        orig = cls.fit

        def fit(self, *a, **kw):
            dates = [_max_date(x) for x in (*a, *kw.values())]
            events.append(("fit", cls.__name__, max((d for d in dates if d is not None), default=None)))
            return orig(self, *a, **kw)
        mp.setattr(cls, "fit", fit)

    for cls in (Ensemble, LGBM, SeedAverage, Ridge, FactorComposite, VolModel, QuantileModel, HitClassifier):
        wrap_method(cls)

    def wrap_fn(mod, name, date_of):
        orig = getattr(mod, name)

        def fn(*a, **kw):
            events.append(("fit", name, date_of(*a, **kw)))
            return orig(*a, **kw)
        mp.setattr(mod, name, fn)

    wrap_fn(pipeline_mod, "fit_on_all", lambda make, frame, *a, **kw: _max_date(frame))
    wrap_fn(pipeline_mod, "walk_forward", lambda make, frame, *a, **kw: _max_date(frame))
    wrap_fn(pipeline_mod, "build_hit_table", lambda prices, sigma, through, *a, **kw: through)
    wrap_fn(calibrate_mod, "fit_isotonic", lambda oof, labels, **kw: max(_max_date(oof), _max_date(labels)))
    wrap_fn(calibrate_mod, "latest_conformal_offset", lambda q, labels, **kw: max(_max_date(q), _max_date(labels)))

    orig_issue = HoldoutToken._issue.__func__

    def issue(cls):
        events.append(("token", None, None))
        return orig_issue(cls)
    mp.setattr(HoldoutToken, "_issue", classmethod(issue))


def attempt(fn):
    try:
        return fn(), None
    except Exception as e:  # noqa: BLE001 - the fixture records what each attempt raised
        return None, e


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("holdout")
    cfg, _ = run_synthetic_pipeline(
        root, n_stocks=60, start=START, end=END, seed=1, dev_end=DEV_END,
        holdout_start=HOLDOUT_START, holdout_end=HOLDOUT_END,
    )
    small_model_yaml(root / "config" / "model.yaml")
    commit = make_repo(root)
    store = Store(cfg.data_dir)
    mp = pytest.MonkeyPatch()
    # train / fit_final stamp the commit of the code they run (the project repo); here the frozen tree is the
    # tmp repo, so both sides report its commit
    try:
        mp.setattr(pipeline_mod, "git_state", lambda *a, **kw: (commit, False))
        # likewise the code hash: train / fit_final stamp `pipeline.code_hash()` (the code that ran); here the
        # code that "ran" is the tmp tree, so it reports that tree's hash
        tree_hash = experiments.code_hash(root=root)
        mp.setattr(pipeline_mod, "code_hash", lambda *a, **kw: tree_hash)
        mcfg = load_model_config(root / "config" / "model.yaml", fast=True)
        pipeline_mod.train(store, cfg, mcfg, CATALOG)
        run = lambda s=store: H.evaluate_holdout(s, cfg, mcfg, CATALOG, repo_dir=root, now=NOW)  # noqa: E731
        w = {"root": root, "cfg": cfg, "mcfg": mcfg, "store": store, "commit": commit, "tree_hash": tree_hash}

        # dirty tree: an untracked file under src/ and a modified pyproject.toml
        py = (root / "pyproject.toml").read_text()
        (root / "src" / "ltforecast" / "scratch.py").write_text("x = 1\n")
        (root / "pyproject.toml").write_text(py + "# edit\n")
        before = snapshot(store.root, root / ".git")
        _, w["dirty_error"] = attempt(run)
        w["dirty_changed"] = before != snapshot(store.root, root / ".git")
        (root / "src" / "ltforecast" / "scratch.py").unlink()
        (root / "pyproject.toml").write_text(py)

        # train outputs of uncommitted code at the same HEAD (edit src, train, `git checkout -- src`): the
        # tree is clean again but the recorded code hash is not the frozen tree's -> refused, nothing written
        report_path = pipeline_mod.reports_dir(store) / "train_report.json"
        rep_text = report_path.read_text()
        report_path.write_text(json.dumps(json.loads(rep_text) | {"code_hash": "0" * 64}))
        before = snapshot(store.root, root / ".git")
        _, w["dirty_train_error"] = attempt(run)
        w["dirty_train_changed"] = before != snapshot(store.root, root / ".git")
        report_path.write_text(rep_text)

        # immature labels (hand-built store, same clean repo and configs)
        imm = immature_store(tmp_path_factory.mktemp("immature") / "data")
        before = snapshot(imm.root, root / ".git", store.root)
        _, w["immature_error"] = attempt(lambda: run(imm))
        w["immature_changed"] = before != snapshot(imm.root, root / ".git", store.root)
        w["immature_files_after"] = sorted(str(p.relative_to(imm.root)) for p in imm.root.rglob("*") if p.is_file())

        # before the evaluation: no token
        _, w["token_before"] = attempt(lambda: H.post_holdout_token(store))

        # --fast (test-size) models on real or unknown-provenance data: refused before anything is written
        for key, prov in (("fast_real_error", {"synthetic": False}), ("fast_unknown_error", {"synthetic": None})):
            before = snapshot(store.root, root / ".git")
            with pytest.MonkeyPatch.context() as m4:
                m4.setattr(pipeline_mod, "provenance", lambda s, p=prov: p)
                _, w[key] = attempt(run)
            w[key + "_changed"] = before != snapshot(store.root, root / ".git")

        # the evaluation (no models/final yet: fit_final runs inside, spied)
        assert not (store.root / "models" / "final").exists()
        events: list = []
        with pytest.MonkeyPatch.context() as m2:
            spy(m2, events)
            w["result"], err = attempt(run)
        if err is not None:
            raise err
        w["events"] = events

        # a second call: refused, nothing changes
        before = snapshot(store.root)
        _, w["second_error"] = attempt(run)
        w["second_changed"] = before != snapshot(store.root)
        w["token_after"] = H.post_holdout_token(store)

        # a fresh data directory (the evaluated one copied without data/holdout, as after a rebuild) on the
        # same repository: the experiment log remembers the evaluation -> refused, nothing written
        fresh = Store(tmp_path_factory.mktemp("fresh") / "data")
        shutil.copytree(store.root, fresh.root, ignore=shutil.ignore_patterns("holdout"))
        before = snapshot(fresh.root, root / ".git")
        _, w["fresh_error"] = attempt(lambda: run(fresh))
        w["fresh_changed"] = before != snapshot(fresh.root, root / ".git")
        _, w["fresh_token_error"] = attempt(lambda: H.post_holdout_token(fresh, experiments_dir=mcfg.experiments_dir))
        w["fresh"] = fresh

        def bare_copy(name: str) -> Store:
            """The evaluated store without anything the evaluation wrote (another data directory)."""
            c = Store(tmp_path_factory.mktemp(name) / "data")
            shutil.copytree(store.root, c.root)
            for rel in ("holdout/RESULT.json", "holdout/LABELS_OPENED.json", "holdout/forecast.parquet",
                        "models/deployment.json", "models/deployment_history.jsonl", "reports/holdout_report.md"):
                (c.root / rel).unlink()
            return c

        # an evaluation that dies after the labels were opened (an exception in step 6), with its own
        # experiment log so the repository-level lock above does not stop it first
        aborted = bare_copy("aborted")
        mcfg_ab = dataclasses.replace(mcfg, experiments_dir=tmp_path_factory.mktemp("exp_aborted"))

        def boom(*a, **kw):
            raise MemoryError("simulated out of memory in step 6")
        with pytest.MonkeyPatch.context() as m5:
            m5.setattr(H, "frozen_pair_vs_hold", boom)
            _, w["aborted_error"] = attempt(
                lambda: H.evaluate_holdout(aborted, cfg, mcfg_ab, CATALOG, repo_dir=root, now=NOW))
        w.update(aborted=aborted, mcfg_aborted=mcfg_ab)
        _, w["aborted_rerun_error"] = attempt(
            lambda: H.evaluate_holdout(aborted, cfg, mcfg_ab, CATALOG, repo_dir=root, now=NOW))

        # a race on a copy: RESULT.json appears while the evaluation runs (after scoring); own experiment log
        copy = bare_copy("race")
        mcfg_race = dataclasses.replace(mcfg, experiments_dir=tmp_path_factory.mktemp("exp_race"))
        run = lambda s=store: H.evaluate_holdout(s, cfg, mcfg_race, CATALOG, repo_dir=root, now=NOW)  # noqa: E731
        planted = b'{"planted": true}\n'
        orig_score = pipeline_mod.score
        race_events: list = []

        def score_then_plant(*a, **kw):
            out = orig_score(*a, **kw)
            H.result_path(copy).write_bytes(planted)
            return out
        with pytest.MonkeyPatch.context() as m3:
            spy(m3, race_events)
            m3.setattr(pipeline_mod, "score", score_then_plant)
            _, w["race_error"] = attempt(lambda: run(copy))
        w.update(copy=copy, planted=planted, race_events=race_events,
                 race_result_bytes=H.result_path(copy).read_bytes())
        # the labels were opened by that run: without RESULT.json it is still refused
        H.result_path(copy).unlink()
        _, w["opened_error"] = attempt(lambda: run(copy))
        yield w
    finally:
        mp.undo()


# freeze and preconditions --------------------------------------------------------------------------


def test_a_dirty_tree_refuses_and_lists_the_files(world):
    e = world["dirty_error"]
    assert isinstance(e, H.HoldoutRefused), e
    assert e.files == ["pyproject.toml", "src/ltforecast/scratch.py"]
    assert "pyproject.toml" in str(e) and "src/ltforecast/scratch.py" in str(e)
    assert not world["dirty_changed"]


def test_immature_labels_refuse_without_writing_anything(world):
    e = world["immature_error"]
    assert isinstance(e, H.HoldoutRefused), e
    assert "not complete" in str(e)
    # last holdout date 2014-12-31 + 252 weekdays, past the calendar end (2015-06-30)
    assert e.complete_on is not None and dt.date(2015, 12, 1) <= e.complete_on <= dt.date(2016, 1, 31)
    assert str(e.complete_on) in str(e)
    assert not world["immature_changed"]  # no file in the store, the repo (.git: no tag) or the real store
    assert not any(f.startswith(("holdout", "models", "reports")) for f in world["immature_files_after"])


def test_the_token_is_refused_before_the_evaluation_and_given_after(world):
    assert isinstance(world["token_before"], HoldoutLockedError)
    assert isinstance(world["token_after"], HoldoutToken)


def test_holdout_token_is_issued_only_in_holdout_py():
    """Every reference to `_issue` in src/ (as code, not text) sits in holdout.py."""
    users = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "_issue":
                users.add(path.name)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                    and any(isinstance(a, ast.Constant) and a.value == "_issue" for a in node.args):
                users.add(path.name)
    assert users == {"holdout.py"}


# the evaluation --------------------------------------------------------------------------------------


def test_no_fit_sees_a_row_after_dev_end_and_none_happens_after_the_token(world):
    events = world["events"]
    fits = [e for e in events if e[0] == "fit"]
    assert fits, "the refit path ran no fit"
    assert any(name == "fit_on_all" for _, name, _ in fits)
    assert not any(name == "walk_forward" for _, name, _ in fits)  # train is never re-run
    late = [(name, d) for _, name, d in fits if d is not None and d > DEV_END]
    assert not late, late
    assert all(d is not None for _, name, d in fits if name in ("fit_on_all", "build_hit_table", "fit_isotonic"))
    tokens = [i for i, e in enumerate(events) if e[0] == "token"]
    assert len(tokens) == 1
    assert all(i < tokens[0] for i, e in enumerate(events) if e[0] == "fit")


def test_the_evaluation_writes_its_outputs_once(world):
    res, store, commit = world["result"], world["store"], world["commit"]
    assert res.decision.outcome in H.DECISIONS
    stored = json.loads(H.result_path(store).read_text())
    assert stored["decision"] == res.decision.outcome and stored["active"] == res.decision.active
    assert stored["freeze"]["commit"] == commit
    assert stored["freeze"]["tag"] is None and "SYNTHETIC" in stored["freeze"]["tag_note"]
    assert "holdout-" not in git(world["root"], "tag", "--list")  # synthetic: no tag
    assert stored["freeze"]["model_yaml_sha256"] == H._sha256(world["root"] / "config" / "model.yaml")
    assert stored["final_models"]["reused"] is False and stored["final_models"]["trained_through"] == "2012-12-31"
    assert [c["n"] for c in stored["criteria"]] == [1, 2, 3, 4, 5, 6]
    tpsl = stored["criteria"][5]["detail"]
    assert "frozen pair" in tpsl and "leave one fold out" not in tpsl and "in-sample" not in tpsl
    assert stored["b0_ic"] == {"mean_ic": 0.0}
    assert stored["holdout"]["first_date"] >= "2014-01-01" and stored["holdout"]["last_date"] <= "2014-12-31"
    fc = pl.read_parquet(H.holdout_dir(store) / "forecast.parquet")
    assert fc["date"].min() >= HOLDOUT_START and fc["date"].max() <= HOLDOUT_END
    assert fc.height == stored["holdout"]["rows_scored"] and "b2_score" in fc.columns
    d = deploy.read_deployment(store)
    assert (d.active, d.decided_by, d.commit) == (res.decision.active, "holdout", commit)
    md = (store.root / "reports" / "holdout_report.md").read_text()
    assert "SYNTHETIC DATA" in md and "Do not tweak and re-test on the holdout" in md
    assert "Rule (pre-registered)" in md and res.decision.outcome.upper() in md
    from ltforecast.validation.experiments import read_runs
    runs = read_runs(world["mcfg"].experiments_dir).filter(pl.col("name") == "holdout")
    assert runs.height == 1 and runs["n_trials"].to_list() == [0]
    assert json.loads(runs["config_json"][0])["kind"] == "holdout"


def test_the_decision_follows_the_rule_on_the_recorded_numbers(world):
    r = world["result"].result
    d = H.decide(walk_forward_checks=r["walk_forward"]["criteria"], holdout_checks=r["criteria"], vs_b2=r["vs_b2"],
                 ensemble_ic=r["ensemble_ic"], min_tstat=world["mcfg"].production.holdout_min_tstat)
    assert d.outcome == r["decision"]


def test_a_second_call_raises_and_changes_nothing(world):
    assert isinstance(world["second_error"], H.HoldoutAlreadyEvaluated)
    assert not world["second_changed"]


def test_result_is_write_once_when_another_run_wins_the_race(world):
    copy = world["copy"]
    assert isinstance(world["race_error"], H.HoldoutAlreadyEvaluated)
    assert world["race_result_bytes"] == world["planted"]  # the winner's file is untouched
    for rel in ("reports/holdout_report.md", "holdout/forecast.parquet", "holdout/ABORTED.json"):
        assert not (copy.root / rel).exists(), rel
    # the loser opened the labels, so it set NOT DEPLOYED before reading them; it never wrote a decision
    d = deploy.read_deployment(copy)
    assert (d.active, d.decided_by) == ("none", "holdout") and "not concluded" in d.reason
    # models/final matched the frozen state, so the race run reused it: no fit at all
    assert not [e for e in world["race_events"] if e[0] == "fit"]


def test_opened_labels_without_a_result_still_lock_the_holdout(world):
    e = world["opened_error"]
    assert isinstance(e, H.HoldoutAlreadyEvaluated) and "opened" in str(e)


# write-once ------------------------------------------------------------------------------------------


def test_write_once_under_a_thread_race(tmp_path):
    path = tmp_path / "holdout" / "RESULT.json"
    n = 12
    gate = threading.Barrier(n)
    outcome: dict[int, object] = {}

    def go(i):
        gate.wait()
        try:
            H.write_once(path, f'{{"writer": {i}}}'.encode())
            outcome[i] = "ok"
        except H.HoldoutAlreadyEvaluated as e:
            outcome[i] = e

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    winners = [i for i, o in outcome.items() if o == "ok"]
    assert len(winners) == 1 and len(outcome) == n
    assert json.loads(path.read_text()) == {"writer": winners[0]}
    assert [p.name for p in path.parent.iterdir()] == ["RESULT.json"]  # no temp file left


def test_write_once_never_overwrites(tmp_path):
    path = tmp_path / "RESULT.json"
    H.write_once(path, b"first")
    with pytest.raises(H.HoldoutAlreadyEvaluated):
        H.write_once(path, b"second")
    assert path.read_bytes() == b"first"


# decision rule ---------------------------------------------------------------------------------------


def checks(*statuses):
    return [CheckResult(f"c{i}", s, "") for i, s in enumerate(statuses)]


ALL = checks(*["pass"] * 6)
ONE_FAILS = checks(*["pass"] * 5, "fail")
STRONG = {"mean_ic": 0.05, "nw_tstat": 3.0}
B2_BEATEN = {"mean_diff": 0.01, "nw_tstat": 2.5}


def test_decision_deploy_ensemble():
    d = H.decide(walk_forward_checks=ALL, holdout_checks=ALL, vs_b2=B2_BEATEN, ensemble_ic=STRONG)
    assert (d.outcome, d.active) == ("deploy_ensemble", "ensemble")
    assert "Plan 9.5" in d.rule


def test_decision_passes_holdout_but_failed_walk_forward_is_not_ensemble():
    d = H.decide(walk_forward_checks=ONE_FAILS, holdout_checks=ALL, vs_b2=B2_BEATEN, ensemble_ic=STRONG)
    assert (d.outcome, d.active) == ("deploy_b2", "b2")
    assert "walk-forward criteria" in d.reason


@pytest.mark.parametrize("vs_b2", [{"mean_diff": 0.01, "nw_tstat": 1.5}, {"mean_diff": -0.01, "nw_tstat": 2.5},
                                   {"mean_diff": 0.01, "nw_tstat": float("nan")}])
def test_decision_deploy_b2_when_b2_is_not_beaten(vs_b2):
    d = H.decide(walk_forward_checks=ALL, holdout_checks=ALL, vs_b2=vs_b2, ensemble_ic=STRONG)
    assert d.outcome == "deploy_b2"


def test_decision_deploy_b2_when_a_holdout_criterion_fails_or_skips():
    for ho in (ONE_FAILS, checks(*["pass"] * 5, "skip"), []):
        assert H.decide(walk_forward_checks=ALL, holdout_checks=ho, vs_b2=B2_BEATEN,
                        ensemble_ic=STRONG).outcome == "deploy_b2"


@pytest.mark.parametrize("ic", [{"mean_ic": 0.03, "nw_tstat": 1.9}, {"mean_ic": -0.02, "nw_tstat": 2.5},
                                {"mean_ic": 0.0, "nw_tstat": 0.0}, {"mean_ic": float("nan"), "nw_tstat": float("nan")}])
def test_decision_no_deploy_when_b0_is_not_beaten(ic):
    d = H.decide(walk_forward_checks=ONE_FAILS, holdout_checks=ONE_FAILS, vs_b2={"mean_diff": 0.0, "nw_tstat": 0.0},
                 ensemble_ic=ic)
    assert (d.outcome, d.active) == ("no_deploy", "none")


def test_decision_threshold_comes_from_the_config():
    weak = {"mean_ic": 0.05, "nw_tstat": 2.5}
    assert H.decide(walk_forward_checks=ALL, holdout_checks=ALL, vs_b2=B2_BEATEN, ensemble_ic=weak,
                    min_tstat=3.0).outcome == "no_deploy"


# train outputs / final models ------------------------------------------------------------------------


def test_train_outputs_from_another_commit_or_data_are_refused(world):
    store, mcfg, cfg, commit = world["store"], world["mcfg"], world["cfg"], world["commit"]
    oof = pipeline_mod.oof_dir(store)
    state = json.loads((oof / "train_state.json").read_text())
    rep = json.loads((pipeline_mod.reports_dir(store) / "train_report.json").read_text())
    fp = state["data_fingerprint"]
    ch = world["tree_hash"]
    H.check_train_outputs(state, rep, commit, mcfg, cfg, fp, code_hash=ch)  # the fixture's own run passes
    with pytest.raises(H.HoldoutRefused, match="re-run `ltforecast train`"):
        H.check_train_outputs(state, rep, "0" * 40, mcfg, cfg, fp, code_hash=ch)
    first = next(iter(fp))
    with pytest.raises(H.HoldoutRefused, match="data changed"):
        H.check_train_outputs(state, rep, commit, mcfg, cfg, fp | {first: "1:2"}, code_hash=ch)
    with pytest.raises(H.HoldoutRefused, match="different model config"):
        H.check_train_outputs(state | {"effective_config_hash": "x"}, rep, commit, mcfg, cfg, fp, code_hash=ch)
    with pytest.raises(H.HoldoutRefused, match="unlocked"):
        H.check_train_outputs(state | {"periods": ["dev", "holdout"]}, rep, commit, mcfg, cfg, fp, code_hash=ch)


def test_train_outputs_of_other_code_at_the_same_commit_are_refused(world):
    """Same HEAD, but the code that ran train is not the frozen tree (uncommitted edits, since reverted):
    a different, missing or unknown code hash in train_report.json or train_state.json -> re-run train."""
    store, mcfg, cfg, commit, ch = world["store"], world["mcfg"], world["cfg"], world["commit"], world["tree_hash"]
    state = json.loads((pipeline_mod.oof_dir(store) / "train_state.json").read_text())
    rep = json.loads((pipeline_mod.reports_dir(store) / "train_report.json").read_text())
    fp = state["data_fingerprint"]
    assert state["code_hash"] == rep["code_hash"] == ch
    drop = lambda d: {k: v for k, v in d.items() if k != "code_hash"}  # noqa: E731
    for bad_state, bad_rep in ((state, rep | {"code_hash": "f" * 64}), (state | {"code_hash": "f" * 64}, rep),
                               (state, drop(rep)), (drop(state), rep), (state, rep | {"code_hash": "unknown"})):
        with pytest.raises(H.HoldoutRefused, match="code.*re-run `ltforecast train`"):
            H.check_train_outputs(bad_state, bad_rep, commit, mcfg, cfg, fp, code_hash=ch)
    with pytest.raises(H.HoldoutRefused, match="re-run `ltforecast train`"):  # the frozen tree changed instead
        H.check_train_outputs(state, rep, commit, mcfg, cfg, fp, code_hash="e" * 64)


def test_train_outputs_of_other_code_refuse_the_holdout_before_anything_is_written(world):
    e = world["dirty_train_error"]
    assert isinstance(e, H.HoldoutRefused) and "re-run `ltforecast train`" in str(e), e
    assert not world["dirty_train_changed"]


def test_final_models_are_reused_only_when_everything_matches(world):
    store, mcfg, cfg, commit = world["store"], world["mcfg"], world["cfg"], world["commit"]
    meta = json.loads((pipeline_mod.final_dir(store) / "metadata.json").read_text())
    fp = meta["data_fingerprint"]
    ch = world["tree_hash"]
    assert meta["code_hash"] == ch
    assert H.final_matches(meta, commit, mcfg, cfg, fp, code_hash=ch) == (True, "matches")
    for change, why in ((("git_commit", "x"), "git commit"), (("trained_through", "2012-11-30"), "trained_through"),
                        (("periods", ["dev", "holdout"]), "dev rows only"), (("asof", "2016-01-01"), "dev rows only"),
                        (("model_config_hash", "x"), "model config hash"), (("code_hash", "f" * 64), "code hash"),
                        (("code_hash", "unknown"), "code hash"), (("code_hash", None), "code hash")):
        ok, msg = H.final_matches(meta | {change[0]: change[1]}, commit, mcfg, cfg, fp, code_hash=ch)
        assert not ok and why in msg
    no_hash = {k: v for k, v in meta.items() if k != "code_hash"}  # written before the field existed: refit
    assert H.final_matches(no_hash, commit, mcfg, cfg, fp, code_hash=ch) == (False, "differs in code hash")
    assert not H.final_matches(meta, commit, mcfg, cfg, fp | {"2000-01-31": "0:0"}, code_hash=ch)[0]
    assert H.final_matches(None, commit, mcfg, cfg, fp, code_hash=ch) == (False, "no models/final")


def test_the_evaluated_final_models_carry_the_frozen_code_hash(world):
    res = world["result"].result
    assert res["freeze"]["code_hash"] == world["tree_hash"]
    meta = json.loads((pipeline_mod.final_dir(world["store"]) / "metadata.json").read_text())
    assert meta["code_hash"] == world["tree_hash"] and meta["run_id"] == res["final_models"]["run_id"]
    # the deployment names the evaluated run: production can tell a later refit of models/final from it
    assert deploy.read_deployment(world["store"]).run_id == res["final_models"]["run_id"]


# git helpers (tmp repos only) ------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "config").mkdir(parents=True)
    (r / "config" / "a.yaml").write_text("a: 1\n")
    (r / "docs").mkdir()
    (r / "docs" / "notes.md").write_text("hi\n")
    commit = make_repo(r)
    return r, commit


def test_git_freeze_lists_only_frozen_paths(repo):
    r, commit = repo
    assert H.git_freeze(r) == (commit, [])
    (r / "docs" / "notes.md").write_text("changed\n")       # outside the frozen paths: ignored
    (r / "notes.txt").write_text("x\n")
    assert H.git_freeze(r) == (commit, [])
    (r / "config" / "a.yaml").write_text("a: 2\n")
    (r / "config" / "new dir").mkdir()
    (r / "config" / "new dir" / "b.yaml").write_text("b: 1\n")
    git(r, "mv", "src/ltforecast/__init__.py", "src/ltforecast/renamed.py")
    _, dirty = H.git_freeze(r)
    assert dirty == ["config/a.yaml", "config/new dir/b.yaml", "src/ltforecast/renamed.py"]


def test_reverting_an_edit_cleans_the_tree_but_only_the_code_hash_tells_what_ran(repo):
    """The verifier's scenario: commit X, edit src/ without committing (train would run here), then
    `git checkout -- src`. git_freeze sees a clean tree at X either way; the code hash of the edited tree
    differs from the frozen tree's, which is what the holdout compares."""
    r, commit = repo
    frozen = experiments.code_hash(root=r)
    f = r / "src" / "ltforecast" / "__init__.py"
    f.write_text("# an uncommitted edit\n")
    at_train = experiments.code_hash(root=r)
    assert H.git_freeze(r) == (commit, ["src/ltforecast/__init__.py"])
    git(r, "checkout", "--", "src")
    assert H.git_freeze(r) == (commit, [])
    assert at_train != frozen and experiments.code_hash(root=r) == frozen


def test_git_freeze_refuses_a_directory_that_is_not_the_top_level(repo, tmp_path):
    r, _ = repo
    with pytest.raises(H.HoldoutRefused, match="top level"):
        H.git_freeze(r / "config")
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(H.HoldoutRefused):
        H.git_freeze(plain)


def test_tag_is_lightweight_local_and_never_moved(repo):
    r, commit = repo
    H.create_tag(r, "holdout-20261118", commit)
    assert git(r, "rev-parse", "holdout-20261118").strip() == commit
    assert git(r, "cat-file", "-t", "holdout-20261118").strip() == "commit"  # lightweight: no tag object
    H.create_tag(r, "holdout-20261118", commit)  # same commit: kept
    (r / "config" / "a.yaml").write_text("a: 3\n")
    git(r, "commit", "-q", "-am", "later")
    later = git(r, "rev-parse", "HEAD").strip()
    with pytest.raises(H.HoldoutRefused, match="already exists"):
        H.create_tag(r, "holdout-20261118", later)
    assert git(r, "rev-parse", "holdout-20261118").strip() == commit


def test_label_maturity_estimates_the_completion_date(tmp_path, world):
    store = immature_store(tmp_path / "data")
    m = H.label_maturity(store, world["cfg"], 0.95)
    assert not m.complete and m.coverage < 0.95 and len(m.dates) == 12
    assert m.last_price == dt.date(2015, 6, 30)
    # the hand-built calendar has no holidays: 252 weekdays after 2014-12-31
    want = np.busday_offset(np.datetime64("2014-12-31"), 252, roll="forward").astype(dt.date)
    assert m.last_label_end == want


# finding: an evaluation that dies after the labels were opened -------------------------------------


def test_an_abort_after_the_labels_were_opened_leaves_not_deployed_and_a_record(world):
    store, e = world["aborted"], world["aborted_error"]
    assert isinstance(e, MemoryError), e  # re-raised
    assert H.opened_path(store).exists() and not H.result_path(store).exists()
    # never the train fallback: the labels were seen, nothing official is published until resolved by hand
    d = deploy.read_deployment(store)
    assert (d.active, d.decided_by) == ("none", "holdout")
    assert "aborted" in d.reason and "MemoryError" in d.reason
    rec = json.loads((H.holdout_dir(store) / "ABORTED.json").read_text())
    assert "MemoryError" in rec["error"] and rec["freeze"]["commit"] == world["commit"]
    # no RESULT.json: retrain stays locked (an aborted run is no decision) and the holdout never re-runs
    with pytest.raises(HoldoutLockedError):
        H.post_holdout_token(store)
    assert isinstance(world["aborted_rerun_error"], H.HoldoutAlreadyEvaluated)
    # the opening is logged outside the data directory, with that directory
    runs = experiments.read_runs(world["mcfg_aborted"].experiments_dir)
    opened = [json.loads(c) for n, c in zip(runs["name"], runs["config_json"]) if n == H.OPENED_LOG_NAME]
    assert len(opened) == 1 and opened[0]["data_dir"] == str(store.root.resolve())


# finding: a fresh data directory re-opens the holdout ----------------------------------------------


def test_a_fresh_data_directory_on_the_same_repository_is_refused(world):
    e = world["fresh_error"]
    assert isinstance(e, H.HoldoutAlreadyEvaluated), e
    assert str(world["store"].root.resolve()) in str(e)  # names where it was evaluated
    assert not world["fresh_changed"]
    assert not H.holdout_dir(world["fresh"]).exists()


def test_the_retrain_token_in_a_fresh_data_directory_does_not_say_run_the_holdout(world):
    e = world["fresh_token_error"]
    assert isinstance(e, HoldoutLockedError)
    assert "once first" not in str(e) and str(world["store"].root.resolve()) in str(e)
    assert "do not evaluate it again" in str(e)


def test_the_main_run_logs_the_opening_with_its_data_directory(world):
    runs = experiments.read_runs(world["mcfg"].experiments_dir)
    rows = {n: json.loads(c) for n, c in zip(runs["name"], runs["config_json"])}
    assert rows[H.OPENED_LOG_NAME]["data_dir"] == str(world["store"].root.resolve())
    assert rows["holdout"]["data_dir"] == str(world["store"].root.resolve())
    assert rows["holdout"]["synthetic"] is True and rows[H.OPENED_LOG_NAME]["synthetic"] is True


def _log(tmp_path, name, **config):
    experiments.log_run(tmp_path, name, {"kind": name if name == "holdout" else "holdout_opened", **config}, {},
                        n_trials=0)


def test_prior_evaluations_match_overlapping_ranges_and_ignore_synthetic_rehearsals(tmp_path):
    rng = ["2022-11-01", "2025-10-31"]
    assert H.prior_evaluations(tmp_path, dt.date(2022, 11, 1), dt.date(2025, 10, 31), synthetic=False) == []
    _log(tmp_path, "holdout", holdout=rng, data_dir="/syn", synthetic=True)
    _log(tmp_path, "holdout", holdout=["2014-01-01", "2014-12-31"], data_dir="/other", synthetic=False)
    # a synthetic rehearsal never blocks real data; a non-overlapping range never blocks
    assert H.prior_evaluations(tmp_path, dt.date(2022, 11, 1), dt.date(2025, 10, 31), synthetic=False) == []
    # but it blocks another synthetic (or unknown-provenance) run of the same range
    got = H.prior_evaluations(tmp_path, dt.date(2022, 11, 1), dt.date(2025, 10, 31), synthetic=True)
    assert [r["data_dir"] for r in got] == ["/syn"]
    assert len(H.prior_evaluations(tmp_path, dt.date(2022, 11, 1), dt.date(2025, 10, 31), synthetic=None)) == 1
    # a real opening (even one that never concluded) or a row without the flag blocks everything overlapping
    _log(tmp_path, H.OPENED_LOG_NAME, holdout=["2023-01-01", "2023-06-30"], data_dir="/real")
    got = H.prior_evaluations(tmp_path, dt.date(2022, 11, 1), dt.date(2025, 10, 31), synthetic=False)
    assert [r["data_dir"] for r in got] == ["/real"]


# finding: the holdout spent on --fast models ---------------------------------------------------------


def test_fast_models_on_real_or_unknown_data_refuse_before_anything_is_written(world):
    for key in ("fast_real_error", "fast_unknown_error"):
        e = world[key]
        assert isinstance(e, H.HoldoutRefused) and "--fast" in str(e), (key, e)
        assert not world[key + "_changed"], key  # no tag, no marker, no directory


def test_check_fast():
    H.check_fast(fast=False, synthetic=False, allow_fast=False)
    H.check_fast(fast=True, synthetic=True, allow_fast=False)    # the synthetic e2e gate
    H.check_fast(fast=True, synthetic=False, allow_fast=True)    # explicit consent
    for syn in (False, None):
        with pytest.raises(H.HoldoutRefused, match="allow_fast"):
            H.check_fast(fast=True, synthetic=syn, allow_fast=False)


def test_the_freeze_records_the_fast_flag(world):
    assert world["result"].result["freeze"]["fast"] is True
    assert "fast" in (world["store"].root / "reports" / "holdout_report.md").read_text()


# finding: criterion 6 decides the exit label, not the ensemble -------------------------------------


TOL = 0.05


def judge(k_tp=1.5, k_sl=1.0, sharpe=0.8, hold_sharpe=0.8, max_dd=-0.20, hold_max_dd=-0.20, gap=0.01,
          applicable=True):
    return H.judge_tpsl(k_tp=k_tp, k_sl=k_sl, sharpe=sharpe, hold_sharpe=hold_sharpe, max_dd=max_dd,
                        hold_max_dd=hold_max_dd, hit_gap=gap, hit_applicable=applicable, tolerance=TOL)


def rows_with_tpsl(status="fail"):
    names = ["rank_ic", "spread_positive_years", "beats_baseline", "interval_coverage", "calibration", "tpsl_rules"]
    return [{"n": i + 1, "name": n, "status": "pass" if n != "tpsl_rules" else status, "detail": "x"}
            for i, n in enumerate(names)]


def test_hold_pair_matches_hold_by_identity_and_deploys_the_ensemble():
    # what evaluate_forecast builds for the hold pair: beats_hold False, calibration not applicable, so
    # check_criteria marks it "fail"; re-judged per plan 0 it passes and the strong ensemble is deployed
    ok, detail = judge(k_tp=None, k_sl=None, sharpe=float("nan"), hold_sharpe=float("nan"), gap=None,
                       applicable=False)
    assert ok and "plain hold" in detail
    ho = H.apply_tpsl(rows_with_tpsl("fail"), ok, detail, beats_hold=False)
    wf = H.apply_tpsl(rows_with_tpsl("fail"), ok, detail, beats_hold=False)
    assert ho[5]["status"] == "pass" and ho[5]["original_status"] == "fail" and "RISK REFERENCE" in ho[5]["detail"]
    d = H.decide(walk_forward_checks=wf, holdout_checks=ho, vs_b2={"mean_diff": 0.04, "nw_tstat": 4.0},
                 ensemble_ic={"mean_ic": 0.08, "nw_tstat": 5.0})
    assert d.outcome == "deploy_ensemble"
    assert "match or beat a plain 12-month hold" in d.rule and "risk reference levels" in d.rule


def test_a_barrier_pair_that_only_matches_hold_does_not_block_the_ensemble():
    ok, _ = judge()  # Sharpe 0.80 vs 0.80, same drawdown, calibrated; no t-stat gate
    assert ok
    rows = H.apply_tpsl(rows_with_tpsl("fail"), ok, "d", beats_hold=False)
    d = H.decide(walk_forward_checks=rows, holdout_checks=rows, vs_b2={"mean_diff": 0.02, "nw_tstat": 3.5},
                 ensemble_ic={"mean_ic": 0.06, "nw_tstat": 4.0})
    assert d.outcome == "deploy_ensemble"


@pytest.mark.parametrize("kw", [{"sharpe": 0.79}, {"max_dd": -0.21}, {"gap": 0.06}, {"gap": None},
                                {"sharpe": float("nan")}, {"hold_max_dd": None}])
def test_a_barrier_pair_below_hold_or_miscalibrated_fails_criterion_6(kw):
    ok, _ = judge(**kw)
    assert not ok
    rows = H.apply_tpsl(rows_with_tpsl("pass"), ok, "d", beats_hold=False)
    assert rows[5]["status"] == "fail"
    d = H.decide(walk_forward_checks=rows_with_tpsl("pass"), holdout_checks=rows,
                 vs_b2={"mean_diff": 0.02, "nw_tstat": 3.5}, ensemble_ic={"mean_ic": 0.06, "nw_tstat": 4.0})
    assert d.outcome == "deploy_b2"


def test_walk_forward_criterion_6_is_rejudged_from_the_train_report():
    rep = {"exits": {"k_tp": None, "k_sl": None, "verdict": "risk_reference",
                     "holdout": {"sharpe": None, "hold_sharpe": None, "max_dd": None, "hold_max_dd": None}},
           "hit_calibration": {"gap": None, "applicable": False}}
    rows = H.walk_forward_criteria(rows_with_tpsl("fail"), rep, TOL)
    assert rows[5]["status"] == "pass" and rows[5]["original_status"] == "fail"
    rep = {"exits": {"k_tp": 2.0, "k_sl": 1.0, "verdict": "risk_reference",
                     "holdout": {"sharpe": 0.5, "hold_sharpe": 0.6, "max_dd": -0.2, "hold_max_dd": -0.3}},
           "hit_calibration": {"gap": 0.01, "applicable": True}}
    assert H.walk_forward_criteria(rows_with_tpsl("pass"), rep, TOL)[5]["status"] == "fail"
    rep["exits"]["holdout"]["sharpe"] = 0.6
    assert H.walk_forward_criteria(rows_with_tpsl("fail"), rep, TOL)[5]["status"] == "pass"
    # a report without the exits block cannot be re-judged: kept as written
    assert H.walk_forward_criteria(rows_with_tpsl("fail"), {}, TOL)[5]["status"] == "fail"


def test_the_recorded_criterion_6_uses_match_or_beat(world):
    r = world["result"].result
    c6 = r["criteria"][5]
    assert c6["name"] == "tpsl_rules" and ("match-or-beat" in c6["detail"] or "plain hold" in c6["detail"])
    assert "frozen pair" in c6["detail"]
    assert "matches_hold" in r["tpsl"] and "beats_hold" in r["tpsl"]
    assert (c6["status"] == "pass") == (r["tpsl"]["matches_hold"] and r["tpsl"]["hit_calibrated"])
    assert all("original_status" in c for c in r["walk_forward"]["criteria"] if c["name"] == "tpsl_rules")
    assert r["all_criteria_pass"] == all(c["status"] == "pass" for c in r["criteria"])


# finding: criterion 2 on the holdout counts 12-month holdout years ---------------------------------


def month_ends(start: dt.date, n: int) -> list[dt.date]:
    out, y, m = [], start.year, start.month
    for _ in range(n):
        nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
        out.append(nxt - dt.timedelta(days=1))
        y, m = nxt.year, nxt.month
    return out


def test_holdout_years_are_twelve_month_blocks_from_the_holdout_start():
    dates = month_ends(dt.date(2022, 11, 1), 36)  # the real holdout: Nov 2022 -> Oct 2025
    positive = lambda d: dt.date(2023, 1, 1) <= d <= dt.date(2024, 10, 31)  # noqa: E731
    monthly = pl.DataFrame({"date": dates, "spread": [0.18 if positive(d) else -0.18 for d in dates]})
    # calendar years (what spread_by_year does): 2022 -0.18 (2 months), 2023 +0.18, 2024 +0.12, 2025 -0.18
    cal = monthly.group_by(pl.col("date").dt.year()).agg(pl.col("spread").mean()).sort("date")["spread"]
    assert np.allclose(cal.to_numpy(), [-0.18, 0.18, 0.12, -0.18]) and float((cal > 0).mean()) == 0.5
    blocks = H.holdout_year_blocks(monthly, dt.date(2022, 11, 1))
    assert blocks["n_months"].to_list() == [12, 12, 12]
    assert blocks["first_date"].to_list() == [dt.date(2022, 11, 30), dt.date(2023, 11, 30), dt.date(2024, 11, 30)]
    assert np.allclose(blocks["spread"].to_numpy(), [0.12, 0.18, -0.18])
    ok, detail, pct = H.judge_spread_years(blocks, 0.65)
    assert ok and abs(pct - 2 / 3) < 1e-12 and "3 holdout years" in detail and "2022-11" in detail


def test_a_short_trailing_holdout_block_is_dropped_but_a_lone_block_is_kept():
    dates = month_ends(dt.date(2022, 11, 1), 14)
    monthly = pl.DataFrame({"date": dates, "spread": [0.1] * 12 + [-0.5, -0.5]})
    blocks = H.holdout_year_blocks(monthly, dt.date(2022, 11, 1))
    assert blocks["n_months"].to_list() == [12, 2]
    ok, detail, pct = H.judge_spread_years(blocks, 0.65)
    assert ok and pct == 1.0 and "1 partial" in detail
    short = H.holdout_year_blocks(monthly.head(3), dt.date(2022, 11, 1))
    ok, _, pct = H.judge_spread_years(short, 0.65)
    assert ok and pct == 1.0
    assert not H.judge_spread_years(H.holdout_year_blocks(monthly.head(0), dt.date(2022, 11, 1)), 0.65)[0]


def test_the_recorded_criterion_2_states_the_holdout_year_definition(world):
    c2 = world["result"].result["criteria"][1]
    assert c2["name"] == "spread_positive_years" and "holdout year" in c2["detail"]
    assert "holdout_years" in world["result"].result

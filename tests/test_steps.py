"""steps.py (the data steps the CLI and the monthly job share) and the retrain keywords of
pipeline.train / fit_final, on one small simulated data set.

60 stocks, prices 2000-2016. Dates: dev through 2012, gap 2013, holdout 2014, live from 2015. The tmp
model.yaml starts testing in 2010 (36 training months, 12 inner-validation months), so the default run
has three folds (2010-2012) and an unlocked run as of 2016-06-30 walks forward through the last
prediction date whose 12m label had ended by then (mid-2015).
"""

from __future__ import annotations

import datetime as dt
import json

import polars as pl
import pytest
import yaml
from conftest import run_synthetic_pipeline
from typer.testing import CliRunner

from ltforecast.cli import app
from ltforecast.dataset import PERIODS, HoldoutLockedError, HoldoutToken
from ltforecast.features.catalog import load_catalog
from ltforecast.modelconfig import DEFAULT_MODEL_CONFIG, load_model_config
from ltforecast.pipeline import (
    B2_SCORE_COLS,
    SCORE_COLS,
    fit_final,
    load_final,
    load_inputs,
    matured_cutoff,
    oof_dir,
    run_paths,
    score,
    train,
)
from ltforecast.steps import build_core, run_checks, run_features, run_labels
from ltforecast.store import Store

CATALOG = load_catalog()
START, END = dt.date(2000, 1, 3), dt.date(2016, 12, 30)
DEV_END, HOLDOUT_START, HOLDOUT_END = dt.date(2012, 12, 31), dt.date(2014, 1, 1), dt.date(2014, 12, 31)
ASOF = dt.date(2016, 6, 30)


def small_model_yaml(path) -> None:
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


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Raw synthetic data written by the CLI, then every data step called directly."""
    root = tmp_path_factory.mktemp("steps")
    cfg, _ = run_synthetic_pipeline(
        root, n_stocks=60, start=START, end=END, seed=1, dev_end=DEV_END,
        holdout_start=HOLDOUT_START, holdout_end=HOLDOUT_END, steps=(),
    )
    small_model_yaml(root / "config" / "model.yaml")
    lines: dict[str, list[str]] = {}
    out = {}
    for name, fn in (("build", build_core), ("check", run_checks), ("labels", run_labels), ("features", run_features)):
        lines[name] = []
        out[name] = fn(cfg, echo=lines[name].append)
    return cfg, Store(cfg.data_dir), root / "config" / "universe.yaml", out, lines


def test_steps_write_the_tables_and_return_summaries(data):
    cfg, store, _, out, lines = data
    b = out["build"]
    assert b["provenance"]["synthetic"] is True
    assert set(b["rows"]) == {"securities", "prices_daily", "fundamentals_pit", "marketcap_daily", "macro_pit", "universe"}
    for table, n in b["rows"].items():
        assert store.scan(table).select(pl.len()).collect().item() == n, table
    assert json.loads((store.root / "core" / "PROVENANCE.json").read_text())["synthetic"] is True
    assert "WARNING: SYNTHETIC DATA" in lines["build"][-1]
    assert out["labels"]["labels"] == store.scan("labels").select(pl.len()).collect().item()
    assert set(out["labels"]["labelled"]) == set(cfg.labels.horizons)
    assert out["features"]["features"] == store.scan("features").select(pl.len()).collect().item()
    assert (store.root / "reports" / "feature_shift_test.csv").exists()
    results = out["check"]
    assert results and {r.status for r in results} <= {"pass", "warn", "fail", "skip"}
    assert len(lines["check"]) == len(results) + 1 and lines["check"][-1].startswith("coverage and spot-check reports in")


def test_echo_is_optional(data):
    cfg = data[0]
    assert run_checks(cfg) == data[3]["check"]  # silent by default, same results


@pytest.mark.parametrize("cmd", ["check", "labels"])
def test_cli_commands_print_exactly_what_the_steps_echo(data, cmd):
    _, _, config, _, lines = data
    result = CliRunner().invoke(app, [cmd, "--config", str(config)])
    assert result.output == "\n".join(lines[cmd]) + "\n"
    failed = any(r.status == "fail" for r in data[3]["check"])
    assert result.exit_code == (1 if cmd == "check" and failed else 0)


# retrain keywords of train / fit_final --------------------------------------------------------------


def test_unlocked_rows_need_a_token_and_an_asof_date(data):
    cfg, store, root_cfg, _, _ = data
    mcfg = load_model_config(root_cfg.parent / "model.yaml", fast=True)
    with pytest.raises(ValueError, match="HoldoutToken"):
        load_inputs(store, cfg, mcfg, CATALOG, periods=PERIODS)
    with pytest.raises(HoldoutLockedError):
        HoldoutToken()
    with pytest.raises(HoldoutLockedError):  # anything but a real token is refused, even for dev + live rows
        load_inputs(store, cfg, mcfg, CATALOG, through=ASOF, periods=("dev", "live"), unlock=object())
    with pytest.raises(ValueError, match="as-of"):
        load_inputs(store, cfg, mcfg, CATALOG, periods=PERIODS, unlock=HoldoutToken._issue())
    inp = load_inputs(store, cfg, mcfg, CATALOG, through=ASOF, periods=PERIODS, unlock=HoldoutToken._issue())
    assert inp.asof == ASOF and inp.periods == PERIODS
    assert inp.through == inp.frame["date"].max() and inp.through < ASOF
    assert inp.frame["label_end_12m"].max() <= ASOF
    assert set(inp.frame["period"].unique().to_list()) == {"dev", "gap", "holdout", "live"}
    # the next prediction date's 12m window ends after the as-of date
    cal = store.scan("benchmark_daily").select("date").collect().to_series()
    later = store.scan("labels").filter(pl.col("date") > inp.through).select("date").collect()["date"].min()
    assert matured_cutoff([inp.through, later], cal, ASOF, cfg.labels.horizons["12m"]) == inp.through
    assert [f.name for f in inp.folds][-1] == str(inp.through.year)
    default = load_inputs(store, cfg, mcfg, CATALOG)
    assert default.through == DEV_END and default.asof is None and default.frame["period"].unique().to_list() == ["dev"]


@pytest.fixture(scope="module")
def candidate(data, tmp_path_factory):
    cfg, store, root_cfg, _, _ = data
    mcfg = load_model_config(root_cfg.parent / "model.yaml", fast=True)
    mcfg = mcfg.__class__(**{**mcfg.__dict__, "experiments_dir": tmp_path_factory.mktemp("exp")})
    live = oof_dir(store)
    live.mkdir(parents=True, exist_ok=True)
    (live / "sentinel.txt").write_text("incumbent")
    out_dir = store.root / "models" / "candidates" / "r1"
    token = HoldoutToken._issue()
    res = train(store, cfg, mcfg, CATALOG, through=ASOF, periods=PERIODS, unlock=token, out_dir=out_dir)
    final = fit_final(store, cfg, mcfg, CATALOG, through=ASOF, periods=PERIODS, unlock=token, out_dir=out_dir)
    return cfg, mcfg, store, out_dir, res, final


def test_a_candidate_run_writes_only_under_its_out_dir(candidate):
    cfg, _, store, out_dir, res, final = candidate
    rp = run_paths(store, out_dir)
    assert final == rp.final and (rp.final / "metadata.json").exists()
    assert res.paths["forecast"].parent == rp.oof and res.paths["report_md"].parent == rp.reports
    assert (rp.oof / "b2_composite.parquet").exists() and (rp.reports / "baselines.csv").exists()
    assert sorted(p.name for p in oof_dir(store).iterdir()) == ["sentinel.txt"]  # incumbent OOF untouched
    assert not (store.root / "models" / "final").exists() and not (store.root / "reports" / "train_report.json").exists()
    state = json.loads((rp.oof / "train_state.json").read_text())
    assert state["asof"] == ASOF.isoformat() and state["periods"] == list(PERIODS)
    rep = json.loads((rp.reports / "train_report.json").read_text())
    assert rep["data_scope"]["asof"] == ASOF.isoformat()


def test_a_candidate_trains_through_the_last_matured_date(candidate):
    cfg, _, store, out_dir, res, _ = candidate
    meta = json.loads((run_paths(store, out_dir).final / "metadata.json").read_text())
    last = res.forecast["date"].max()
    assert last > HOLDOUT_END and meta["trained_through"] == last.isoformat()  # holdout and live rows used
    assert meta["asof"] == ASOF.isoformat() and meta["periods"] == list(PERIODS)
    assert meta["b2"]["files"] == ["b2", "isotonic_b2"] and set(meta["data_fingerprint"]) >= {last.isoformat()}
    labels = store.scan("labels").filter(pl.col("date") <= last).select("label_end_12m").collect()
    assert labels["label_end_12m"].max() <= ASOF


def test_candidate_final_models_score_with_b2_columns(candidate):
    cfg, _, store, out_dir, _, _ = candidate
    models = load_final(run_paths(store, out_dir).final)
    assert models.b2 is not None
    features = store.scan("features").collect()
    day = features["date"].max()
    out = score(models, features, store.scan("features_raw").collect(), store.scan("prices_daily"),
                store.scan("securities").collect(), dates=[day])
    assert out.columns == list(SCORE_COLS) and out.height > 0
    assert out.select(B2_SCORE_COLS).null_count().sum_horizontal().item() == 0
    assert out["b2_rank_pct"].is_between(0, 1).all() and out["b2_prob"].is_between(0, 1).all()
    want = models.b2.predict(features.filter(pl.col("date") == day).sort("date", "security_id"))
    assert out["b2_score"].to_list() == pytest.approx(want.tolist())

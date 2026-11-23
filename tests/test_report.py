"""Phase 8 ticker report (report.py): ticker resolution, the Wilson interval, the plan-8 text layout on
hand-built forecasts, and one end-to-end run on small synthetic data (train -> fit_final -> forecast)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import types

import numpy as np
import polars as pl
import pytest
import yaml
from conftest import run_synthetic_pipeline

from ltforecast.features.catalog import load_catalog
from ltforecast.modelconfig import DEFAULT_MODEL_CONFIG, load_model_config
from ltforecast.models.deploy import Deployment, write_deployment
from ltforecast.pipeline import final_dir, fit_final, load_final, reports_dir, score, train
from ltforecast.report import (
    BASIS_HOLDOUT,
    BASIS_RETRAINED,
    BASIS_WALK_FORWARD,
    EXIT_ORDERS,
    RISK_REFERENCE,
    SYNTHETIC_BANNER,
    BucketCalibration,
    DriverLine,
    TickerError,
    TickerForecast,
    bucket_calibration,
    render_json,
    render_text,
    _resolve_date,
    resolve_ticker,
    ticker_forecast,
    tpsl_verdict,
    wilson_interval,
)
from ltforecast.store import Store

CATALOG = load_catalog()

# resolve_ticker ------------------------------------------------------------------------------------

D = dt.date(2020, 6, 30)


@pytest.fixture
def securities():
    return pl.DataFrame({
        "security_id": [1, 2, 3, 4],
        "ticker": ["AAPL", "ABC", "ABC", "XYZ"],
        "name": ["Apple", "Old ABC", "New ABC", "Xyz"],
        "first_price_date": [dt.date(2000, 1, 3), dt.date(2000, 1, 3), dt.date(2015, 1, 2), dt.date(2000, 1, 3)],
        "last_price_date": [dt.date(2025, 1, 2), dt.date(2010, 5, 1), dt.date(2025, 1, 2), dt.date(2025, 1, 2)],
    })


def _universe(rows):
    return pl.DataFrame(rows, schema={"date": pl.Date, "security_id": pl.Int64, "in_universe": pl.Boolean},
                        orient="row")


def test_ticker_is_case_insensitive(securities):
    assert resolve_ticker(securities, "aapl", D) == 1
    assert resolve_ticker(securities, " Aapl ", D) == 1


def test_unknown_ticker_raises(securities):
    with pytest.raises(TickerError, match="unknown ticker 'MSFT'"):
        resolve_ticker(securities, "MSFT", D)


def test_reused_ticker_picks_the_one_in_the_universe(securities):
    uni = _universe([(D, 2, False), (D, 3, True), (dt.date(2009, 12, 31), 2, True)])
    assert resolve_ticker(securities, "abc", D, universe=uni) == 3
    # on 2009-12-31 only the old company is a member
    assert resolve_ticker(securities, "ABC", dt.date(2009, 12, 31), universe=uni) == 2


def test_reused_ticker_without_universe_uses_the_price_window(securities):
    assert resolve_ticker(securities, "abc", D) == 3
    assert resolve_ticker(securities, "abc", dt.date(2005, 1, 3)) == 2


def test_reused_ticker_that_is_ambiguous_names_the_candidates(securities):
    uni = _universe([(D, 2, True), (D, 3, True)])
    with pytest.raises(TickerError, match=r"shared by 2 securities.*security_id 2 Old ABC.*security_id 3 New ABC"):
        resolve_ticker(securities, "ABC", D, universe=uni)
    with pytest.raises(TickerError, match="none is in the universe"):
        resolve_ticker(securities, "ABC", D, universe=_universe([(D, 1, True)]))


# Wilson interval and the bucket ---------------------------------------------------------------------


def test_wilson_interval_by_hand():
    # k = 58, n = 100, z = 1.96: p = 0.58, z^2 = 3.8415
    # centre = (0.58 + 3.8415 / 200) / (1 + 3.8415 / 100) = 0.599207 / 1.038415 = 0.577040
    # half = 1.96 / 1.038415 * sqrt(0.58 * 0.42 / 100 + 3.8415 / 40000) = 1.887494 * 0.050318 = 0.094976
    lo, hi = wilson_interval(58, 100)
    assert lo == pytest.approx(0.482065, abs=1e-5) and hi == pytest.approx(0.672016, abs=1e-5)
    # k = 0: lower bound 0, upper bound z^2 / (n + z^2) = 3.8415 / 13.8415
    lo, hi = wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(3.841459 / 13.841459, abs=1e-6)
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def test_bucket_calibration_uses_the_bin_of_the_probability():
    d = dt.date(2011, 1, 31)
    oof = pl.DataFrame({
        "date": [d] * 6, "security_id": [1, 2, 3, 4, 5, 6],
        "prob": [0.55, 0.58, 0.59, 0.61, 0.62, 0.57],
        "prob_calibrated": [True, True, True, True, True, False],
    })
    labels = pl.DataFrame({"date": [d] * 6, "security_id": [1, 2, 3, 4, 5, 6],
                           "excess_12m": [0.1, -0.2, 0.3, 0.4, -0.1, 0.9]})
    b = bucket_calibration(oof, labels, 0.58, outcome="excess_12m", bins=10)
    # bin [0.5, 0.6): ids 1, 2, 3 (id 6 is uncalibrated) -> 2 of 3 beat
    assert (b.bin_lo, b.bin_hi, b.n) == (pytest.approx(0.5), pytest.approx(0.6), 3)
    assert b.realized == pytest.approx(2 / 3)
    assert (b.lo, b.hi) == pytest.approx(wilson_interval(2, 3))
    empty = bucket_calibration(oof, labels, 0.95, outcome="excess_12m")
    assert empty.n == 0 and empty.realized is None and empty.lo is None


# render_text on hand-built forecasts -----------------------------------------------------------------


def _drivers(texts, sign):
    return [DriverLine(f"f{i}", t, None, sign * (3 - i), t) for i, t in enumerate(texts)]


@pytest.fixture
def forecast():
    return TickerForecast(
        ticker="NVDA", security_id=7, name="Nvidia", date=dt.date(2026, 10, 30), data_through=dt.date(2026, 10, 30),
        fundamentals_filed=dt.date(2026, 8, 27), fundamentals_form="10-Q", n_universe=2914,
        active_model="ensemble", deployment_reason="train", rank_pct=0.78, prob=0.58, prob_calibrated=True,
        calibration=BucketCalibration(0.5, 0.6, 1200, 0.58, 0.55, 0.61),
        q10=math.log(1 - 0.38), q50=math.log(1.04), q90=math.log(1.51), sigma_hat=0.46, sigma_median=0.31,
        entry=202.50, tp_pct=0.30, sl_pct=-0.19, tp_price=263.25, sl_price=164.025,
        p_tp=0.38, p_sl=0.27, p_none=0.35, mean_ret_none=0.05, reward_risk=0.30 / 0.19, expected_value=0.065,
        cost=0.002, k_tp=0.75, k_sl=0.5, verdict="exit_orders", mode=EXIT_ORDERS,
        drivers_up=_drivers(["Gross profitability (97th pct)", "12-1 momentum (85th pct)", "SUE (90th pct)"], 1),
        drivers_down=_drivers(["Earnings yield (8th pct)", "Asset growth (91st pct)"], -1),
        live_ic_3m=0.05, live_ic_status="ok", live_ic_detail="", monitor_as_of=dt.date(2026, 10, 30),
        last_retrain=dt.date(2026, 1, 31), trained_through=dt.date(2021, 10, 29), historical_ic=0.05,
        synthetic=False, final_run_id="abc",
    )


PLAN_8 = """\
NVDA — Forecast as of 2026-10-30   (data through 2026-10-30, fundamentals from 10-Q filed 2026-08-27)

  Model rank:        78th percentile of 2,914 US stocks
  P(beat market, 12m): 58%   [historical calibration: 55–61% realized for this bucket]
  12m excess return range:
      10th pct  −38%      median  +4%      90th pct  +51%
  Forecast 12m volatility: 46%  (universe median 31%)

  Levels (entry 202.50, scaled to 46% forecast vol):
      Take profit   263.25  (+30%)   P(hit first) 38%
      Stop loss     164.03  (−19%)   P(hit first) 27%
      Neither within 12 months       35%
      Reward:risk 1.6  ·  Expected value +6.5% after costs
      Mode: EXIT ORDERS  (TP/SL beat plain holding in walk-forward)

  Top drivers ↑  Gross profitability (97th pct), 12-1 momentum (85th pct), SUE (90th pct)
  Top drivers ↓  Earnings yield (8th pct), Asset growth (91st pct)

  Model health: live 3m IC (last 12 months) = 0.05   ✅  ·  last retrain 2026-01-31
  ⚠ Historical skill is modest (IC ≈ 0.05). Treat as one input, not a decision.
"""


def test_render_text_matches_the_plan_layout_line_by_line(forecast):
    got = render_text(forecast).splitlines()
    want = PLAN_8.splitlines()
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g == w


def test_risk_reference_mode(forecast):
    f = dataclasses.replace(forecast, verdict="risk_reference", mode=RISK_REFERENCE)
    lines = render_text(f).splitlines()
    mode = next(s for s in lines if "Mode:" in s)
    assert mode == ("      Mode: RISK REFERENCE LEVELS  (TP/SL did not beat plain holding in walk-forward: "
                    "a move this large is outside the forecast's normal range)")
    assert EXIT_ORDERS not in render_text(f)


def test_not_deployed_hides_rank_probability_and_drivers(forecast):
    f = dataclasses.replace(forecast, active_model="none", rank_pct=None, prob=None, prob_calibrated=False,
                            calibration=None, drivers_up=[], drivers_down=[], mode=RISK_REFERENCE)
    text = render_text(f)
    lines = text.splitlines()
    assert lines[2] == "  Model rank:        NOT DEPLOYED (no model passed; rank and probability withheld)"
    assert lines[3] == "  P(beat market, 12m): NOT DEPLOYED"
    assert "percentile" not in text and "58%" not in text and "Top drivers" not in text
    # ranges and levels are still shown, as reference levels
    assert "10th pct  −38%" in text and "Take profit   263.25  (+30%)" in text
    assert "Mode: RISK REFERENCE LEVELS  (no model deployed" in text
    assert text.rstrip().endswith("Treat as one input, not a decision.")


def test_synthetic_banner_comes_first(forecast):
    lines = render_text(dataclasses.replace(forecast, synthetic=True)).splitlines()
    assert lines[0] == SYNTHETIC_BANNER and "SYNTHETIC DATA" in lines[0]
    assert lines[1] == "" and lines[2].startswith("NVDA — Forecast as of")
    assert SYNTHETIC_BANNER not in render_text(forecast)


def test_missing_monitor_is_not_yet_measurable(forecast):
    f = dataclasses.replace(forecast, live_ic_3m=None, live_ic_status="not_measurable",
                            live_ic_detail="no monitor report yet", monitor_as_of=None)
    health = next(s for s in render_text(f).splitlines() if "Model health" in s)
    assert health == ("  Model health: live 3m IC (last 12 months) = not yet measurable (no monitor report yet)"
                      "   ⚠  ·  last retrain 2026-01-31")
    f = dataclasses.replace(f, live_ic_detail="not yet measurable (needs 7 more months)")
    assert "= not yet measurable (needs 7 more months)   ⚠" in render_text(f)
    # a measured but alerting IC keeps the number and gets the warning marker
    f = dataclasses.replace(forecast, live_ic_3m=-0.02, live_ic_status="alert")
    assert "= -0.02   ⚠" in render_text(f)


def test_b2_missing_levels_and_uncalibrated(forecast):
    f = dataclasses.replace(forecast, active_model="b2", sl_pct=None, sl_price=None, p_sl=0.0, reward_risk=None,
                            prob_calibrated=False, calibration=None, historical_ic=None)
    text = render_text(f)
    assert "78th percentile of 2,914 US stocks  (B2 factor composite)" in text
    assert "[uncalibrated" in text
    assert "      Stop loss     none              P(hit first) 0%" in text
    assert "Reward:risk n/a" in text
    assert "Historical skill is unknown (no train report). Treat as one input, not a decision." in text


def test_in_sample_dates_are_flagged(forecast):
    f = dataclasses.replace(forecast, date=dt.date(2020, 6, 30))
    assert render_text(f).splitlines()[1] == "  (in-sample date: the final models were trained through 2021-10-29)"


def test_json_form_is_strict_and_complete(forecast):
    f = dataclasses.replace(forecast, mean_ret_none=None, reward_risk=None)
    doc = json.loads(render_json(f))
    assert doc["ticker"] == "NVDA" and doc["date"] == "2026-10-30" and doc["deployed"] is True
    assert doc["calibration"] == {"bin_lo": 0.5, "bin_hi": 0.6, "n": 1200, "realized": 0.58, "lo": 0.55, "hi": 0.61}
    assert doc["drivers_up"][0]["text"] == "Gross profitability (97th pct)"
    assert doc["display"]["q10"] == pytest.approx(-0.38) and doc["q10"] == pytest.approx(math.log(0.62))
    assert doc["mean_ret_none"] is None and doc["in_sample"] is False


# the TP/SL verdict: walk-forward AND the locked holdout (plan 0 criterion 6) -------------------------


def _models(verdict="exit_orders", k_tp=0.75, k_sl=0.5):
    return types.SimpleNamespace(verdict=verdict, k_tp=k_tp, k_sl=k_sl)


def _write_result(store, k_tp, k_sl, beats_hold, train_verdict="exit_orders"):
    d = store.root / "holdout"
    d.mkdir(parents=True, exist_ok=True)
    (d / "RESULT.json").write_text(json.dumps(
        {"decision": "deploy_b2", "tpsl": {"k_tp": k_tp, "k_sl": k_sl, "beats_hold": beats_hold,
                                           "train_verdict": train_verdict}}))


def test_tpsl_verdict_without_holdout_is_the_walk_forward_one(tmp_path):
    store = Store(tmp_path)
    assert tpsl_verdict(store, _models("exit_orders")) == ("exit_orders", BASIS_WALK_FORWARD)
    assert tpsl_verdict(store, _models("risk_reference")) == ("risk_reference", BASIS_WALK_FORWARD)


def test_tpsl_verdict_holdout_rejects_the_frozen_pair(tmp_path):
    store = Store(tmp_path)
    _write_result(store, 0.75, 0.5, beats_hold=False)
    assert tpsl_verdict(store, _models("exit_orders")) == ("risk_reference", BASIS_HOLDOUT)


def test_tpsl_verdict_holdout_confirms_the_frozen_pair(tmp_path):
    store = Store(tmp_path)
    _write_result(store, 0.75, None, beats_hold=True)
    assert tpsl_verdict(store, _models("exit_orders", k_sl=None)) == ("exit_orders", BASIS_HOLDOUT)
    # both tests must pass: a walk-forward failure stays risk reference
    assert tpsl_verdict(store, _models("risk_reference", k_sl=None)) == ("risk_reference", BASIS_HOLDOUT)


def test_tpsl_verdict_after_a_retrain_to_another_pair_is_walk_forward_only(tmp_path):
    store = Store(tmp_path)
    _write_result(store, 0.75, 0.5, beats_hold=False)
    assert tpsl_verdict(store, _models("exit_orders", k_tp=1.0)) == ("exit_orders", BASIS_RETRAINED)
    assert tpsl_verdict(store, _models("exit_orders", k_sl=None)) == ("exit_orders", BASIS_RETRAINED)


def test_render_text_names_the_holdout_basis(forecast):
    f = dataclasses.replace(forecast, verdict_basis=BASIS_HOLDOUT, train_verdict="exit_orders")
    mode = next(s for s in render_text(f).splitlines() if "Mode:" in s)
    assert mode == "      Mode: EXIT ORDERS  (TP/SL beat plain holding in walk-forward and on the locked holdout)"
    f = dataclasses.replace(f, verdict="risk_reference", mode=RISK_REFERENCE)
    mode = next(s for s in render_text(f).splitlines() if "Mode:" in s)
    assert mode == ("      Mode: RISK REFERENCE LEVELS  (TP/SL did not beat plain holding on the locked holdout: "
                    "a move this large is outside the forecast's normal range)")
    assert EXIT_ORDERS not in render_text(f)
    f = dataclasses.replace(forecast, verdict_basis=BASIS_RETRAINED, train_verdict="exit_orders")
    mode = next(s for s in render_text(f).splitlines() if "Mode:" in s)
    assert mode == ("      Mode: EXIT ORDERS  (TP/SL beat plain holding in walk-forward; the locked holdout "
                    "tested a different pair)")


def test_json_carries_the_verdict_basis(forecast):
    doc = json.loads(render_json(dataclasses.replace(forecast, verdict="risk_reference", mode=RISK_REFERENCE,
                                                     verdict_basis=BASIS_HOLDOUT, train_verdict="exit_orders")))
    assert (doc["verdict"], doc["verdict_basis"], doc["train_verdict"]) == (
        "risk_reference", BASIS_HOLDOUT, "exit_orders")


# the default date: the latest COMPLETE month-end, like `monthly` ---------------------------------------


def _date_store(tmp_path, last_price):
    store = Store(tmp_path)
    days = pl.date_range(dt.date(2016, 9, 1), last_price, eager=True).alias("date")
    days = days.filter(days.dt.weekday() <= 5)
    store.write("prices_daily", pl.DataFrame({"security_id": [1] * days.len(), "date": days}))
    ends = (days.to_frame().group_by(pl.col("date").dt.month_start().alias("m"))
            .agg(pl.col("date").max().alias("end"))["end"].sort())
    store.write("features", pl.DataFrame({"date": ends, "security_id": [1] * ends.len()}))
    return store


def test_default_date_skips_the_running_month(tmp_path):
    # prices through Wed 2016-12-14: features hold the partial month's 2016-12-14, monthly scores 2016-11-30
    store = _date_store(tmp_path, dt.date(2016, 12, 14))
    assert store.scan("features").collect()["date"].max() == dt.date(2016, 12, 14)
    assert _resolve_date(store, None) == dt.date(2016, 11, 30)
    assert _resolve_date(store, dt.date(2016, 12, 14)) == dt.date(2016, 11, 30)
    assert _resolve_date(store, dt.date(2016, 11, 15)) == dt.date(2016, 10, 31)


def test_default_date_keeps_a_complete_final_month(tmp_path):
    store = _date_store(tmp_path, dt.date(2016, 12, 30))  # Fri 2016-12-30, the last weekday of December
    assert _resolve_date(store, None) == dt.date(2016, 12, 30)


# end to end on synthetic data -------------------------------------------------------------------------

START, END = dt.date(2000, 1, 3), dt.date(2016, 12, 30)
DEV_END, HOLDOUT_START, HOLDOUT_END = dt.date(2012, 12, 31), dt.date(2014, 1, 1), dt.date(2014, 12, 31)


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
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("report")
    cfg, _ = run_synthetic_pipeline(root, n_stocks=60, start=START, end=END, seed=1, dev_end=DEV_END,
                                    holdout_start=HOLDOUT_START, holdout_end=HOLDOUT_END)
    small_model_yaml(root / "config" / "model.yaml")
    mcfg = load_model_config(root / "config" / "model.yaml", fast=True)
    mcfg = dataclasses.replace(mcfg, experiments_dir=tmp_path_factory.mktemp("exp"))
    store = Store(cfg.data_dir)
    train(store, cfg, mcfg, CATALOG)
    fit_final(store, cfg, mcfg, CATALOG)
    return cfg, mcfg, store


@pytest.fixture(scope="module")
def full_day(trained):
    """The latest feature date scored whole, and a universe member with both levels."""
    _, _, store = trained
    feats = store.scan("features").collect()
    day = feats["date"].max()
    models = load_final(final_dir(store))
    out = score(models, feats, store.scan("features_raw").collect(), store.scan("prices_daily"),
                store.scan("securities").collect(), dates=[day])
    sid = int(out.sort("rank_pct")["security_id"][out.height // 3])
    ticker = store.scan("securities").filter(pl.col("security_id") == sid).collect()["ticker"][0]
    return day, out, sid, ticker, models


def _set_active(store, active):
    write_deployment(store, Deployment(active, "train", "test", dt.date(2020, 1, 1)))


def test_end_to_end_scores_within_the_full_cross_section(trained, full_day):
    cfg, mcfg, store = trained
    day, out, sid, ticker, models = full_day
    _set_active(store, "ensemble")
    f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker.lower())
    me = out.filter(pl.col("security_id") == sid).row(0, named=True)
    assert f.security_id == sid and f.date == day and f.n_universe == out.height
    assert f.rank_pct == pytest.approx(me["rank_pct"]) and f.prob == pytest.approx(me["prob"])
    assert f.sigma_hat == pytest.approx(me["sigma_hat"])
    assert f.sigma_median == pytest.approx(out["sigma_hat"].median())
    assert (f.q10, f.q50, f.q90) == pytest.approx((me["q10"], me["q50"], me["q90"]))
    # entry = the unadjusted close on the date; TP / SL = entry x the scored ratios
    px = store.scan("prices_daily").filter((pl.col("security_id") == sid) & (pl.col("date") == day)).collect()
    assert f.data_through == day and f.entry == pytest.approx(px["close_unadj"][0])
    assert models.k_tp is not None and models.k_sl is not None  # this fixture's pair has both barriers
    assert f.tp_pct == pytest.approx(me["tp_level"]) and f.sl_pct == pytest.approx(me["sl_level"])
    assert f.tp_price == pytest.approx(f.entry * (1 + me["tp_level"]))
    assert f.sl_price == pytest.approx(f.entry * (1 + me["sl_level"]))
    assert (f.p_tp, f.p_sl, f.p_none) == pytest.approx((me["p_tp"], me["p_sl"], me["p_none"]))
    # expected value after costs, from the fields; mean_ret_none from the Monte Carlo table
    assert f.mean_ret_none is not None and f.cost == pytest.approx(mcfg.costs_bps / 1e4)
    want = f.p_tp * f.tp_pct + f.p_sl * f.sl_pct + f.p_none * f.mean_ret_none - 2 * f.cost
    assert f.expected_value == pytest.approx(want)
    assert f.reward_risk == pytest.approx(f.tp_pct / -f.sl_pct)
    assert f.mode == (EXIT_ORDERS if models.verdict == "exit_orders" else RISK_REFERENCE)  # no RESULT.json
    assert (f.verdict, f.verdict_basis, f.train_verdict) == (models.verdict, BASIS_WALK_FORWARD, models.verdict)
    assert f.synthetic is True and f.final_run_id == models.meta["run_id"]
    assert f.trained_through == DEV_END and f.last_retrain is not None
    # fundamentals: an ARQ / ARY filing usable by the date
    assert f.fundamentals_filed is not None and f.fundamentals_filed < day and f.fundamentals_form in ("10-Q", "10-K")
    assert len(f.drivers_up) <= 3 and len(f.drivers_down) <= 3 and f.drivers_up + f.drivers_down
    rep = json.loads((reports_dir(store) / "train_report.json").read_text())
    assert f.historical_ic == pytest.approx(rep["evaluation"]["ic"]["mean_ic"])
    text = render_text(f)
    assert text.startswith(SYNTHETIC_BANNER) and "not yet measurable" in text
    assert text.rstrip().endswith("Treat as one input, not a decision.")
    json.loads(render_json(f))


def test_end_to_end_bucket_matches_the_oof_calibration(trained, full_day):
    cfg, mcfg, store = trained
    _, _, _, ticker, _ = full_day
    _set_active(store, "ensemble")
    f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
    if not f.prob_calibrated:
        pytest.skip("final isotonic map not fitted on this tiny data")
    c = f.calibration
    assert c is not None and c.bin_lo <= f.prob <= c.bin_hi
    if c.n:
        assert c.lo <= c.realized <= c.hi


def test_end_to_end_b2_and_not_deployed(trained, full_day):
    cfg, mcfg, store = trained
    day, out, sid, ticker, _ = full_day
    _set_active(store, "b2")
    f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
    me = out.filter(pl.col("security_id") == sid).row(0, named=True)
    assert f.active_model == "b2" and f.rank_pct == pytest.approx(me["b2_rank_pct"])
    assert f.prob == pytest.approx(me["b2_prob"])
    assert "(B2 factor composite)" in render_text(f)
    assert f.prob_calibrated == bool(me["b2_prob_calibrated"])
    if f.prob_calibrated:  # bucket rebuilt from the walk-forward B2 OOF probabilities
        c = f.calibration
        assert c is not None and c.n > 0 and c.bin_lo <= f.prob <= c.bin_hi and c.lo <= c.realized <= c.hi
    _set_active(store, "none")
    f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
    assert f.rank_pct is None and f.prob is None and f.mode == RISK_REFERENCE and not f.drivers_up
    assert "NOT DEPLOYED" in render_text(f)


def test_end_to_end_a_final_model_other_than_the_deployed_run_is_not_deployed(trained, full_day):
    from ltforecast import production

    cfg, mcfg, store = trained
    day, out, sid, ticker, models = full_day
    run_id = models.meta["run_id"]
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2020, 1, 1), "c0", run_id))
    f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
    assert f.active_model == "ensemble" and f.rank_pct is not None
    _, info = production.score_date(store, cfg, day)
    assert info["deployment_mismatch"] is None and info["active_model"] == "ensemble"

    # the holdout evaluated another run (models/final was refit after it): NOT DEPLOYED, not official
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2020, 1, 1), "c0", "evaluated-run"))
    f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
    assert f.active_model == "none" and f.rank_pct is None and f.prob is None and f.mode == RISK_REFERENCE
    assert f"final model {run_id} is not the deployed run evaluated-run" in f.deployment_reason
    assert "NOT DEPLOYED (models/final is not the deployed run;" in render_text(f)
    frame, info = production.score_date(store, cfg, day)
    assert info["active_model"] == "none" and "evaluated-run" in info["deployment_mismatch"]
    assert info["deployment"]["active"] == "ensemble"  # the stored decision is reported unchanged
    assert frame["active_rank_pct"].null_count() == frame.height
    status = production.official_status([], day, day, dt.date(2000, 1, 31),
                                        deployment_mismatch=info["deployment_mismatch"])
    assert status["official"] is False and "not deployed" in status["reason"]
    _set_active(store, "ensemble")


def test_end_to_end_holdout_rejection_turns_exit_orders_into_risk_reference(trained, full_day, monkeypatch):
    import ltforecast.pipeline as P

    cfg, mcfg, store = trained
    _, _, _, ticker, models = full_day
    _set_active(store, "b2")  # deploy_b2 after the holdout: still deployed
    wf = dataclasses.replace(models, verdict="exit_orders")  # walk-forward said exit orders
    monkeypatch.setattr(P, "load_final", lambda _d: wf)
    path = store.root / "holdout" / "RESULT.json"
    assert not path.exists()
    try:
        assert ticker_forecast(store, cfg, mcfg, CATALOG, ticker).mode == EXIT_ORDERS
        _write_result(store, models.k_tp, models.k_sl, beats_hold=False)
        f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
        assert (f.mode, f.verdict, f.verdict_basis, f.train_verdict) == (
            RISK_REFERENCE, "risk_reference", BASIS_HOLDOUT, "exit_orders")
        assert "did not beat plain holding on the locked holdout" in render_text(f)
        _write_result(store, models.k_tp, models.k_sl, beats_hold=True)
        assert ticker_forecast(store, cfg, mcfg, CATALOG, ticker).mode == EXIT_ORDERS
    finally:
        path.unlink(missing_ok=True)
        _set_active(store, "ensemble")


def test_end_to_end_reads_the_latest_monitor(trained, full_day):
    cfg, mcfg, store = trained
    _, _, _, ticker, _ = full_day
    _set_active(store, "ensemble")
    rdir = reports_dir(store)
    base = {"synthetic": True, "active_model": "ensemble", "psi": [], "coverage": {}, "calibration": {},
            "tpsl": {}, "kill_switch": {"triggered": False, "detail": ""}, "alerts": []}
    for day, mean in (("2016-10-31", -0.3), ("2016-11-30", 0.05)):
        live = {"mean": mean, "tstat": 2.5, "n_months": 12, "status": "ok", "detail": ""}
        (rdir / f"monitor_{day}.json").write_text(json.dumps(base | {"as_of": day, "live_ic": {"3m": live, "6m": live}}))
    (rdir / "monitor_garbage.json").write_text("{")
    (rdir / "monitor_2016-12-31.json").write_text("{")  # newest but unreadable: the next one is used
    try:
        f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
        assert f.live_ic_3m == pytest.approx(0.05) and f.monitor_as_of == dt.date(2016, 11, 30)
        assert "= 0.05   ✅" in render_text(f)
    finally:
        for p in rdir.glob("monitor_*.json"):
            p.unlink()


def test_end_to_end_errors(trained, full_day):
    cfg, mcfg, store = trained
    day, out, _, _, _ = full_day
    with pytest.raises(TickerError, match="unknown ticker"):
        ticker_forecast(store, cfg, mcfg, CATALOG, "NOPE_NOT_A_TICKER")
    uni = store.scan("universe").filter((pl.col("date") == day) & ~pl.col("in_universe")).collect()
    sec = store.scan("securities").collect()
    outside = sec.filter(pl.col("security_id").is_in(uni["security_id"].implode()))
    if outside.height:
        with pytest.raises(TickerError, match="not in the universe"):
            ticker_forecast(store, cfg, mcfg, CATALOG, outside["ticker"][0])
    # a date between month-ends maps back to the previous feature date
    f = ticker_forecast(store, cfg, mcfg, CATALOG, full_day[3], day + dt.timedelta(days=1))
    assert f.date == day
    assert np.isfinite(f.sigma_hat)


def test_end_to_end_bucket_follows_a_promoted_retrain_candidate(trained, full_day):
    """After `retrain` promotes a candidate, models/final carries the candidate's isotonic maps, so the
    historical-calibration bucket must come from the candidate's OOF (models/candidates/<id>/oof) and the
    labels of every period that matured by the retrain's `through`, not from the stale models/oof."""
    import shutil

    from ltforecast.pipeline import oof_dir

    cfg, mcfg, store = trained
    _, _, _, ticker, _ = full_day
    _set_active(store, "ensemble")
    live = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
    if not live.prob_calibrated:
        pytest.skip("final isotonic map not fitted on this tiny data")
    k = min(int(math.floor(live.prob * 10)), 9)
    outcome = mcfg.calibration.outcome
    through = dt.date(2015, 12, 31)

    # the candidate's OOF: every labelled month-end from 2010 in every period, all in today's bin
    labels = store.scan("labels").select("date", "security_id", "period", outcome, "label_end_12m").collect()
    cand_keys = labels.filter(pl.col("date") >= dt.date(2010, 1, 1)).select("date", "security_id")
    cand = store.root / "models" / "candidates" / "cand1"
    (cand / "oof").mkdir(parents=True)
    (cand / "reports").mkdir(parents=True)
    cand_keys.with_columns(pl.lit((k + 0.5) / 10).alias("prob"), pl.lit(True).alias("prob_calibrated"),
                           pl.lit(0.0).alias("pred")).write_parquet(cand / "oof" / "forecast.parquet")
    shutil.copy(reports_dir(store) / "train_report.json", cand / "reports" / "train_report.json")
    log = store.root / "models" / "retrain_log.jsonl"
    log.write_text(json.dumps({"run_id": "cand1", "promoted": True, "candidate_dir": "models/candidates/cand1",
                               "through": through.isoformat()}) + "\n")
    _write_result(store, None, None, beats_hold=False)
    try:
        f = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
        assert f.prob == pytest.approx(live.prob)  # same models/final (only the bucket source moved)
        # by hand: candidate rows joined to labels matured by `through` (any period), share with outcome > 0
        ev = (cand_keys.join(labels, on=["date", "security_id"], how="inner")
              .filter(pl.col("label_end_12m").is_not_null() & (pl.col("label_end_12m") <= through)
                      & pl.col(outcome).is_not_null()))
        assert set(ev["period"].unique()) - {"dev"}, "the candidate bucket must reach past the dev period"
        n, beat = ev.height, int((ev[outcome] > 0).sum())
        c = f.calibration
        assert c is not None and (c.bin_lo, c.bin_hi) == pytest.approx((k / 10, (k + 1) / 10))
        assert c.n == n and c.realized == pytest.approx(beat / n)
        assert (c.lo, c.hi) == pytest.approx(wilson_interval(beat, n))
        assert c.n != live.calibration.n  # not the stale models/oof dev bucket
        # B2 resolves its OOF next to the candidate's forecast.parquet too: the candidate has none -> no bucket
        assert (oof_dir(store) / "b2_composite.parquet").exists()
        _set_active(store, "b2")
        fb = ticker_forecast(store, cfg, mcfg, CATALOG, ticker)
        if fb.prob_calibrated:
            assert fb.calibration is None
    finally:
        log.unlink(missing_ok=True)
        shutil.rmtree(store.root / "models" / "candidates", ignore_errors=True)
        (store.root / "holdout" / "RESULT.json").unlink(missing_ok=True)
        _set_active(store, "ensemble")

"""monitor.py (Phase 10 live monitoring): PSI by hand, coverage alerts, live IC from a hand-built
prediction log + labels (matured, official, unlocked rows only), the kill switch, not-measurable
messages, TP/SL barrier outcomes and the fixed JSON schema."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math

import numpy as np
import polars as pl
import pytest

from ltforecast import monitor
from ltforecast.modelconfig import DEFAULT_MODEL_CONFIG, load_model_config
from ltforecast.models.deploy import Deployment, read_deployment, read_history, write_deployment
from ltforecast.production import archive_predictions
from ltforecast.store import Store

N = 15
SIDS = list(range(1, N + 1))
FEATURES = ["f1", "f2"]
SCHEMA_KEYS = {"as_of", "synthetic", "active_model", "live_ic", "psi", "coverage", "calibration", "tpsl",
               "kill_switch", "alerts"}


class FakeCatalog:
    def names(self, kind=None, family=None):
        return list(FEATURES)


def month_ends(start: dt.date, n: int) -> list[dt.date]:
    out = []
    for k in range(n):
        m = start.year * 12 + start.month - 1 + k
        d = monitor.add_months(dt.date(m // 12, m % 12 + 1, 1), 1) - dt.timedelta(days=1)
        while d.weekday() >= 5:
            d -= dt.timedelta(days=1)
        out.append(d)
    return out


def mcfg(**monitor_overrides):
    m = load_model_config(DEFAULT_MODEL_CONFIG)
    return dataclasses.replace(m, monitor=dataclasses.replace(m.monitor, **monitor_overrides))


def label_rows(dates, excess_by_date, period="live"):
    """excess_by_date: date -> array over SIDS used for every horizon; label ends at date + 91/182/365 days."""
    rows = []
    for d in dates:
        x = excess_by_date[d]
        for i, sid in enumerate(SIDS):
            rows.append({"date": d, "security_id": sid, "period": period if isinstance(period, str) else period[d],
                         "excess_3m": float(x[i]), "excess_6m": float(x[i]), "excess_12m": float(x[i]),
                         "label_end_3m": d + dt.timedelta(days=91), "label_end_6m": d + dt.timedelta(days=182),
                         "label_end_12m": d + dt.timedelta(days=365)})
    return pl.DataFrame(rows)


def pred_frame(d: dt.date, rank: np.ndarray, *, levels: bool = False, model: str = "ensemble") -> pl.DataFrame:
    return pl.DataFrame({
        "date": [d] * N, "security_id": SIDS, "active_model": [model] * N,
        "active_rank_pct": rank.astype(float), "active_prob": np.full(N, 0.5), "q10": np.full(N, -1.0),
        "q50": np.zeros(N), "q90": np.full(N, 1.0), "sigma_hat": np.full(N, 0.3), "p_tp": np.full(N, 0.3), "p_sl": np.full(N, 0.3),
        "tp_level": np.full(N, 0.2) if levels else np.full(N, None, dtype=object),
        "sl_level": np.full(N, -0.15) if levels else np.full(N, None, dtype=object),
    }, schema_overrides={"tp_level": pl.Float64, "sl_level": pl.Float64})


def log_prediction(store, d, rank, *, official=True, backfill=False, rerun=False, stamp=None, model="ensemble",
                   levels=False, drop=()):
    """`levels`: log TP/SL levels (tp +20%, sl -15%); `drop`: security ids left out of the file."""
    status = {"official": official, "rerun": rerun, "backfill": backfill, "reason": "test"}
    info = {"final_run_id": "r1", "trained_through": dt.date(2021, 10, 29), "active_model": model,
            "k_tp": None, "k_sl": None}
    frame = pred_frame(d, rank, model=model, levels=levels).filter(~pl.col("security_id").is_in(list(drop)))
    return archive_predictions(store, frame, date=d, stamp=stamp or f"{d:%Y%m%d}T000000Z", info=info,
                               status=status, checks_mode="enforce", checks_failed=[], synthetic=True, commit="test")


def base_tables(store, dates, *, features_raw=None):
    """universe, features_raw and benchmark_daily for `dates` (constant: no coverage alert)."""
    uni = pl.DataFrame([{"date": d, "security_id": s, "in_universe": True} for d in dates for s in SIDS])
    store.write("universe", uni)
    if features_raw is None:
        features_raw = uni.select("date", "security_id").with_columns(
            pl.col("security_id").cast(pl.Float64).alias("f1"), (pl.col("security_id") * 2.0).alias("f2"))
    store.write("features_raw", features_raw)
    cal = pl.date_range(dates[0] - dt.timedelta(days=30), dates[-1] + dt.timedelta(days=400), "1d", eager=True)
    store.write("benchmark_daily", cal.filter(cal.dt.weekday() <= 5).to_frame("date"))


RANK = np.array(SIDS) / (N + 1)


# PSI ------------------------------------------------------------------------------------------------


def test_psi_by_hand_two_features_known_bins():
    ref_raw = pl.DataFrame({"f1": np.arange(1.0, 11.0), "f2": np.arange(1.0, 11.0)})
    ref = monitor.psi_reference(ref_raw, FEATURES, bins=2)
    # one inner edge at the median 5.5: (-inf, 5.5] holds 1..5, (5.5, inf) holds 6..10
    assert ref.filter(pl.col("feature") == "f1")["hi"].to_list() == [5.5, math.inf]
    assert ref.filter(pl.col("feature") == "f1")["share"].to_list() == [0.5, 0.5]
    cur = pl.DataFrame({"f1": [1.0] * 8 + [9.0] * 2, "f2": [2.0] * 5 + [7.0] * 5})
    out = {r["feature"]: r for r in monitor.psi_table(ref, cur, FEATURES, alert=0.25)}
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)   # 0.41589
    assert out["f1"]["psi"] == pytest.approx(expected, abs=1e-12)
    assert out["f1"]["psi"] == pytest.approx(0.415888, abs=1e-6) and out["f1"]["alert"] is True
    assert out["f2"]["psi"] == pytest.approx(0.0, abs=1e-15) and out["f2"]["alert"] is False


def test_psi_empty_bin_uses_the_floor_and_nulls_are_left_out():
    ref = monitor.psi_reference(pl.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, None]}), ["f1"], bins=2)
    cur = pl.DataFrame({"f1": [1.0, 2.0, None, None]})   # every current value in bin 0
    (r,) = monitor.psi_table(ref, cur, ["f1"], alert=0.25)
    eps = monitor.PSI_EPS
    assert r["psi"] == pytest.approx((1 - 0.5) * math.log(1 / 0.5) + (eps - 0.5) * math.log(eps / 0.5))
    assert r["alert"] is True
    # no current value at all: not computable, no alert
    (r,) = monitor.psi_table(ref, pl.DataFrame({"f1": [None]}, schema={"f1": pl.Float64}), ["f1"], alert=0.25)
    assert r == {"feature": "f1", "psi": None, "alert": False}


# coverage -------------------------------------------------------------------------------------------------


def test_universe_count_change_alert():
    d = month_ends(dt.date(2026, 1, 1), 3)
    counts = pl.DataFrame({"date": d, "n": [100, 100, 89]})
    u = monitor.universe_change(counts, d[2], alert=0.10)
    assert u["alert"] is True and u["change"] == pytest.approx(-0.11) and u["prev_n"] == 100
    u = monitor.universe_change(counts, d[1], alert=0.10)   # as_of picks the latest date <= as_of
    assert u["alert"] is False and u["change"] == 0.0
    u = monitor.universe_change(counts.with_columns(pl.Series("n", [100, 100, 110])), d[2], alert=0.10)
    assert u["alert"] is False   # exactly 10% is not "> 10%"
    assert monitor.universe_change(counts.head(1), d[2], alert=0.10)["status"] == "not_measurable"


def test_nonnull_rate_change_alert_vs_trailing_mean():
    d = month_ends(dt.date(2026, 1, 1), 14)
    rows = []
    for k, day in enumerate(d):
        for i in range(20):
            last = k == len(d) - 1
            rows.append({"date": day, "security_id": i,
                         "f1": None if (last and i < 3) else 1.0,        # 100% -> 85%: -15 points
                         "f2": None if (i < 2 or (last and i < 3)) else 1.0})  # 90% -> 85%: -5 points
    raw = pl.DataFrame(rows, schema={"date": pl.Date, "security_id": pl.Int64, "f1": pl.Float64, "f2": pl.Float64})
    out = {r["feature"]: r for r in monitor.nonnull_drift(raw, FEATURES, d[-1], trailing=12, alert=0.10)}
    assert out["f1"]["rate"] == pytest.approx(0.85) and out["f1"]["trailing_mean"] == pytest.approx(1.0)
    assert out["f1"]["alert"] is True
    assert out["f2"]["change"] == pytest.approx(-0.05) and out["f2"]["alert"] is False
    assert monitor.nonnull_drift(raw, FEATURES, d[0], trailing=12, alert=0.10) == []


def test_run_reports_psi_universe_and_nonnull_alerts_on_raw_values(cfg):
    store = Store(cfg.data_dir)
    live = month_ends(dt.date(2026, 1, 1), 3)
    dev = month_ends(dt.date(2021, 1, 1), 10)
    rows = []
    for d in dev + live:
        for s in SIDS:
            if d == live[-1] and s > 13:
                continue                                    # universe 15 -> 13: -13%
            f1 = float(s) + (100.0 if d == live[-1] else 0.0)   # shifted far beyond the reference
            f2 = None if (d == live[-1] and s <= 3) else float(s % 3)  # 100% -> 77% non-null
            rows.append({"date": d, "security_id": s, "f1": f1, "f2": f2, "in_universe": True})
    df = pl.DataFrame(rows, schema_overrides={"f2": pl.Float64})
    base_tables(store, dev + live, features_raw=df.drop("in_universe"))
    store.write("universe", df.select("date", "security_id", "in_universe"))
    store.write("labels", label_rows(live, {d: RANK for d in live}))
    (store.root / "models" / "final").mkdir(parents=True)

    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=live[-1])
    psi = {r["feature"]: r for r in rep.psi}
    assert psi["f1"]["alert"] is True and psi["f1"]["psi"] > 5
    assert psi["f2"]["psi"] < 0.05       # about the same values where present: nulls are a coverage question
    names = {a["name"] for a in rep.alerts}
    assert {"psi_f1", "universe_count", "nonnull_f2"} <= names and "nonnull_f1" not in names
    assert rep.coverage["universe"]["n"] == 13 and rep.coverage["status"] == "alert"
    # the dev-period reference was cached next to the final models
    cached = pl.read_parquet(store.root / "models" / "final" / monitor.PSI_REFERENCE_FILE)
    assert set(cached["feature"].unique()) == set(FEATURES)


# live IC ------------------------------------------------------------------------------------------------


def test_live_ic_uses_only_matured_labels_and_official_rows(cfg):
    store = Store(cfg.data_dir)
    dates = month_ends(dt.date(2026, 1, 1), 8)            # Jan .. Aug 2026 (live period)
    held = dt.date(2025, 6, 30)                            # a holdout-period month
    as_of = dt.date(2026, 8, 31)                           # 3m labels matured for Jan .. May only
    up, down = np.array(SIDS) * 0.01, -np.array(SIDS) * 0.01
    excess = {d: (up if d <= dt.date(2026, 4, 30) else down) for d in dates} | {held: up}
    periods = {d: "live" for d in dates} | {held: "holdout"}
    store.write("labels", label_rows([held, *dates], excess, period=periods))
    base_tables(store, [held, *dates])
    for d in [held, *dates]:
        log_prediction(store, d, RANK)
    # archived but not official: a re-run and a backfill with reversed ranks must be ignored
    log_prediction(store, dates[0], RANK[::-1], official=False, rerun=True, stamp="20260201T000000Z")
    log_prediction(store, dates[1], RANK[::-1], official=False, backfill=True, stamp="20260401T000000Z")

    preds = monitor.official_predictions(store, as_of)
    assert preds.height == 9 * N and preds.unique(["date", "security_id"]).height == preds.height
    # the holdout month feeds no statistic (labels or TP/SL outcomes) before the holdout evaluation
    assert held not in monitor.readable_predictions(store, cfg, as_of)["date"].to_list()

    m = mcfg(rolling_months=6)
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=as_of)
    ic3 = rep.live_ic["3m"]
    # Jan-Apr IC +1, May IC -1; Jun-Aug (IC -1) have not matured; the holdout month stays locked
    assert ic3["status"] == "not_measurable" and ic3["n_months"] == 5 and ic3["mean"] is None
    assert "needs 1 more month" in ic3["detail"] and "+0.6000" in ic3["detail"]

    # after the one-time holdout evaluation its month becomes readable
    monitor.holdout_result_path(store).parent.mkdir(parents=True)
    monitor.holdout_result_path(store).write_text("{}")
    assert monitor.readable_predictions(store, cfg, as_of).height == 9 * N
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=as_of)
    ic3 = rep.live_ic["3m"]
    assert ic3["status"] == "ok" and ic3["n_months"] == 6
    assert ic3["mean"] == pytest.approx((5 * 1.0 - 1.0) / 6)
    # 6m labels (182 days): only Jan and Feb 2026 (and the holdout month) have matured
    assert rep.live_ic["6m"]["n_months"] == 3 and rep.live_ic["6m"]["status"] == "not_measurable"

    # direct: a label ending after as_of is ignored row by row
    lab = monitor.matured_labels(store, preds.select("date", "security_id"), as_of, ["excess_3m"])
    assert lab.filter(pl.col("date") == dt.date(2026, 6, 30))["excess_3m"].null_count() == N
    assert lab.filter(pl.col("date") == dt.date(2026, 5, 29))["excess_3m"].null_count() == 0


def test_live_ic_function_by_hand():
    d = month_ends(dt.date(2026, 1, 1), 3)
    preds = pl.concat([pred_frame(x, RANK) for x in d])
    lab = label_rows(d, {d[0]: np.array(SIDS) * 1.0, d[1]: -np.array(SIDS) * 1.0, d[2]: np.array(SIDS) * 1.0})
    sec, ics = monitor.live_ic(preds, lab, as_of=d[2] + dt.timedelta(days=200), horizon="3m", rolling_months=3, lags=0)
    assert ics["ic"].to_list() == pytest.approx([1.0, -1.0, 1.0])
    a = np.array([1.0, -1.0, 1.0])
    se = math.sqrt(((a - a.mean()) ** 2).mean() / 3)
    assert sec["mean"] == pytest.approx(1 / 3) and sec["tstat"] == pytest.approx((1 / 3) / se)
    assert sec["status"] == "ok"


# kill switch ----------------------------------------------------------------------------------------------


def _kill_store(cfg, n_months: int, sign: float = -1.0, *, signs=None, models=None):
    """`signs[k]` / `models[k]`: the label sign and the logged active model of month k (default: `sign`,
    "ensemble")."""
    store = Store(cfg.data_dir)
    dates = month_ends(dt.date(2026, 1, 1), n_months)
    ex = {}
    for k, d in enumerate(dates):
        x = (sign if signs is None else signs[k]) * np.array(SIDS, dtype=float)
        if k % 2:
            x[[0, 1]] = x[[1, 0]]                          # IC just short of +/-1 on odd months
        ex[d] = x
    store.write("labels", label_rows(dates, ex))
    base_tables(store, dates)
    for k, d in enumerate(dates):
        log_prediction(store, d, RANK, model="ensemble" if models is None else models[k])
    return store, dates


def test_kill_switch_triggers_writes_b2_and_never_flips_back(cfg):
    store, dates = _kill_store(cfg, 13)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1)))
    as_of = dt.date(2027, 6, 30)
    m = mcfg()
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=as_of)
    ic3 = rep.live_ic["3m"]
    assert ic3["n_months"] == 12 and ic3["mean"] < -0.9 and ic3["tstat"] < -2
    assert rep.kill_switch["triggered"] is True and rep.kill_switch["action"] == "switched"
    assert rep.alerts[0]["severity"] == "critical" and rep.alerts[0]["name"] == "kill_switch"
    dep = read_deployment(store)
    assert (dep.active, dep.decided_by, dep.decided_at) == ("b2", "kill_switch", as_of)
    assert rep.active_model == "b2" and len(read_history(store)) == 2

    js = json.loads(rep.paths["json"].read_text())
    assert set(js) == SCHEMA_KEYS and js["active_model"] == "b2" and js["kill_switch"]["triggered"] is True
    assert set(js["live_ic"]) == {"3m", "6m"}
    assert set(js["live_ic"]["3m"]) == {"mean", "tstat", "n_months", "status", "detail"}
    assert all(set(a) == {"severity", "name", "detail"} for a in js["alerts"])
    assert rep.paths["md"].read_text().startswith(f"# Live monitoring as of {as_of}")

    # still negative: already b2, nothing more is written (the old ensemble months predate the switch)
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=as_of)
    assert len(read_history(store)) == 2 and rep.kill_switch["action"] == "none"
    # skill recovers: the monitor never switches b2 back to the ensemble
    store.write("labels", label_rows(dates, {d: np.array(SIDS, dtype=float) for d in dates}))
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=as_of)
    assert rep.kill_switch["triggered"] is False and rep.live_ic["3m"]["mean"] == pytest.approx(1.0)
    assert read_deployment(store).active == "b2" and len(read_history(store)) == 2


def test_kill_switch_keeps_the_run_id_of_the_decision_it_replaces(cfg):
    store, _ = _kill_store(cfg, 13)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1), "c0", "final-h"))
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=dt.date(2027, 6, 30))
    assert rep.kill_switch["action"] == "switched"
    dep = read_deployment(store)
    # still bound to the run the holdout evaluated: a kill switch cannot launder a later refit
    assert (dep.active, dep.decided_by, dep.run_id) == ("b2", "kill_switch", "final-h")


def test_kill_switch_needs_twelve_matured_months(cfg):
    store, dates = _kill_store(cfg, 11)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1)))
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=dt.date(2027, 6, 30))
    assert rep.live_ic["3m"]["n_months"] == 11 and rep.live_ic["3m"]["status"] == "not_measurable"
    assert rep.kill_switch["triggered"] is False
    assert "not yet measurable (needs 1 more month)" in rep.kill_switch["detail"]
    assert read_deployment(store).active == "ensemble" and len(read_history(store)) == 1


def test_kill_switch_decision_rule():
    p = mcfg().monitor
    base = {"n_months": 12, "status": "ok", "detail": ""}
    assert monitor.kill_switch_decision(base | {"mean": -0.02, "tstat": -2.5}, p)[0] is True
    assert monitor.kill_switch_decision(base | {"mean": -0.02, "tstat": -1.9}, p)[0] is False
    assert monitor.kill_switch_decision(base | {"mean": 0.01, "tstat": -2.5}, p)[0] is False
    assert monitor.kill_switch_decision(base | {"mean": -0.02, "tstat": -math.inf}, p)[0] is True
    trig, why = monitor.kill_switch_decision({"n_months": 4, "mean": None, "tstat": None}, p)
    assert trig is False and "needs 8 more months" in why


def test_kill_switch_ignores_b2_logged_ranks(cfg):
    # 13 months logged while b2 was active, b2 ranks anti-correlated with the outcome; then the
    # deployment says ensemble: no ensemble prediction was ever measured, so nothing may trigger
    store, dates = _kill_store(cfg, 13, models=["b2"] * 13)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1)))
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=dt.date(2027, 6, 30))
    # the live IC section still describes the logged active rank (b2 here)
    assert rep.live_ic["3m"]["n_months"] == 12 and rep.live_ic["3m"]["mean"] < -0.9
    assert rep.kill_switch["triggered"] is False and rep.kill_switch["action"] == "none"
    assert "not yet measurable (needs 12 more months)" in rep.kill_switch["detail"]
    assert "ensemble" in rep.kill_switch["detail"]
    assert read_deployment(store).active == "ensemble" and len(read_history(store)) == 1
    assert all(a["name"] != "kill_switch" for a in rep.alerts)


def test_kill_switch_counts_only_ensemble_months_of_a_mixed_log(cfg):
    # months 0-5 logged under b2, months 6-12 under the ensemble; all anti-correlated
    models = ["b2"] * 6 + ["ensemble"] * 7
    store, dates = _kill_store(cfg, 13, models=models)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1)))
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=dt.date(2027, 6, 30))
    assert rep.live_ic["3m"]["n_months"] == 12 and rep.live_ic["3m"]["status"] == "alert"
    assert "b2 5" in rep.live_ic["3m"]["detail"] and "ensemble 7" in rep.live_ic["3m"]["detail"]
    # 7 matured ensemble months of 12 needed
    assert rep.kill_switch["triggered"] is False
    assert "not yet measurable (needs 5 more months)" in rep.kill_switch["detail"]
    assert read_deployment(store).active == "ensemble"


def test_kill_switch_does_not_retrigger_on_the_months_that_fired_it(cfg):
    store, dates = _kill_store(cfg, 13)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1)))
    as_of = dt.date(2027, 6, 30)
    assert monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=as_of).kill_switch["action"] == "switched"
    # a human investigates and switches the ensemble back on
    write_deployment(store, Deployment("ensemble", "holdout", "human re-enable after investigating",
                                       dt.date(2027, 7, 6)))
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=as_of)
    assert rep.kill_switch["triggered"] is False and "needs 12 more months" in rep.kill_switch["detail"]
    assert read_deployment(store).active == "ensemble" and len(read_history(store)) == 3


def test_backdated_monitor_run_does_not_change_the_deployment(cfg):
    # 13 bad months then 17 good ones, all official; the ensemble is deployed
    signs = [-1.0] * 13 + [1.0] * 17
    store, dates = _kill_store(cfg, 30, signs=signs)
    write_deployment(store, Deployment("ensemble", "holdout", "test", dt.date(2025, 12, 1)))
    m = mcfg()
    # as of dates[15] the matured 3m window is months 1..12 (all bad): the rule fires, but a newer official
    # month (dates[29]) exists, so the window is historical and nothing is written
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=dates[15])
    assert rep.kill_switch["triggered"] is True and rep.kill_switch["action"] == "historical_no_action"
    assert f"latest official {dates[29]}" in rep.kill_switch["detail"]
    assert read_deployment(store).active == "ensemble" and len(read_history(store)) == 1
    assert rep.active_model == "ensemble"
    ks = [a for a in rep.alerts if a["name"].startswith("kill_switch")]
    assert [a["severity"] for a in ks] == ["warning"]
    js = json.loads(rep.paths["json"].read_text())
    assert js["kill_switch"]["action"] == "historical_no_action" and js["active_model"] == "ensemble"
    assert "no action" in rep.paths["md"].read_text()
    # as of the latest data the window is good: no trigger
    rep = monitor.run(store, cfg, m, FakeCatalog(), as_of=dates[29] + dt.timedelta(days=120))
    assert rep.kill_switch["triggered"] is False and read_deployment(store).active == "ensemble"


# not measurable ----------------------------------------------------------------------------------------------


def test_not_measurable_messages_without_history(cfg):
    store = Store(cfg.data_dir)
    dates = month_ends(dt.date(2026, 1, 1), 2)
    store.write("labels", label_rows(dates, {d: np.array(SIDS, dtype=float) for d in dates}))
    base_tables(store, dates)
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=dates[-1])   # nothing logged yet
    for h in ("3m", "6m"):
        s = rep.live_ic[h]
        assert s == {"mean": None, "tstat": None, "n_months": 0, "status": "not_measurable",
                     "detail": "not yet measurable (needs 12 more months); 0 matured months so far"}
    assert rep.calibration["status"] == "not_measurable" and "needs 12 more months" in rep.calibration["detail"]
    assert rep.tpsl["drift"]["status"] == "not_measurable" and "needs 12 more months" in rep.tpsl["drift"]["detail"]
    assert rep.tpsl["stop_cluster"]["status"] == "not_measurable"
    assert rep.kill_switch["triggered"] is False and rep.kill_switch["action"] == "none"
    assert rep.kill_switch["detail"].startswith("kill switch not yet measurable (needs 12 more months)")
    assert rep.alerts == [] and rep.active_model == "none"

    # two official months whose 3m labels have matured: "needs 10 more months"
    for d in dates:
        log_prediction(store, d, RANK)
    rep = monitor.run(store, cfg, mcfg(), FakeCatalog(), as_of=dt.date(2026, 6, 30))
    assert rep.live_ic["3m"]["detail"].startswith("not yet measurable (needs 10 more months); 2 matured months")
    assert rep.tpsl["status"] == "not_applicable"   # hold rule logged: no levels


# the prediction log ---------------------------------------------------------------------------------------


def test_tampered_prediction_file_is_refused(cfg):
    store = Store(cfg.data_dir)
    d = month_ends(dt.date(2026, 1, 1), 1)[0]
    row = log_prediction(store, d, RANK)
    path = store.root / row["path"]
    assert monitor.official_predictions(store, d).height == N
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(monitor.PredictionLogError, match="sha256"):
        monitor.official_predictions(store, d)


# TP/SL -----------------------------------------------------------------------------------------------------


def test_barrier_outcomes_and_tpsl_drift_by_hand():
    cal = pl.Series("date", pl.date_range(dt.date(2026, 1, 1), dt.date(2026, 1, 20), "1d", eager=True)).filter(
        pl.Series(pl.date_range(dt.date(2026, 1, 1), dt.date(2026, 1, 20), "1d", eager=True)).dt.weekday() <= 5)
    days = cal.to_list()                                   # 14 weekdays; horizon 5
    e = days[0]
    paths = {1: [100, 101, 112, 90, 90, 90], 2: [100, 99, 84, 120, 120, 120], 3: [100, 100, 100, 100, 100, 100]}
    prices = pl.DataFrame([{"security_id": s, "date": days[i], "open": float(p), "close": float(p),
                            "adj_close": float(p)} for s, px in paths.items() for i, p in enumerate(px)]
                          + [{"security_id": 3, "date": d, "open": 100.0, "close": 100.0, "adj_close": 100.0}
                             for d in days[6:]])
    pos = pl.DataFrame({"security_id": [1, 2, 3, 3], "date": [e, e, e, days[10]],
                        "tp_level": [0.10] * 4, "sl_level": [-0.15] * 4})
    delist = pl.DataFrame(schema={"security_id": pl.Int64, "date": pl.Date, "delist_return": pl.Float64})
    out = monitor.barrier_outcomes(pos, prices, delist, cal, horizon=5, stale_days=None).sort("security_id", "date")
    r = out.rows(named=True)
    assert (r[0]["outcome"], r[0]["exit_date"]) == ("tp", days[2])     # 112 >= 110 first
    assert (r[1]["outcome"], r[1]["exit_date"]) == ("sl", days[2])     # 84 <= 85 first
    assert (r[2]["outcome"], r[2]["exit_date"], r[2]["matured"]) == ("time", days[5], True)
    assert r[3]["outcome"] is None and r[3]["matured"] is False         # window still open on the last day

    preds = pl.DataFrame({"date": [e] * 3, "security_id": [1, 2, 3], "p_tp": [0.5] * 3, "p_sl": [0.1] * 3})
    d = monitor.tpsl_drift(preds, out, rolling_months=1, alert=0.10)
    assert d["realized_tp"] == pytest.approx(1 / 3) and d["realized_sl"] == pytest.approx(1 / 3)
    assert d["alert"] is True                                            # tp -16.7, sl +23.3 points


def test_stop_cluster_by_hand():
    as_of = dt.date(2026, 12, 31)
    rows = []
    for k in range(13):                                    # one cohort of 100 positions per month
        start = monitor.add_months(as_of, -12 + k)
        hits = 10 if k == 12 else 2                        # 10% stopped in the as_of month, 2% before
        for i in range(100):
            sl = i < hits
            rows.append({"security_id": k * 1000 + i, "date": start, "outcome": "sl" if sl else None,
                         "exit_date": start + dt.timedelta(days=3) if sl else None,
                         "window_end": start + dt.timedelta(days=25), "matured": True})
    out = pl.DataFrame(rows, schema_overrides={"outcome": pl.String, "exit_date": pl.Date, "window_end": pl.Date})
    c = monitor.stop_cluster(out, as_of, trailing=12, multiple=3.0)
    assert c["share"] == pytest.approx(0.10) and c["trailing_mean"] == pytest.approx(0.02)
    assert c["alert"] is True and c["status"] == "alert"
    assert monitor.stop_cluster(out, as_of, trailing=12, multiple=6.0)["alert"] is False
    short = monitor.stop_cluster(out.filter(pl.col("date") >= dt.date(2026, 6, 1)), as_of, trailing=12, multiple=3.0)
    assert short["status"] == "not_measurable" and "needs 6 more months" in short["detail"]


def test_kill_switch_state_names_the_action_for_report_and_cli():
    def ks(triggered, action=None):
        return {"triggered": triggered, "detail": "", **({"action": action} if action else {})}

    assert monitor.kill_switch_state(ks(True, "switched")) == "TRIGGERED, switched to b2"
    assert monitor.kill_switch_state(ks(True, "historical_no_action")).startswith("would trigger")
    assert monitor.kill_switch_state(ks(True, "no_change")).startswith("TRIGGERED (already not the ensemble")
    assert monitor.kill_switch_state(ks(False, "none")) == "not triggered"
    assert monitor.kill_switch_state(ks(True)) == "TRIGGERED"   # a report written before `action` existed


def test_stop_cluster_alerts_after_a_quiet_year():
    as_of = dt.date(2026, 12, 31)

    def cohorts(hits_now):
        rows = []
        for k in range(13):                                # 100 positions per month, no stop hit for 12 months
            start = monitor.add_months(as_of, -12 + k)
            for i in range(100):
                sl = k == 12 and i < hits_now
                rows.append({"security_id": k * 1000 + i, "date": start, "outcome": "sl" if sl else None,
                             "exit_date": start + dt.timedelta(days=3) if sl else None,
                             "window_end": start + dt.timedelta(days=25), "matured": True})
        return pl.DataFrame(rows, schema_overrides={"outcome": pl.String, "exit_date": pl.Date, "window_end": pl.Date})

    # 60 of 100 stopped in the as_of month after a 0% trailing mean: 0.6 > 3 x 0.0
    c = monitor.stop_cluster(cohorts(60), as_of, trailing=12, multiple=3.0)
    assert c["share"] == pytest.approx(0.60) and c["trailing_mean"] == 0.0
    assert c["alert"] is True and c["status"] == "alert"
    # no stop hit at all: 0 is not > 0
    c = monitor.stop_cluster(cohorts(0), as_of, trailing=12, multiple=3.0)
    assert c["share"] == 0.0 and c["alert"] is False and c["status"] == "ok"


# TP/SL through monitor.run: logged levels, prices, a delisting, the 12m horizon and as_of cut-offs ---------


TPSL_AS_OF = dt.date(2027, 2, 17)        # Wednesday; the 12m windows of Jan and Feb 2026 have matured


def _tpsl_store(cfg):
    """13 official monthly cohorts (Jan 2026 .. Jan 2027) of the 15 stocks with tp +20% / sl -15%; daily
    prices 100 except:
      s1  130 from 2026-02-16 (Jan cohort: TP)      s2  80 from 2026-02-16 (Jan cohort: SL)
      s3  last price 2026-03-13, delisted (bankruptcy, -30% on 2026-03-16); logged in Jan and Feb 2026 only
      s4  70 from 2027-02-10 (as_of month)          s5  70 from 2027-02-22 (after as_of: never counted)
      s6  80 from 2027-01-11 (the month before)
    On the benchmark calendar (weekdays) the 252-day windows of the Jan / Feb / Mar 2026 cohorts end on
    2027-01-19 / 2027-02-16 / 2027-03-18."""
    store = Store(cfg.data_dir)
    dates = month_ends(dt.date(2026, 1, 1), 13)
    store.write("labels", label_rows(dates, {d: RANK for d in dates}))
    base_tables(store, dates)
    days = pl.date_range(dt.date(2026, 1, 1), dt.date(2027, 3, 31), "1d", eager=True)
    days = days.filter(days.dt.weekday() <= 5).to_list()
    moves = {1: (dt.date(2026, 2, 16), 130.0), 2: (dt.date(2026, 2, 16), 80.0), 4: (dt.date(2027, 2, 10), 70.0),
             5: (dt.date(2027, 2, 22), 70.0), 6: (dt.date(2027, 1, 11), 80.0)}
    rows = []
    for s in SIDS:
        for d in days:
            if s == 3 and d > dt.date(2026, 3, 13):
                break
            px = moves[s][1] if s in moves and d >= moves[s][0] else 100.0
            rows.append({"security_id": s, "date": d, "open": px, "close": px, "adj_close": px})
    store.write("prices_daily", pl.DataFrame(rows))
    store.write("securities", pl.DataFrame({
        "security_id": SIDS, "ticker": [f"S{s}" for s in SIDS],
        "delisted_date": [dt.date(2026, 3, 13) if s == 3 else None for s in SIDS],
        "delist_reason": ["bankruptcyliquidation" if s == 3 else None for s in SIDS],
    }, schema_overrides={"delisted_date": pl.Date, "delist_reason": pl.String}))
    for d in dates:
        log_prediction(store, d, RANK, levels=True, drop=(3,) if d > dt.date(2026, 3, 13) else ())
    return store, dates


def test_tpsl_drift_and_stop_cluster_through_run_on_logged_levels(cfg):
    store, dates = _tpsl_store(cfg)
    assert cfg.labels.horizons[cfg.labels.barriers.horizon] == 252
    rep = monitor.run(store, cfg, mcfg(rolling_months=2, stop_cluster_multiple=2.0), FakeCatalog(), as_of=TPSL_AS_OF)
    drift, cluster = rep.tpsl["drift"], rep.tpsl["stop_cluster"]
    # drift: the two matured prediction months (Jan, Feb 2026), 15 positions each
    #   Jan: s1 TP; s2 SL; s3 SL (delisting -30%); s6 SL (2027-01-11, before the window end 2027-01-19); 11 time
    #   Feb: s3 SL (delisting); s4 SL (2027-02-10, before the window end 2027-02-16); s6 SL; 12 time
    #   (s1 and s2 enter Feb at 130 / 80 and never move again)
    assert drift["status"] == "alert" and drift["n_months"] == 2 and drift["n_rows"] == 30
    assert drift["realized_tp"] == pytest.approx(1 / 30) and drift["realized_sl"] == pytest.approx(6 / 30)
    assert drift["predicted_tp"] == pytest.approx(0.3) and drift["predicted_sl"] == pytest.approx(0.3)
    # stop cluster, months Dec 2026, Jan 2027 (trailing) and Feb 2027 (as_of):
    #   Dec: open = Jan cohort 12 (s1, s2, s3 closed in 2026) + Feb 14 (s3 closed) + Mar..Dec 10 x 14 = 166; 0 hits
    #   Jan: 166 + the Jan 2027 cohort's 14 = 180 open; s6 stops 12 cohorts (Jan .. Dec 2026) -> 12 / 180
    #   Feb: Jan 2026 cohort all closed (window end 2027-01-19); Feb 2026 13 (s3, s6 closed); Mar..Dec 10 x 13
    #        (s6 closed); Jan 2027 14 -> 157 open; s4 stops 12 cohorts (Feb 2026 .. Jan 2027); s5's drop on
    #        2027-02-22 is after as_of and not counted -> 12 / 157
    assert cluster["share"] == pytest.approx(12 / 157)
    assert cluster["trailing_mean"] == pytest.approx((0.0 + 12 / 180) / 2)
    assert cluster["status"] == "alert" and "12 of 157 open positions" in cluster["detail"]   # 0.0764 > 2 x 0.0333
    assert rep.tpsl["status"] == "alert"
    assert {"tpsl_drift", "tpsl_stop_cluster"} <= {a["name"] for a in rep.alerts}
    js = json.loads(rep.paths["json"].read_text())
    assert js["tpsl"]["stop_cluster"]["share"] == pytest.approx(12 / 157)

    # one day before s4's drop: the as_of month has no stop yet; the Feb 2026 window has not ended
    early = dt.date(2027, 2, 9)
    rep = monitor.run(store, cfg, mcfg(rolling_months=2, stop_cluster_multiple=2.0), FakeCatalog(), as_of=early)
    assert rep.tpsl["drift"]["status"] == "not_measurable" and rep.tpsl["drift"]["n_months"] == 1
    assert rep.tpsl["stop_cluster"]["share"] == 0.0 and rep.tpsl["stop_cluster"]["alert"] is False


def test_delisting_counts_only_once_its_return_date_is_within_as_of(cfg):
    store, _ = _tpsl_store(cfg)
    m = mcfg(rolling_months=2, stop_cluster_multiple=2.0)
    # months Jan, Feb (trailing) and Mar 2026; official cohorts by then: Jan and Feb 2026 (15 positions each)
    #   Jan: 15 open, 0 hits; Feb: 30 open, s2's Jan stop (2026-02-16) -> 1 / 30
    #   Mar: Jan cohort 13 open (s1, s2 closed in Feb) + Feb 15 = 28; s3's delisting return is dated
    #        2026-03-16 (the trading day after its last price 2026-03-13)
    on_last_price = monitor.run(store, cfg, m, FakeCatalog(), as_of=dt.date(2026, 3, 13)).tpsl["stop_cluster"]
    assert on_last_price["share"] == 0.0 and on_last_price["trailing_mean"] == pytest.approx(1 / 60)
    assert on_last_price["alert"] is False
    delisted = monitor.run(store, cfg, m, FakeCatalog(), as_of=dt.date(2026, 3, 16)).tpsl["stop_cluster"]
    assert delisted["share"] == pytest.approx(2 / 28) and "2 of 28 open positions" in delisted["detail"]
    assert delisted["alert"] is True                                     # 0.071 > 2 x 0.0167

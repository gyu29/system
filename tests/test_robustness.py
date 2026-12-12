"""Phase 7 robustness tests (plan 7, DESIGN_710 B) on tiny hand-built frames with hand-computed answers."""

import dataclasses
import datetime as dt
import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import business_days

from ltforecast import robustness as R
from ltforecast.config import BarrierRules
from ltforecast.exits import Paths
from ltforecast.modelconfig import RobustnessParams, ValidationRules, load_model_config
from ltforecast.store import Store
from ltforecast.validation.experiments import read_runs, trial_count
from ltforecast.validation.splitter import walk_forward_folds

d = dt.date
P = RobustnessParams()
GRID = BarrierRules(horizon="12m", k_tp=(0.75, 1.0, 1.5, 2.0, None), k_sl=(0.5, 0.75, 1.0, 1.5, None),
                    tp_bounds=(0.10, 1.00), sl_bounds=(0.08, 0.40), sigma_window=252, sigma_min_obs=126)


def months(y0: int, y1: int) -> list[dt.date]:
    return [d(y, m, 28) for y in range(y0, y1 + 1) for m in range(1, 13)]


def ic_frame(ic_of_date, dates, n=10) -> pl.DataFrame:
    """n names per date, target = rank (0.05 .. 0.95); pred = +target (IC 1), -target (IC -1) or 0 (IC 0)."""
    rows = []
    for day in dates:
        kind = ic_of_date(day)
        for i in range(n):
            t = (i + 0.5) / n
            rows.append({"date": day, "security_id": i, "target": t, "pred": {1: t, -1: -t, 0: 0.0}[kind]})
    return pl.DataFrame(rows)


# 1. sub-periods -------------------------------------------------------------------------------------


def test_sub_periods_pass_when_every_period_positive():
    ev = ic_frame(lambda day: 1, months(2010, 2012))
    p = dataclasses.replace(P, sub_periods=((2010, 2011), (2012, 2012)))
    r = R.sub_periods(ev, p)
    assert r.status == "pass"
    rows = {x["period"]: x for x in r.numbers["periods"]}
    assert rows["2010-2011"]["mean_ic"] == pytest.approx(1.0) and rows["2010-2011"]["n_months"] == 24
    assert rows["2012-2012"]["mean_ic_without"] == pytest.approx(1.0)
    assert rows["2008-2009"]["covered"] is False and rows["2008-2009"]["kind"] == "optional"
    assert "2008-2009" in r.detail


def test_sub_periods_drop_one_rule_by_hand():
    """2010: IC +1 every month; 2011: +1 in 2 months, 0 in 10 (mean 1/6); 2012 (in no period): -1.
    Every period is positive, but overall without 2010 = (2 - 12) / 24 < 0 and without 2011 = 0."""
    def kind(day):
        if day.year == 2010:
            return 1
        if day.year == 2011:
            return 1 if day.month <= 2 else 0
        return -1

    ev = ic_frame(kind, months(2010, 2012))
    p = dataclasses.replace(P, sub_periods=((2010, 2010), (2011, 2011)))
    r = R.sub_periods(ev, p)
    rows = {x["period"]: x for x in r.numbers["periods"]}
    assert rows["2010-2010"]["mean_ic"] == pytest.approx(1.0)
    assert rows["2011-2011"]["mean_ic"] == pytest.approx(1 / 6)
    assert rows["2010-2010"]["mean_ic_without"] == pytest.approx(-10 / 24)
    assert rows["2011-2011"]["mean_ic_without"] == pytest.approx(0.0, abs=1e-12)
    assert r.numbers["overall_mean_ic"] == pytest.approx(2 / 36)
    assert r.status == "fail" and "without 2010-2010, 2011-2011" in r.detail


def test_sub_periods_negative_period_fails_and_missing_required_is_not_run():
    ev = ic_frame(lambda day: -1 if day.year == 2012 else 1, months(2010, 2012))
    r = R.sub_periods(ev, dataclasses.replace(P, sub_periods=((2010, 2011), (2012, 2012))))
    assert r.status == "fail" and "IC <= 0 in 2012-2012" in r.detail
    ev = ic_frame(lambda day: 1, months(2010, 2012))
    r = R.sub_periods(ev, dataclasses.replace(P, sub_periods=((2010, 2010), (2013, 2013))))
    assert r.status == "not_run" and "2013-2013" in r.detail
    # the plan's default periods on 2010-2012 data: 2015-19 and 2020-21 uncovered
    assert R.sub_periods(ev, P).status == "not_run"
    assert R.sub_periods(ev.head(0), P).status == "not_run"


# 2. size terciles -----------------------------------------------------------------------------------


def size_frame(large_sign: int) -> pl.DataFrame:
    """30 names x 2 dates, log_mcap = 1..30. Large (21-30): pred = large_sign * target; mid: -target;
    small: constant pred (IC 0)."""
    rows = []
    rng = np.random.default_rng(3)
    for day in (d(2010, 1, 29), d(2010, 2, 26)):
        target = rng.permutation(30) / 30
        for i in range(30):
            t = float(target[i])
            pred = large_sign * t if i >= 20 else (-t if i >= 10 else 0.0)
            rows.append({"date": day, "security_id": i, "log_mcap": float(i + 1), "target": t, "pred": pred})
    return pl.DataFrame(rows)


def test_size_terciles_by_hand():
    r = R.size_terciles(size_frame(1))
    ic = {x["size_tercile"]: x["mean_ic"] for x in r.numbers["terciles"]}
    assert [x["size_tercile"] for x in r.numbers["terciles"]] == ["small", "mid", "large"]
    assert ic == pytest.approx({"small": 0.0, "mid": -1.0, "large": 1.0})
    assert r.status == "pass"
    assert R.size_terciles(size_frame(-1)).status == "fail"
    assert R.size_terciles(size_frame(1), min_n=11).status == "not_run"  # 10 names per tercile


# 3. sectors -----------------------------------------------------------------------------------------


def sector_frame() -> pl.DataFrame:
    """2 dates x 3 sectors x 2 names; 2 buckets of 3 (preds 4-6 top, 1-3 bottom).
    date 1: top A .30, B .20, C .10; bottom A -.10, B -.05, C .00   -> c = A .40/3, B .25/3, C .10/3
    date 2: top A .10, A .10, B .40; bottom B .00, C .10, C -.20    -> c = A .20/3, B .40/3, C .10/3
    mean: A .6/6, B .65/6, C .2/6; spread 1.45/6; shares .6/1.45, .65/1.45, .2/1.45."""
    rows = [
        (1, "A", 6, .30), (1, "A", 1, -.10), (1, "B", 5, .20), (1, "B", 2, -.05), (1, "C", 4, .10), (1, "C", 3, .00),
        (2, "A", 6, .10), (2, "A", 5, .10), (2, "B", 4, .40), (2, "B", 1, .00), (2, "C", 3, -.20), (2, "C", 2, .10),
    ]
    return pl.DataFrame(
        [{"date": d(2010, k, 28), "security_id": i, "sector": s, "pred": float(p), "excess_12m": r,
          "target": float(p)} for i, (k, s, p, r) in enumerate(rows)])


def test_sector_contributions_two_dates_three_sectors_by_hand():
    tab, spread, n = R.sector_contributions(sector_frame(), n_buckets=2)
    c = dict(zip(tab["sector"], tab["contribution"]))
    sh = dict(zip(tab["sector"], tab["share"]))
    assert n == 2
    assert spread == pytest.approx(1.45 / 6)
    assert c == pytest.approx({"A": .6 / 6, "B": .65 / 6, "C": .2 / 6})
    assert sh == pytest.approx({"A": .6 / 1.45, "B": .65 / 1.45, "C": .2 / 1.45})
    assert sum(sh.values()) == pytest.approx(1.0)
    assert tab["sector"].to_list() == ["B", "A", "C"]  # largest contribution first


def test_sectors_verdict_and_leave_one_out():
    r = R.sectors(sector_frame(), P, n_buckets=2, min_n=2)
    assert r.status == "fail"  # B carries 44.8% > 40%
    assert r.numbers["max_share_sector"] == "B" and r.numbers["max_share"] == pytest.approx(.65 / 1.45)
    loo = {x["sector"]: x for x in r.numbers["leave_one_out_ic"]}
    assert set(loo) == {"A", "B", "C"} and loo["A"]["n_months"] == 2
    assert R.sectors(sector_frame(), dataclasses.replace(P, max_sector_share=0.5), n_buckets=2, min_n=2).status == "pass"
    flipped = sector_frame().with_columns(-pl.col("pred"))
    r = R.sectors(flipped, P, n_buckets=2, min_n=2)
    assert r.status == "fail" and "not positive" in r.detail
    assert R.sectors(sector_frame(), P, n_buckets=10).status == "not_run"  # 6 names < 10 buckets


def test_sector_contributions_null_sector_is_one_bucket():
    ev = sector_frame().with_columns(pl.when(pl.col("sector") == "C").then(None).otherwise(pl.col("sector")).alias("sector"))
    tab, _, _ = R.sector_contributions(ev, n_buckets=2)
    assert R.UNKNOWN_SECTOR in tab["sector"].to_list()
    assert tab["share"].sum() == pytest.approx(1.0)


# 4-5. ablation and permutation (through runner.walk_forward) -----------------------------------------

RULES = ValidationRules(first_test_year=2004, test_months=12, purge_months=1, embargo_months=0,
                        min_train_months=12, inner_valid_months=6)
WF_DATES = months(2001, 2006)
FOLDS = walk_forward_folds(WF_DATES, RULES, WF_DATES[-1])


def wf_frame(b_sign: int = 1, n: int = 12) -> pl.DataFrame:
    """a = target, b = b_sign * target, c = noise. label_end_12m = the next date (purge 1 month); the
    last date has no label."""
    rng = np.random.default_rng(7)
    rows = []
    for i, day in enumerate(WF_DATES):
        last = i + 1 == len(WF_DATES)
        t = (rng.permutation(n) + 0.5) / n
        for s in range(n):
            rows.append({"date": day, "security_id": s, "sector": "X", "a": float(t[s]), "b": float(b_sign * t[s]),
                         "c": float(rng.normal()), "target": None if last else float(t[s]),
                         "label_end_12m": None if last else WF_DATES[i + 1]})
    return pl.DataFrame(rows, schema_overrides={"target": pl.Float64, "label_end_12m": pl.Date})


class First:
    """Stub model: scores by the first of a, b, c it was given; records what it saw."""

    name = "first"
    seen: list = []

    def __init__(self, cols):
        self.cols = list(cols)

    def fit(self, train, valid, *, full=None):
        First.seen.append(("fit", tuple(self.cols), "target" in train.columns))
        return self

    def predict(self, df):
        assert "target" not in df.columns and "label_end_12m" not in df.columns
        for c in ("a", "b", "c"):
            if c in self.cols:
                return df[c].to_numpy()
        return np.zeros(df.height)


FAMILIES = {"fa": ["a"], "fb": ["b"], "fc": ["c"]}


def maker(cols):
    return lambda: First(cols)


def test_ablation_verdict_rule():
    assert R.ablation_verdict(0.04, {"x": 0.02, "y": 0.05}, 0.5) == (True, [])
    assert R.ablation_verdict(0.04, {"x": 0.0199, "y": 0.05}, 0.5) == (False, ["x"])
    assert R.ablation_verdict(0.0, {"x": 0.05}, 0.5) == (False, ["x"])
    assert R.ablation_verdict(0.04, {"x": math.nan}, 0.5) == (False, ["x"])


def test_family_ablation_fail_and_logging(tmp_path):
    """IC_all = 1 (a); without fa the stub uses b = -target (IC -1 < 0.5) -> fail on fa only."""
    First.seen = []
    r = R.family_ablation(wf_frame(-1), FOLDS, RULES, FAMILIES, ["a", "b", "c"], maker, P, exp_dir=tmp_path,
                          log_config={"stub": "first"})
    runs = {x["run"]: x for x in r.numbers["runs"]}
    assert runs["all"]["mean_ic"] == pytest.approx(1.0)
    assert runs["fa"]["mean_ic"] == pytest.approx(-1.0)
    assert runs["fb"]["mean_ic"] == pytest.approx(1.0) and runs["fc"]["mean_ic"] == pytest.approx(1.0)
    assert runs["all"]["n_months"] == 35  # 3 test years, the last date unlabelled
    assert r.status == "fail" and r.numbers["failing_families"] == ["fa"]
    assert {c for _, c, _ in First.seen} == {("a", "b", "c"), ("b", "c"), ("a", "c"), ("a", "b")}
    assert len(First.seen) == 4 * len(FOLDS)
    log = read_runs(tmp_path)
    assert log["name"].to_list() == ["robustness/ablation/all", "robustness/ablation/without_fa",
                                     "robustness/ablation/without_fb", "robustness/ablation/without_fc"]
    assert log["n_trials"].to_list() == [1, 1, 1, 1]
    cfg = json.loads(log["config_json"][1])
    assert cfg["kind"] == "robustness" and cfg["dropped"] == ["a"] and cfg["folds"] == ["2004", "2005", "2006"]
    assert (r.numbers["trials_before"], r.numbers["trials_after"], r.numbers["new_trials"]) == (0, 4, 4)
    # the same configs on the same code: logged again, counted 0
    r2 = R.family_ablation(wf_frame(-1), FOLDS, RULES, FAMILIES, ["a", "b", "c"], maker, P, exp_dir=tmp_path,
                           log_config={"stub": "first"})
    assert r2.numbers["new_trials"] == 0 and trial_count(tmp_path) == 4 and read_runs(tmp_path).height == 8


def test_family_ablation_pass():
    r = R.family_ablation(wf_frame(1), FOLDS, RULES, FAMILIES, ["a", "b", "c"], maker, P)
    assert r.status == "pass" and r.numbers["new_trials"] == 0 and r.numbers["trials_before"] is None
    assert all(x["ratio"] == pytest.approx(1.0) for x in r.numbers["runs"][1:])



def test_family_ablation_report_only_run_never_enters_the_verdict(tmp_path):
    """Dropping `a` as a report-only group collapses the IC (-1), but the judged families still pass."""
    r = R.family_ablation(wf_frame(-1), FOLDS, RULES, {"fc": ["c"]}, ["a", "b", "c"], maker, P,
                          exp_dir=tmp_path, report_only={"sector_relative": ["a", "not_a_column"], "empty": []})
    runs = {x["run"]: x for x in r.numbers["runs"]}
    assert set(runs) == {"all", "fc", "sector_relative"}
    assert runs["sector_relative"]["report_only"] and not runs["fc"]["report_only"]
    assert runs["sector_relative"]["mean_ic"] == pytest.approx(-1.0) and runs["sector_relative"]["dropped"] == 1
    assert r.status == "pass" and r.numbers["failing_families"] == []
    assert "report only, without sector_relative" in r.detail
    assert read_runs(tmp_path)["name"].to_list()[-1] == "robustness/ablation/without_sector_relative"

def test_family_columns_from_catalog():
    from ltforecast.features.catalog import load_catalog

    cat = load_catalog()
    fams = R.family_columns(cat)
    assert fams["value"][:1] == ["book_to_price"] and "book_to_price_sr" in fams["value"] and "has_value" in fams["value"]
    assert "context" in fams and "has_context" not in fams["context"]
    flat = [c for cols in fams.values() for c in cols]
    assert sorted(flat) == sorted(cat.model_columns())  # every model column in exactly one family


def test_shuffle_within_date_keeps_labelled_rows_per_date():
    f = wf_frame()
    s = R.shuffle_within_date(f, 0)
    assert s.select(*R.KEYS).equals(f.select(*R.KEYS))
    assert s["target"].null_count() == f["target"].null_count()
    assert s.filter(pl.col("target").is_null())["date"].unique().to_list() == [WF_DATES[-1]]
    got = s.group_by("date").agg(pl.col("target").sort()).sort("date")
    want = f.group_by("date").agg(pl.col("target").sort()).sort("date")
    assert got.equals(want)
    assert not s["target"].equals(f["target"])
    assert s["a"].equals(f["a"])  # features untouched


def test_permutation_ok_rule():
    assert R.permutation_ok(0.005, 5.0, 0.01, 2.0)
    assert R.permutation_ok(0.05, 1.5, 0.01, 2.0)
    assert not R.permutation_ok(0.05, 2.5, 0.01, 2.0)
    assert not R.permutation_ok(math.nan, math.nan, 0.01, 2.0)


def test_permutation_ic_near_zero(tmp_path):
    """The stub scores by a (= the true target): against the shuffled labels its IC is ~0, against the
    true labels 1 (reported only)."""
    r = R.permutation(wf_frame(), FOLDS, RULES, lambda: First(["a"]), P, exp_dir=tmp_path)
    assert r.status == "pass"
    assert abs(r.numbers["mean_ic"]) < 0.1 and r.numbers["n_months"] == 35
    assert r.numbers["true_label_mean_ic"] == pytest.approx(1.0)
    log = read_runs(tmp_path)
    assert log["name"].to_list() == ["robustness/permutation"] and log["n_trials"].to_list() == [1]
    assert json.loads(log["config_json"][0])["shuffle_seed"] == 0


# 6. feature shift -----------------------------------------------------------------------------------


def shift_frame(leak: bool) -> pl.DataFrame:
    """40 names x 36 dates; target random each month. Leaking pred(t) = target(t+1) + noise (the label of
    the NEXT month); honest pred(t) = target(t) + noise."""
    rng = np.random.default_rng(11)
    dates = months(2010, 2012)
    target = rng.normal(size=(len(dates), 40))
    noise = 0.3 * rng.normal(size=target.shape)
    nxt = np.vstack([target[1:], rng.normal(size=(1, 40))])
    pred = (nxt if leak else target) + noise
    return pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date).gather(np.repeat(np.arange(len(dates)), 40)),
                         "security_id": np.tile(np.arange(40), len(dates)),
                         "target": target.ravel(), "pred": pred.ravel()})


CLEAN = pl.DataFrame({"feature": ["x", "y"], "flagged": [False, False]})


def test_feature_shift_flags_a_leaking_pred():
    r = R.feature_shift(shift_frame(True), CLEAN)
    assert r.status == "fail" and r.numbers["pred"]["flagged"]
    assert r.numbers["pred"]["ic_shifted"] > 0.8 and abs(r.numbers["pred"]["ic"]) < 0.1
    assert r.numbers["thresholds"] == {"lags": 12, "min_n": 10, "min_gain": 0.02, "min_tstat": 3.0}


def test_feature_shift_passes_an_honest_pred():
    r = R.feature_shift(shift_frame(False), CLEAN)
    assert r.status == "pass" and not r.numbers["pred"]["flagged"] and r.numbers["n_features_flagged"] == 0
    bad = CLEAN.with_columns(pl.Series("flagged", [False, True]))
    r = R.feature_shift(shift_frame(False), bad)
    assert r.status == "fail" and r.numbers["features_flagged"] == ["y"]
    r = R.feature_shift(shift_frame(False), None)
    assert r.status == "not_run" and "feature_shift_test.csv" in r.detail
    assert R.feature_shift(shift_frame(True), None).status == "fail"


# 7. alternative benchmarks --------------------------------------------------------------------------


def test_ew_and_sector_neutral_excess_by_hand():
    df = pl.DataFrame({
        "date": [d(2010, 1, 29)] * 5 + [d(2010, 2, 26)] * 2,
        "sector": ["A", "A", "B", None, "A", "A", "A"],
        "fwd_ret_12m": [0.1, 0.3, -0.2, 0.0, None, 0.5, -0.1],
        "excess_12m": [0.1, 0.3, 0.0, -0.2, None, 0.4, 0.2],
    })
    out = df.with_columns(R.ew_excess().alias("ew"), R.sector_neutral_excess(min_names=2).alias("sn"))
    ew1, ew2 = math.log(1.05), math.log(1.2)  # date means of fwd: 0.05 and 0.2
    want_ew = [math.log(1.1) - ew1, math.log(1.3) - ew1, math.log(0.8) - ew1, -ew1, None,
               math.log(1.5) - ew2, math.log(0.9) - ew2]
    got = out["ew"].to_list()
    assert got[4] is None and got[:4] + got[5:] == pytest.approx(want_ew[:4] + want_ew[5:])
    # date 1: A has 2 excesses (mean 0.2); B (1 name) and the null sector use the date mean 0.05
    # date 2: A has 2 (mean 0.3)
    sn = out["sn"].to_list()
    assert sn[4] is None
    assert sn[:4] + sn[5:] == pytest.approx([-0.1, 0.1, -0.05, -0.25, 0.1, -0.1])
    sn3 = df.with_columns(R.sector_neutral_excess(min_names=3).alias("sn"))["sn"].to_list()
    assert sn3[0] == pytest.approx(0.05) and sn3[5] == pytest.approx(0.1)  # every group too small: date means


def bench_frame(pred_kind: str) -> pl.DataFrame:
    """24 dates x 3 sectors x 5 names. excess = sector level (-.25, 0, .25) + deviation (-.0625 .. .0625,
    so sectors do not overlap), exact in binary; fwd = exp(excess) - 1 (bench 0). pred = excess, or the
    sector level only."""
    rows = []
    devs = [-0.0625, -0.03125, 0.0, 0.03125, 0.0625]
    for day in months(2010, 2011):
        for si, lvl in enumerate((-0.25, 0.0, 0.25)):
            for k, dv in enumerate(devs):
                ex = lvl + dv
                rows.append({"date": day, "security_id": si * 5 + k, "sector": "ABC"[si], "excess_12m": ex,
                             "fwd_ret_12m": math.exp(ex) - 1, "pred": ex if pred_kind == "excess" else lvl})
    df = pl.DataFrame(rows)
    return df.with_columns(((pl.col("excess_12m").rank("average") - 0.5) / pl.len()).over("date").alias("target"))


def test_alt_benchmarks_unchanged_verdicts_pass():
    crit = load_model_config().criteria
    r = R.alt_benchmarks(bench_frame("excess"), crit, P, n_deciles=5, min_n=10)
    v = r.numbers["views"]
    assert r.status == "pass", r.detail
    assert v["cap_weighted"]["mean_ic"] == pytest.approx(1.0)
    # EW is a per-date shift: the same rank IC and spread; sector-neutral IC = corr(5s + k, k) = 2 / sqrt(18.667 * 2)
    assert v["equal_weight"]["mean_ic"] == pytest.approx(1.0)
    assert v["equal_weight"]["mean_spread"] == pytest.approx(v["cap_weighted"]["mean_spread"], abs=1e-12)
    assert v["sector_neutral"]["mean_ic"] == pytest.approx(2 / math.sqrt(56 / 3 * 2))
    assert v["sector_neutral"]["mean_spread"] == pytest.approx(0.0625)  # top bucket C devs 3-5 minus bottom A devs 1-3
    assert all(x["criterion_1"] == "pass" and x["criterion_2"] == "pass" for x in v.values())


def test_alt_benchmarks_sector_neutral_flip_fails():
    """pred = sector level only: strong IC vs the cap-weighted excess, none vs the sector-neutral one."""
    r = R.alt_benchmarks(bench_frame("sector"), load_model_config().criteria, P, n_deciles=5, min_n=10)
    v = r.numbers["views"]
    assert v["cap_weighted"]["criterion_1"] == "pass" and v["cap_weighted"]["criterion_2"] == "pass"
    assert v["equal_weight"]["criterion_1"] == "pass" and v["equal_weight"]["criterion_2"] == "pass"
    assert v["sector_neutral"]["mean_ic"] == pytest.approx(0.0, abs=1e-9)
    assert v["sector_neutral"]["criterion_1"] == "fail" and v["sector_neutral"]["criterion_2"] == "fail"
    assert r.status == "fail" and all(c.startswith("sector_neutral") for c in r.numbers["changed"])


# 8. portfolio ---------------------------------------------------------------------------------------


def portfolio_inputs():
    """3 Januaries x 4 stocks, top half (2 names), 20 bps one way.
    y1: top {1, 2}, fwd .10 .20 .00 -.10, bench .05: gross .15, turnover 1,  net .146, ex_cap .096, ew .05 -> .096
    y2: top {1, 3}, fwd .00 .10 .20 .30,  bench .10: gross .10, turnover .5, net .098, ex_cap -.002, ew .15 -> -.052
    y3: top {1, 3}, fwd .05 -.05 .05 .15, bench .00: gross .05, turnover 0,  net .05,  ex_cap .05,  ew .05 -> 0"""
    dates = [d(2010, 1, 29), d(2011, 1, 31), d(2012, 1, 31)]
    score = [[4, 3, 2, 1], [4, 1, 3, 2], [4, 2, 3, 1]]
    fwd = [[.10, .20, .00, -.10], [.00, .10, .20, .30], [.05, -.05, .05, .15]]
    bench = [.05, .10, .00]
    rows = [{"date": day, "security_id": s + 1, "score": float(score[y][s]), "fwd_ret_12m": fwd[y][s],
             "bench_ret_12m": bench[y]} for y, day in enumerate(dates) for s in range(4)]
    df = pl.DataFrame(rows)
    return df.select("date", "security_id", "score"), df.select("date", "security_id", "fwd_ret_12m", "bench_ret_12m")


def test_annual_portfolios_by_hand():
    scores, labels = portfolio_inputs()
    t = R.annual_portfolios(scores, labels, top_fraction=0.5, cost=0.002)
    assert t["cohort"].to_list() == [1, 1, 1] and t["n_names"].to_list() == [2, 2, 2]
    assert t["gross"].to_list() == pytest.approx([.15, .10, .05])
    assert t["turnover"].to_list() == pytest.approx([1.0, 0.5, 0.0])
    assert t["net"].to_list() == pytest.approx([.146, .098, .05])
    assert t["excess_cap"].to_list() == pytest.approx([.096, -.002, .05])
    assert t["excess_ew"].to_list() == pytest.approx([.096, -.052, 0.0])


def test_portfolio_verdict_by_hand():
    scores, labels = portfolio_inputs()
    p = dataclasses.replace(P, portfolio_top_fraction=0.5)
    r = R.portfolio(scores, labels, p, cost=0.002)
    assert r.numbers["mean_excess_cap"] == pytest.approx(.144 / 3)
    assert r.numbers["mean_excess_ew"] == pytest.approx(.044 / 3)
    assert r.numbers["mean_turnover"] == pytest.approx(0.5)
    assert r.numbers["n_cohorts"] == 1 and r.numbers["cohort_shown"] == 1 and r.numbers["per_year"].height == 3
    assert r.status == "pass"
    assert R.portfolio(scores, labels, dataclasses.replace(p, max_annual_turnover=0.4), cost=0.002).status == "fail"
    # 30 bps more cost per unit turnover each way turns the EW excess negative: .044/3 - 2 * .015 * 1.5 / 3 < 0
    assert R.portfolio(scores, labels, p, cost=0.017).status == "fail"


def test_portfolio_staggered_cohorts_average():
    scores, labels = portfolio_inputs()
    shift = lambda df: df.with_columns(pl.col("date").dt.offset_by("1mo"))  # noqa: E731 - February cohort
    s2, l2 = pl.concat([scores, shift(scores)]), pl.concat([labels, shift(labels.with_columns(pl.lit(0.0).alias("bench_ret_12m")))])
    r = R.portfolio(s2, l2, dataclasses.replace(P, portfolio_top_fraction=0.5), cost=0.002)
    # February: the same names and returns, bench 0: ex_cap = net (.146 + .098 + .05) / 3
    assert r.numbers["n_cohorts"] == 2
    assert r.numbers["mean_excess_cap"] == pytest.approx((.144 / 3 + .294 / 3) / 2)


def test_vendor_swap_not_run():
    r = R.vendor_swap()
    assert r.status == "not_run" and r.detail == "single data vendor."


# 10-12. TP/SL ---------------------------------------------------------------------------------------


def test_majority_rule_with_and_without_crash_years():
    cells = [
        {"pair_sharpe": 1.0, "hold_sharpe": 0.5, "pair_sharpe_ex_crash": 0.4, "hold_sharpe_ex_crash": 0.5},
        {"pair_sharpe": 0.8, "hold_sharpe": 0.8, "pair_sharpe_ex_crash": 0.8, "hold_sharpe_ex_crash": 0.7},
        {"pair_sharpe": 0.3, "hold_sharpe": 0.6, "pair_sharpe_ex_crash": 0.3, "hold_sharpe_ex_crash": 0.6},
        {"pair_sharpe": 0.9, "hold_sharpe": 0.2, "pair_sharpe_ex_crash": 0.1, "hold_sharpe_ex_crash": 0.2},
        {"pair_sharpe": math.nan, "hold_sharpe": 0.2},  # not counted
    ]
    assert R.majority(cells) == (True, 3, 4)  # ties count as wins
    assert R.majority(cells, "pair_sharpe_ex_crash", "hold_sharpe_ex_crash") == (False, 1, 4)
    assert R.majority(cells[:2] + cells[2:3] + cells[2:3]) == (False, 2, 4)  # 2 of 4 is no majority
    assert R.majority([]) == (False, 0, 0)


def test_rule_stats_removes_crash_year_returns_by_date():
    """Returns .01 and .03 dated 2019 (mean .02, sd .01414: Sharpe sqrt(2) x sqrt(252) = sqrt(504)) plus two
    2020 days; without 2020 only the 2019 pair is left."""
    ret = pl.DataFrame({"date": [d(2019, 12, 30), d(2019, 12, 31), d(2020, 1, 2), d(2020, 1, 3)],
                        "ret": [0.01, 0.03, -0.20, 0.10]})
    s = R._rule_stats(ret, (2008, 2020))
    assert s["sharpe_ex_crash"] == pytest.approx(math.sqrt(504))
    full = np.array([0.01, 0.03, -0.20, 0.10])
    assert s["sharpe"] == pytest.approx(full.mean() / full.std(ddof=1) * math.sqrt(252)) and s["n_days"] == 4
    assert R._rule_stats(ret, (2008,))["sharpe_ex_crash"] == pytest.approx(s["sharpe"])


def regime_paths() -> Paths:
    """60 positions entered across 2019-2021, 20-day random-walk paths, sigma .2 .. .4."""
    cal = business_days(d(2019, 1, 1), d(2021, 12, 31))
    rng = np.random.default_rng(5)
    n, h = 60, 20
    d0 = np.repeat(np.sort(rng.choice(cal.len() - h - 1, n // 3, replace=False)), 3)  # 3 positions per date
    close = np.exp(np.cumsum(rng.normal(0, 0.03, (n, h)), axis=1))
    ent = pl.DataFrame({"security_id": np.arange(n), "date": cal.gather(d0), "d": d0,
                        "sigma": rng.uniform(0.2, 0.4, n), "fold": "x"})
    return Paths(entries=ent, close=close, open=close.copy(), horizon=h, calendar=cal)


def test_tpsl_by_regime_cells():
    p = dataclasses.replace(P, sub_periods=((2019, 2019), (2020, 2021)))
    r = R.tpsl_by_regime(regime_paths(), GRID, 1.0, 1.0, p, cost=0.002)
    cells = r.numbers["cells"]
    assert [c["cell"] for c in cells] == ["2019-2019", "2020-2021", "sigma tercile 1", "sigma tercile 2", "sigma tercile 3"]
    assert sum(c["n_positions"] for c in cells[:2]) == 60 and sum(c["n_positions"] for c in cells[2:]) == 60
    ok, wins, counted = R.majority(cells)
    assert (r.numbers["wins"], r.numbers["counted"]) == (wins, counted) and counted == 5
    assert r.numbers["crash_years_absent"] == [2008]
    ok_ex, _, _ = R.majority(cells, "pair_sharpe_ex_crash", "hold_sharpe_ex_crash")
    assert r.status == ("pass" if ok and ok_ex else "fail")
    assert R.tpsl_by_regime(None, GRID, None, None, p, cost=0.002).status == "not_run"


def test_tercile_codes_per_entry_date():
    ent = pl.DataFrame({"date": [d(2020, 1, 31)] * 3 + [d(2020, 2, 28)] * 6,
                        "sigma": [0.3, 0.1, 0.2, 1, 2, 3, 4, 5, 6]})
    p = Paths(entries=ent, close=np.zeros((9, 1)), open=np.zeros((9, 1)), horizon=1, calendar=pl.Series([], dtype=pl.Date))
    assert R.tercile_codes(p).tolist() == [3, 1, 2, 1, 1, 2, 2, 3, 3]


class FakeSelect:
    """Stands in for the FULL-grid stressed re-selection (information only)."""

    def __init__(self, verdict, k_tp=1.5, k_sl=None):
        self.verdict, self.k_tp, self.k_sl, self.calls = verdict, k_tp, k_sl, []

    def __call__(self, paths, rules, **kw):
        self.calls.append((rules, kw))
        return SimpleNamespace(verdict=self.verdict, k_tp=self.k_tp, k_sl=self.k_sl, holdout={"nw_tstat": 0.4})


SL_075 = 1 - (1 - math.exp(-0.75 * 0.2))  # the k_sl=0.75 stop at sigma 0.2: 0.86071 (inside sl_bounds)


def gap_paths() -> Paths:
    """45 positions (one per entry date, every 10 business days, folds A/B/C of 15), sigma 0.2, h = 5.
    close 1, .84, .70/a, .70/a, .70/a and open 1, .95, .40/a, .70/a, .70/a with a = 1, 1.02, 1.04, 1.06:
    the .84 close of day 1 crosses the k_sl=0.75 stop (0.8607). At its level the stop exits at -13.9%
    while hold ends at .70/a - 1 (-30% .. -34%); filled at the next open it exits at .40/a - 1 (-60% ..
    -62%), worse than hold on every position."""
    cal = business_days(d(2019, 1, 1), d(2020, 12, 31))
    n = 45
    d0 = np.arange(n) * 10
    a = 1 + (np.arange(n) % 4) * 0.02
    close = np.column_stack([np.ones(n), np.full(n, 0.84), 0.70 / a, 0.70 / a, 0.70 / a])
    open_ = np.column_stack([np.ones(n), np.full(n, 0.95), 0.40 / a, 0.70 / a, 0.70 / a])
    ent = pl.DataFrame({"security_id": np.arange(n), "date": cal.gather(d0), "d": d0, "sigma": np.full(n, 0.2),
                        "fold": np.array(["A", "B", "C"])[np.arange(n) * 3 // n]})
    return Paths(entries=ent, close=close, open=open_, horizon=5, calendar=cal)


def test_gap_paths_exit_returns_by_hand():
    from ltforecast.exits import fixed, hold
    from ltforecast.levels import level_ratio

    p = gap_paths()
    a = 1 + (np.arange(45) % 4) * 0.02
    sl = level_ratio(p.entries["sigma"].to_numpy(), 0.75, GRID.sl_bounds, "sl")
    assert sl[0] == pytest.approx(SL_075)
    assert fixed(p, None, sl)[1] == pytest.approx(np.full(45, SL_075 - 1))
    assert fixed(p, None, sl, stop_fill="next_open")[1] == pytest.approx(0.40 / a - 1)
    assert hold(p)[1] == pytest.approx(0.70 / a - 1)


def test_tpsl_gap_risk_fails_when_the_frozen_stop_loses_but_a_tp_only_repick_keeps_exit_orders():
    # the bug: the full-grid stressed re-pick (2.0, None) has no stop, so next-open fills cannot hurt it
    # and it stays exit_orders; the deployed (None, 0.75) stop, filled at the next open, loses to hold
    sel = FakeSelect("exit_orders", k_tp=2.0, k_sl=None)
    r = R.tpsl_gap_risk(gap_paths(), GRID, base_verdict="exit_orders", base_pair=(None, 0.75), cost=0.002,
                        params=P, select=sel)
    n = r.numbers
    assert n["frozen_verdict"] == "exit_orders"            # at its level the stop beats hold (NW t >> 2)
    assert n["frozen_holdout"]["nw_tstat"] > 2
    assert n["frozen_stressed_verdict"] == "risk_reference"  # at the next open it loses to hold
    assert n["frozen_stressed_holdout"]["nw_tstat"] < 0
    assert n["frozen_stressed_holdout"]["sharpe"] < n["frozen_stressed_holdout"]["hold_sharpe"] or \
        n["frozen_stressed_holdout"]["max_dd"] < n["frozen_stressed_holdout"]["hold_max_dd"]
    # holdout_verdict is forced onto the frozen pair on every held-out fold
    for h in (n["frozen_holdout"], n["frozen_stressed_holdout"]):
        assert [(q["k_tp"], q["k_sl"]) for q in h["picks"]] == [(None, 0.75)] * 3
    assert r.status == "fail" and r.detail.startswith("FLIPPED")
    # the re-pick is information only
    assert n["stressed_verdict"] == "exit_orders" and n["stressed_pair"] == [2.0, None] and n["stop_dropped"]
    assert "drops the stop" in r.detail
    (rules, kw), = sel.calls
    assert rules is GRID and kw == {"cost": 0.004, "k_trail": (), "signal_days": None, "stop_fill": "next_open"}
    assert n["stressed_cost_one_way"] == pytest.approx(0.004) and n["cost_one_way"] == pytest.approx(0.002)


def test_tpsl_gap_risk_passes_when_the_frozen_verdict_holds_whatever_the_repick_says():
    # day-2 open .80/a instead of .40/a: filled at the next open the (None, 0.75) stop exits at .80/a - 1,
    # still above hold's .70/a - 1 on every position -> exit_orders on both sides -> pass, even though the
    # stressed full re-pick (stubbed) says risk_reference
    from ltforecast.exits import fixed, hold
    from ltforecast.levels import level_ratio

    p = gap_paths()
    a = 1 + (np.arange(45) % 4) * 0.02
    o = p.open.copy()
    o[:, 2] = 0.80 / a
    p = dataclasses.replace(p, open=o)
    sl = level_ratio(p.entries["sigma"].to_numpy(), 0.75, GRID.sl_bounds, "sl")
    assert fixed(p, None, sl, stop_fill="next_open")[1] == pytest.approx(0.80 / a - 1)
    assert (fixed(p, None, sl, stop_fill="next_open")[1] > hold(p)[1]).all()
    r = R.tpsl_gap_risk(p, GRID, base_verdict="exit_orders", base_pair=(None, 0.75), cost=0.002, params=P,
                        select=FakeSelect("risk_reference", k_tp=1.0, k_sl=0.5))
    n = r.numbers
    assert (n["frozen_verdict"], n["frozen_stressed_verdict"]) == ("exit_orders", "exit_orders")
    assert n["frozen_stressed_holdout"]["nw_tstat"] > 2 and n["frozen_matches_train"]
    assert r.status == "pass" and not n["stop_dropped"] and n["stressed_verdict"] == "risk_reference"


def test_tpsl_gap_risk_tp_only_pair_and_train_mismatch_is_reported():
    # a TP-only pair whose TP (~1.49) is never reached: identical to hold, risk_reference on both sides
    # (pass: the stress changes nothing); the train run said exit_orders, which the detail calls out
    r = R.tpsl_gap_risk(gap_paths(), GRID, base_verdict="exit_orders", base_pair=(2.0, None), cost=0.002, params=P,
                        select=FakeSelect("risk_reference"))
    n = r.numbers
    assert (n["frozen_verdict"], n["frozen_stressed_verdict"]) == ("risk_reference", "risk_reference")
    assert r.status == "pass" and not n["frozen_matches_train"]
    assert "differs from the train run's exit_orders" in r.detail


def test_tpsl_gap_risk_not_run_for_hold_or_too_few_folds():
    r = R.tpsl_gap_risk(None, GRID, base_verdict="risk_reference", base_pair=(None, None), cost=0.002, params=P)
    assert r.status == "not_run" and "hold chosen" in r.detail
    p = gap_paths()
    p = dataclasses.replace(p, entries=p.entries.with_columns(pl.lit("A").alias("fold")))
    r = R.tpsl_gap_risk(p, GRID, base_verdict="risk_reference", base_pair=(None, 0.75), cost=0.002, params=P,
                        select=FakeSelect("risk_reference"))
    assert r.status == "not_run" and "1 fold" in r.detail


def test_tpsl_gap_risk_with_real_select_pair():
    from ltforecast.exits import select_pair

    p = regime_paths()
    years = p.entries["date"].dt.year().cast(pl.String)
    p = dataclasses.replace(p, entries=p.entries.with_columns(years.alias("fold")))  # 3 folds
    base = select_pair(p, GRID, cost=0.002, k_trail=())
    pair = (base.k_tp, base.k_sl)
    r = R.tpsl_gap_risk(p, GRID, base_verdict=base.verdict, base_pair=pair, cost=0.002, params=P)
    frozen = dataclasses.replace(GRID, k_tp=(pair[0],), k_sl=(pair[1],))
    want = select_pair(p, frozen, cost=0.002, k_trail=()).verdict
    want_s = select_pair(p, frozen, cost=0.004, k_trail=(), stop_fill="next_open").verdict
    assert (r.numbers["frozen_verdict"], r.numbers["frozen_stressed_verdict"]) == (want, want_s)
    assert r.numbers["stressed_verdict"] == select_pair(p, GRID, cost=0.004, k_trail=(), stop_fill="next_open").verdict
    assert r.status == ("pass" if want == want_s else "fail")


def summary_table(sharpes: dict) -> list[dict]:
    return [{"k_tp": a, "k_sl": b, "mean_sharpe": s} for (a, b), s in sharpes.items()]


def test_neighbours_on_the_grid():
    nb = R.neighbours(GRID.k_tp, GRID.k_sl, 1.0, 0.75)
    assert nb == [(0.75, 0.5), (0.75, 0.75), (0.75, 1.0), (1.0, 0.5), (1.0, 1.0), (1.5, 0.5), (1.5, 0.75), (1.5, 1.0)]
    assert R.neighbours(GRID.k_tp, GRID.k_sl, 2.0, None) == [(1.5, 1.5), (1.5, None), (2.0, 1.5), (None, 1.5), (None, None)]
    with pytest.raises(ValueError):
        R.neighbours(GRID.k_tp, GRID.k_sl, 3.0, None)


def test_tpsl_neighbours_smoothness_on_a_literal_table():
    s = {(a, b): 0.50 for a in GRID.k_tp for b in GRID.k_sl}
    s[(1.0, 0.75)] = 0.60
    s[(1.5, 1.0)] = 0.46            # within 0.15
    s[(0.75, 0.5)] = 0.30           # 0.30 below the chosen: not smooth
    s[(None, None)] = 0.0           # not a neighbour of (1.0, 0.75)
    r = R.tpsl_neighbours(summary_table(s), GRID.k_tp, GRID.k_sl, 1.0, 0.75, P)
    assert r.status == "fail" and r.numbers["mean_sharpe"] == pytest.approx(0.60)
    bad = [x for x in r.numbers["neighbours"] if not x["within"]]
    assert [(x["k_tp"], x["k_sl"]) for x in bad] == [(0.75, 0.5)] and bad[0]["diff"] == pytest.approx(-0.30)
    s[(0.75, 0.5)] = 0.70
    assert R.tpsl_neighbours(summary_table(s), GRID.k_tp, GRID.k_sl, 1.0, 0.75, P).status == "pass"
    # None keys (JSON nulls) match; hold chosen passes
    s[(None, None)] = 0.9
    r = R.tpsl_neighbours(summary_table(s), GRID.k_tp, GRID.k_sl, 2.0, None, P)
    assert r.status == "fail" and {(x["k_tp"], x["k_sl"]) for x in r.numbers["neighbours"] if not x["within"]} == {(None, None)}
    assert R.tpsl_neighbours([], GRID.k_tp, GRID.k_sl, None, None, P).status == "pass"
    assert R.tpsl_neighbours([], GRID.k_tp, GRID.k_sl, 1.0, 0.75, P).status == "not_run"


# reports and orchestration --------------------------------------------------------------------------


def test_test_result_validates_status():
    with pytest.raises(ValueError):
        R.TestResult("x", "maybe", "c")


def test_write_reports(tmp_path):
    results = [
        R.TestResult("sub_periods", "pass", "IC > 0", {"overall_mean_ic": 0.05, "periods": [{"a": 1}]}, "fine"),
        R.TestResult("sectors", "fail", "share <= 40%", {"max_share": 0.55, "max_share_sector": "Tech"}, "Tech 55%"),
        R.vendor_swap(),
    ]
    jp, mp = R.write_reports(Store(tmp_path), results, provenance={"synthetic": True, "source": "synthetic"})
    assert jp == tmp_path / "reports" / "robustness.json" and mp.name == "robustness.md"
    doc = json.loads(jp.read_text())
    assert doc["synthetic"] is True and doc["counts"] == {"pass": 1, "fail": 1, "not_run": 1}
    assert doc["what_failed"] == ["sectors", "vendor_swap"]
    assert doc["tests"][1]["numbers"]["max_share"] == 0.55
    md = mp.read_text()
    assert "SYNTHETIC DATA" in md and "| 2 | sectors | FAIL | share <= 40% | max_share=0.5500, max_share_sector=Tech |" in md
    failed = md.split("## What failed")[1]
    assert "**sectors** — FAIL" in failed and "**vendor_swap** — NOT_RUN: single data vendor." in failed
    assert "sub_periods" not in failed
    # out_dir puts the reports under <out_dir>/reports
    jp2, _ = R.write_reports(Store(tmp_path), results[:1], out_dir=tmp_path / "cand", provenance={"synthetic": False})
    assert jp2 == tmp_path / "cand" / "reports" / "robustness.json"
    assert "Nothing: every test passed." in (tmp_path / "cand" / "reports" / "robustness.md").read_text()


def test_run_all_records_errors_and_hold(tmp_path):
    mcfg = dataclasses.replace(load_model_config(), experiments_dir=tmp_path)
    cfg = SimpleNamespace(labels=SimpleNamespace(barriers=GRID))
    catalog = SimpleNamespace(model_columns=lambda: ["a"])
    ev = ic_frame(lambda day: 1, months(2010, 2012)).drop("pred")  # no pred column: feature_shift raises
    data = R.RobustnessData(inputs=SimpleNamespace(frame=None, folds=[]), forecast=ev, ev=ev,
                            state={"k_tp": None, "k_sl": None, "verdict": "risk_reference"}, train_report=None,
                            b2_oof=None, shift_table=None, active="ensemble")
    out = R.run_all(None, cfg, mcfg, catalog, data=data,
                    only=["tpsl_neighbours", "vendor_swap", "feature_shift", "tpsl_by_regime"])
    assert [r.name for r in out] == ["feature_shift", "vendor_swap", "tpsl_by_regime", "tpsl_neighbours"]
    assert out[0].status == "not_run" and out[0].detail.startswith("error: ")
    assert out[2].status == "not_run" and "hold chosen" in out[2].detail
    assert out[3].status == "pass"
    with pytest.raises(ValueError, match="unknown robustness tests"):
        R.run_all(None, cfg, mcfg, catalog, data=data, only=["nope"])


def realistic_data():
    """A RobustnessData shaped like `load_data`'s: 36 month-ends 2010-2012 x 36 names, 3 sectors plus
    unknown (null), log_mcap, pred = target + noise (IC well above 0), log excess, simple fwd / bench
    returns, forecast rank_pct; the walk-forward frame / folds of the ablation tests; hold chosen."""
    rng = np.random.default_rng(11)
    n, dates = 36, months(2010, 2012)
    rows = []
    for day in dates:
        ex = rng.normal(0, 0.3, n)
        pred = ex + rng.normal(0, 0.3, n)
        for s in range(n):
            rows.append({"date": day, "security_id": s, "pred": float(pred[s]), "excess_12m": float(ex[s]),
                         "fwd_ret_12m": math.exp(ex[s]) * 1.05 - 1, "bench_ret_12m": 0.05,
                         "sector": None if s % 9 == 0 else "ABC"[s % 3], "log_mcap": float(s + rng.random())})
    ev = pl.DataFrame(rows, schema_overrides={"sector": pl.String}).with_columns(
        ((pl.col("excess_12m").rank("average") - 0.5) / pl.len()).over("date").alias("target"),
        ((pl.col("pred").rank("average") - 0.5) / pl.len()).over("date").alias("rank_pct"))
    labels = ev.select("date", "security_id", "excess_12m", "fwd_ret_12m", "bench_ret_12m", "target")
    inputs = SimpleNamespace(frame=wf_frame(), folds=FOLDS, labels=labels)
    return R.RobustnessData(inputs=inputs, forecast=ev, ev=ev,
                            state={"k_tp": None, "k_sl": None, "verdict": "risk_reference"}, train_report=None,
                            b2_oof=None, shift_table=pl.DataFrame({"feature": ["a"], "flagged": [False]}),
                            active="ensemble")


def test_run_all_on_realistic_data_reaches_verdicts_without_errors(tmp_path):
    base = load_model_config()
    rob = dataclasses.replace(base.robustness, sub_periods=((2010, 2011), (2012, 2012)), optional_sub_periods=())
    mcfg = dataclasses.replace(base, experiments_dir=tmp_path, validation=RULES, robustness=rob)
    cfg = SimpleNamespace(labels=SimpleNamespace(barriers=GRID))
    catalog = SimpleNamespace(model_columns=lambda: ["a", "b", "c"], families=["fa", "fb", "fc"],
                              names=lambda family: FAMILIES[family], sector_relative_names=lambda: [])
    out = R.run_all(None, cfg, mcfg, catalog, data=realistic_data(), make_factory=maker)
    by = {r.name: r for r in out}
    assert list(by) == list(R.TEST_NAMES)
    assert not [(r.name, r.detail) for r in out if r.detail.startswith("error:")]
    for name in ("sub_periods", "size_terciles", "sectors", "family_ablation", "permutation", "feature_shift",
                 "alt_benchmarks", "portfolio", "tpsl_neighbours"):
        assert by[name].status in ("pass", "fail"), (name, by[name].detail)
    assert by["sub_periods"].status == "pass" and by["size_terciles"].status == "pass"
    for name in ("vendor_swap", "tpsl_by_regime", "tpsl_gap_risk"):  # single vendor; hold chosen
        assert by[name].status == "not_run"
    assert "hold chosen" in by["tpsl_gap_risk"].detail

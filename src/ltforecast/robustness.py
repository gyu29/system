"""Phase 7 robustness and stress tests (plan section 7; DESIGN_710 section B).

Development rows only: the OOF outputs of `pipeline.train` (models/oof/forecast.parquet, the B2 OOF),
dev labels, features / features_raw, prices and train_state.json. No gap or holdout row is read
(`pipeline.load_inputs` without a token).

Each test is a function returning `TestResult(name, status, condition, numbers, detail)` with status
pass | fail | not_run (not_run always says why). The thresholds come from `mcfg.robustness`
(`modelconfig.RobustnessParams`, config/model.yaml `robustness`): pre-set, never tuned. `run_all`
loads the inputs and runs the twelve tests; `write_reports` writes data/reports/robustness.json and
robustness.md (one table row per test, then "What failed": every fail and not_run).

 1 sub_periods      IC per configured sub-period; > 0 in each and > 0 overall after dropping any one
 2 size_terciles    per-date log_mcap terciles; large-cap IC > 0
 3 sectors          decile spread decomposed by sector; spread > 0 and no sector > max_sector_share
 4 family_ablation  single-seed LightGBM walked forward without each family; IC_without >= (1 - drop) IC_all.
                    Also, report only: without the within-sector `_sr` columns (sectors are current-only)
 5 permutation      the same model on labels shuffled within date; |IC| < max_shuffled_ic or |t| < 2
 6 feature_shift    leakage.shift_test on the OOF pred + the Phase 3 per-feature result
 7 alt_benchmarks   equal-weight and sector-neutral excess; criteria 1-2 verdicts and IC sign unchanged
 8 portfolio        annually rebalanced top quintile, 12 staggered cohorts, net of costs and turnover
 9 vendor_swap      not_run (single data vendor)
10 tpsl_by_regime   chosen pair vs hold per sub-period and sigma tercile; majority, also without crash years
11 tpsl_gap_risk    the chosen pair vs hold, stops at the next open with 2x costs; its verdict does not flip
12 tpsl_neighbours  +-1 grid step pairs within max_neighbour_sharpe_gap of the chosen pair's mean Sharpe

Return spaces: `excess_12m` is the LOG excess return (labels: log(1 + fwd) - log(1 + bench)); tests 1-7
use it (and its per-date rank `target`). The portfolio test (8) uses SIMPLE returns (`fwd_ret_12m`,
`bench_ret_12m`), since portfolio returns add across names only in simple space.

Scale: everything is vectorized Polars / numpy over stock-months; loops run over sub-periods, sectors,
families, cohorts and grid pairs only.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import functools
import inspect
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ltforecast.validation import metrics as M

if TYPE_CHECKING:
    from ltforecast.config import BarrierRules, Config
    from ltforecast.exits import ExitSelection, Paths
    from ltforecast.features.catalog import Catalog
    from ltforecast.modelconfig import ModelConfig, RobustnessParams, ValidationRules
    from ltforecast.store import Store
    from ltforecast.validation.splitter import Fold

KEYS = ("date", "security_id")
STATUSES = ("pass", "fail", "not_run")
TEST_NAMES = (
    "sub_periods", "size_terciles", "sectors", "family_ablation", "permutation", "feature_shift",
    "alt_benchmarks", "portfolio", "vendor_swap", "tpsl_by_regime", "tpsl_gap_risk", "tpsl_neighbours",
)
UNKNOWN_SECTOR = "(unknown)"
OUTCOME = "excess_12m"   # log excess return (labels)
FWD = "fwd_ret_12m"      # simple 12m total return
BENCH = "bench_ret_12m"  # simple 12m cap-weighted universe return


@dataclass(frozen=True)
class TestResult:
    """One robustness test. status: pass | fail | not_run; condition: the pass rule in words; numbers:
    every statistic behind the verdict (JSON-ready after `metrics.to_jsonable`); detail: one or two
    sentences (for not_run: the reason)."""

    __test__ = False  # not a pytest test class

    name: str
    status: str
    condition: str
    numbers: dict = field(default_factory=dict)
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")

    def to_json(self) -> dict:
        return M.to_jsonable({"name": self.name, "status": self.status, "condition": self.condition,
                              "numbers": self.numbers, "detail": self.detail})


def _verdict(name: str, ok: bool, condition: str, numbers: dict, detail: str) -> TestResult:
    return TestResult(name, "pass" if ok else "fail", condition, numbers, detail)


def _not_run(name: str, condition: str, reason: str, numbers: dict | None = None) -> TestResult:
    return TestResult(name, "not_run", condition, numbers or {}, reason)


def _f(x: Any, spec: str = ".4f") -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return format(x, spec)


def _finite(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# 1. sub-periods ------------------------------------------------------------------------------------


def sub_periods(ev: pl.DataFrame, params: RobustnessParams, *, pred: str = "pred", target: str = "target",
                lags: int = 12, min_n: int = 10) -> TestResult:
    """IC (mean, Newey-West t) per sub-period of `params.sub_periods` (required) and
    `params.optional_sub_periods` (tested only if covered). A period [a, b] is covered when the OOF has
    an IC month in every calendar year a..b (prediction-date years). Drop-one rule: the mean of ALL
    OOF IC months except those of one tested period, for each tested period.
    pass: every tested period's mean IC > 0 and every drop-one mean > 0. A required period that is not
    covered makes an otherwise passing test not_run; a failing tested period fails it regardless."""
    name = "sub_periods"
    cond = "mean IC > 0 in every sub-period AND overall mean IC > 0 after dropping any one sub-period"
    ic = M.ic_by_date(ev, pred, target, min_n)
    ic = ic.with_columns(pl.col("date").dt.year().cast(pl.Int64).alias("year"))
    years = set(ic["year"].to_list())
    rows: list[dict] = []
    for kind, periods in (("required", params.sub_periods), ("optional", params.optional_sub_periods)):
        for a, b in periods:
            part = ic.filter(pl.col("year").is_between(a, b))
            covered = all(y in years for y in range(a, b + 1))
            s = M.ic_summary(part, lags) if covered else {"mean_ic": None, "nw_tstat": None, "n_months": part.height}
            rows.append({"period": f"{a}-{b}", "first": a, "last": b, "kind": kind, "covered": covered,
                         "mean_ic": s["mean_ic"], "nw_tstat": s["nw_tstat"], "n_months": s["n_months"]})
    tested = [r for r in rows if r["covered"]]
    for r in tested:
        rest = ic.filter(~pl.col("year").is_between(r["first"], r["last"]))["ic"]
        r["mean_ic_without"] = float(rest.mean()) if rest.len() else None
    overall = M.ic_summary(ic, lags)
    numbers = {"periods": rows, "overall_mean_ic": overall["mean_ic"], "overall_nw_tstat": overall["nw_tstat"],
               "overall_n_months": overall["n_months"]}
    missing = [r["period"] for r in rows if r["kind"] == "required" and not r["covered"]]
    skipped = [r["period"] for r in rows if r["kind"] == "optional" and not r["covered"]]
    note = (f" Not covered by the OOF (not_run): {', '.join(missing + skipped)}." if missing or skipped else "")
    if not tested:
        return _not_run(name, cond, "no sub-period is covered by the OOF IC months." + note, numbers)
    bad = [r["period"] for r in tested if not (_finite(r["mean_ic"]) and r["mean_ic"] > 0)]
    bad_drop = [r["period"] for r in tested if not (_finite(r["mean_ic_without"]) and r["mean_ic_without"] > 0)]
    per = "; ".join(f"{r['period']}: IC {_f(r['mean_ic'])} (t {_f(r['nw_tstat'], '.2f')}, {r['n_months']} m), "
                    f"without it {_f(r['mean_ic_without'])}" for r in tested)
    detail = per + "." + note
    if bad or bad_drop:
        why = []
        if bad:
            why.append(f"IC <= 0 in {', '.join(bad)}")
        if bad_drop:
            why.append(f"overall IC <= 0 without {', '.join(bad_drop)}")
        return TestResult(name, "fail", cond, numbers, "; ".join(why) + ". " + detail)
    if missing:
        return _not_run(name, cond, f"required sub-periods {', '.join(missing)} are not covered by the OOF. " + detail,
                        numbers)
    return TestResult(name, "pass", cond, numbers, detail)


# 2. size terciles ----------------------------------------------------------------------------------


def size_terciles(ev: pl.DataFrame, *, mcap: str = "log_mcap", pred: str = "pred", target: str = "target",
                  lags: int = 12, min_n: int = 10) -> TestResult:
    """IC per per-date market-cap tercile (`metrics.size_terciles` on raw `log_mcap` known at the
    prediction date; monotone in market cap, so the terciles are those of market cap). pass: large-cap
    mean IC > 0."""
    name, cond = "size_terciles", "large-cap tercile mean IC > 0"
    df = M.size_terciles(ev.filter(pl.col(mcap).is_not_null() & pl.col(mcap).is_finite()), mcap)
    tab = M.ic_breakdown(df, pred, target, "size_tercile", lags=lags, min_n=min_n)
    order = {t: i for i, t in enumerate(M.SIZE_TERCILES)}
    rows = sorted(tab.to_dicts(), key=lambda r: order.get(r["size_tercile"], 9))
    large = next((r for r in rows if r["size_tercile"] == "large"), None)
    numbers = {f"{r['size_tercile']}_mean_ic": r["mean_ic"] for r in rows} | {"terciles": rows}
    detail = "; ".join(f"{r['size_tercile']}: IC {_f(r['mean_ic'])} (t {_f(r['nw_tstat'], '.2f')}, {r['n_months']} m)"
                       for r in rows)
    if large is None or not large["n_months"]:
        return _not_run(name, cond, f"no large-cap IC month (needs {min_n} names per tercile and date).", numbers)
    return _verdict(name, _finite(large["mean_ic"]) and large["mean_ic"] > 0, cond, numbers, detail + ".")


# 3. sectors ----------------------------------------------------------------------------------------


def sector_contributions(ev: pl.DataFrame, *, pred: str = "pred", ret: str = OUTCOME, sector: str = "sector",
                         n_buckets: int = 10) -> tuple[pl.DataFrame, float, int]:
    """Decomposition of the top-minus-bottom bucket spread by sector.

    Buckets as `metrics.spread_by_date` (ceil(average rank x n / count) within date; dates with fewer
    than n complete rows or a single populated bucket are dropped; top / bottom = the highest / lowest
    populated bucket). Per date: contribution_s = (sum of `ret` of sector s in top) / n_top - (sum of
    `ret` of s in bottom) / n_bot, so the contributions add up to that date's spread. Each sector's
    contribution is averaged over the spread dates (0 on a date where it has no top/bottom name);
    share_s = contribution_s / mean spread, so the shares sum to 1. Null sectors count as one
    "(unknown)" sector. Returns (table sector, contribution, share; mean spread, number of dates); the
    share is null when the mean spread is not positive."""
    d = (
        ev.select("date", pl.col(pred).cast(pl.Float64).alias("_p"), pl.col(ret).cast(pl.Float64).alias("_r"),
                  pl.col(sector).cast(pl.String).fill_null(UNKNOWN_SECTOR).alias("sector"))
        .filter(pl.col("_p").is_finite() & pl.col("_r").is_finite())
        .filter(pl.len().over("date") >= n_buckets)
        .with_columns(((pl.col("_p").rank("average").over("date") * n_buckets / pl.len().over("date")).ceil()
                       .clip(1, n_buckets)).alias("_b"))
        .filter(pl.col("_b").n_unique().over("date") >= 2)
        .with_columns((pl.col("_b") == pl.col("_b").max().over("date")).alias("_top"),
                      (pl.col("_b") == pl.col("_b").min().over("date")).alias("_bot"))
        .with_columns(
            (pl.when(pl.col("_top")).then(pl.col("_r")).otherwise(0.0) / pl.col("_top").sum().over("date")
             - pl.when(pl.col("_bot")).then(pl.col("_r")).otherwise(0.0) / pl.col("_bot").sum().over("date"))
            .alias("_c")
        )
    )
    n_dates = d["date"].n_unique()
    if n_dates == 0:
        return pl.DataFrame(schema={"sector": pl.String, "contribution": pl.Float64, "share": pl.Float64}), math.nan, 0
    tab = d.group_by("sector").agg((pl.col("_c").sum() / n_dates).alias("contribution")).sort("sector")
    spread = float(tab["contribution"].sum())
    share = pl.col("contribution") / spread if spread > 0 else pl.lit(None, dtype=pl.Float64)
    return tab.with_columns(share.alias("share")).sort("contribution", descending=True), spread, n_dates


def sectors(ev: pl.DataFrame, params: RobustnessParams, *, pred: str = "pred", target: str = "target",
            ret: str = OUTCOME, sector: str = "sector", n_buckets: int = 10, lags: int = 12, min_n: int = 10
            ) -> TestResult:
    """Sector decomposition of the decile spread (`sector_contributions`) and the leave-one-sector-out
    IC (mean IC of `pred` vs `target` with that sector's rows removed; reported only).
    pass: mean spread > 0 and the largest sector share <= params.max_sector_share."""
    name = "sectors"
    cond = f"mean decile spread > 0 AND no sector's share of it > {params.max_sector_share:.0%}"
    tab, spread, n_dates = sector_contributions(ev, pred=pred, ret=ret, sector=sector, n_buckets=n_buckets)
    secs = ev.select(pl.col(sector).cast(pl.String).fill_null(UNKNOWN_SECTOR)).to_series()
    loo = []
    for s in sorted(secs.unique().to_list()):
        rest = ev.filter(secs != s)
        loo.append({"sector": s, **{k: M.ic_summary(M.ic_by_date(rest, pred, target, min_n), lags)[k]
                                    for k in ("mean_ic", "nw_tstat", "n_months")}})
    numbers = {"mean_spread": spread, "n_dates": n_dates, "contributions": tab, "leave_one_out_ic": loo}
    if n_dates == 0:
        return _not_run(name, cond, f"no date with a spread (needs >= {n_buckets} names).", numbers)
    if not spread > 0:
        return TestResult(name, "fail", cond, numbers, f"mean spread {_f(spread)} is not positive: no share computed.")
    top = tab.row(tab["share"].arg_max(), named=True)
    numbers["max_share"], numbers["max_share_sector"] = top["share"], top["sector"]
    loo_ic = [r["mean_ic"] for r in loo if _finite(r["mean_ic"])]
    detail = (f"mean spread {_f(spread)} over {n_dates} dates; largest share {top['sector']} {top['share']:.1%}; "
              f"leave-one-sector-out IC from {_f(min(loo_ic, default=None))} to {_f(max(loo_ic, default=None))}.")
    return _verdict(name, top["share"] <= params.max_sector_share + M._EPS, cond, numbers, detail)


# 4-5. walk-forward re-runs (ablation, permutation) -------------------------------------------------

ModelFactory = Callable[[], Any]
FactoryMaker = Callable[[list[str]], ModelFactory]


def family_columns(catalog: Catalog) -> dict[str, list[str]]:
    """Model columns of each catalog family (every family, incl. the date-level context family): its
    features, their `_sr` variants and its `has_<family>` flag. Families without a model column are
    left out."""
    model = catalog.model_columns()
    present = set(model)
    out = {}
    for fam in catalog.families:
        names = catalog.names(family=fam)
        want = set(names) | {n + "_sr" for n in names} | {f"has_{fam}"}
        cols = [c for c in model if c in want and c in present]
        if cols:
            out[fam] = cols
    return out


def lgbm_factory(params: Any, seed: int, name: str = "robustness") -> FactoryMaker:
    """cols -> a picklable zero-argument factory of one LightGBM (`models.lgbm.LGBM`) on those columns."""
    from ltforecast.models.lgbm import LGBM

    return lambda cols: functools.partial(LGBM, list(cols), params, seed, name)


def oof_ic(oof: pl.DataFrame, labels: pl.DataFrame, *, target: str = "target", pred: str = "pred",
           lags: int = 12, min_n: int = 10) -> dict:
    """`metrics.ic_summary` of the OOF `pred` against `labels[target]` (joined on date, security_id)."""
    ev = oof.select(*KEYS, pred).join(labels.select(*KEYS, target), on=list(KEYS), how="left")
    return M.ic_summary(M.ic_by_date(ev, pred, target, min_n), lags)


def _log(exp_dir: str | Path | None, name: str, config: dict, metrics: dict) -> int | None:
    """One robustness trial through `experiments.log_new` (a re-run of the same config on the same code
    logs n_trials 0). Returns the n_trials logged; None without an experiment dir."""
    if exp_dir is None:
        return None
    from ltforecast.validation.experiments import log_new

    return int(log_new(exp_dir, name, config, metrics, n_trials=1)["n_trials"])


def _trials(exp_dir: str | Path | None) -> int | None:
    if exp_dir is None:
        return None
    from ltforecast.validation.experiments import trial_count

    return trial_count(exp_dir)


def ablation_verdict(ic_all: float, ic_without: Mapping[str, float], max_drop: float) -> tuple[bool, list[str]]:
    """(pass, failing families): pass when ic_all > 0 and every IC without a family >= (1 - max_drop) x
    ic_all. A non-finite IC fails."""
    if not (_finite(ic_all) and ic_all > 0):
        return False, list(ic_without)
    floor = (1 - max_drop) * ic_all
    bad = [f for f, v in ic_without.items() if not (_finite(v) and v >= floor - M._EPS)]
    return not bad, bad


def family_ablation(
    frame: pl.DataFrame, folds: Sequence[Fold], rules: ValidationRules, families: Mapping[str, Sequence[str]],
    cols: Sequence[str], make_factory: FactoryMaker, params: RobustnessParams, *,
    exp_dir: str | Path | None = None, log_config: dict | None = None, target: str = "target", lags: int = 12,
    min_n: int = 10, report_only: Mapping[str, Sequence[str]] | None = None,
) -> TestResult:
    """Walk the ablation model forward (`runner.walk_forward`, the given folds and purge rules) on all
    `cols`, then once per family with that family's columns removed. Each run is logged as one trial
    (`log_new`, name robustness/ablation/<all | without_family>, config = `log_config` + the dropped
    columns + fold names). pass: `ablation_verdict` with params.max_ablation_drop.

    `report_only` groups (e.g. the `_sr` columns, built on current-only sectors) are dropped and run
    the same way, logged as trials and reported with `report_only: true`, but never enter the verdict:
    the pre-registered pass condition is unchanged."""
    from ltforecast.validation.runner import walk_forward

    name = "family_ablation"
    floor = 1 - params.max_ablation_drop
    cond = f"IC_all > 0 AND for every family IC_without >= {floor:.0%} of IC_all"
    cols = list(cols)
    labels = frame.select(*KEYS, target)
    base_cfg = {"kind": "robustness", "notes": "robustness", "test": name, "target": target,
                "folds": [f.name for f in folds]} | (log_config or {})
    before = _trials(exp_dir)
    extra = {k: [c for c in v if c in set(cols)] for k, v in (report_only or {}).items()}
    extra = {k: v for k, v in extra.items() if v}
    runs = [("all", [])] + [(fam, list(fc)) for fam, fc in families.items()] + list(extra.items())
    rows, logged = [], 0
    for fam, drop in runs:
        use = [c for c in cols if c not in set(drop)]
        oof = walk_forward(make_factory(use), frame, folds, rules, target=target)
        s = oof_ic(oof, labels, target=target, lags=lags, min_n=min_n)
        run_name = f"robustness/ablation/{'all' if fam == 'all' else 'without_' + fam}"
        n = _log(exp_dir, run_name, base_cfg | {"dropped": drop, "n_cols": len(use)}, s)
        logged += n or 0
        rows.append({"run": fam, "dropped": len(drop), "mean_ic": s["mean_ic"], "nw_tstat": s["nw_tstat"],
                     "n_months": s["n_months"], "logged_trials": n, "report_only": fam in extra})
    ic_all = rows[0]["mean_ic"]
    judged = [r for r in rows[1:] if not r["report_only"]]
    without = {r["run"]: r["mean_ic"] for r in judged}
    ok, bad = ablation_verdict(ic_all, without, params.max_ablation_drop)
    for r in rows[1:]:
        r["ratio"] = r["mean_ic"] / ic_all if _finite(ic_all) and ic_all != 0 and _finite(r["mean_ic"]) else None
    after = _trials(exp_dir)
    numbers = {"runs": rows, "ic_all": ic_all, "floor": floor * ic_all if _finite(ic_all) else None,
               "failing_families": bad, "trials_before": before, "trials_after": after, "new_trials": logged}
    worst = min(judged, key=lambda r: r["mean_ic"] if _finite(r["mean_ic"]) else -math.inf, default=None)
    info = "".join(f"report only, without {r['run']}: {_f(r['mean_ic'])}; " for r in rows if r["report_only"])
    detail = (f"IC with all features {_f(ic_all)}; " + (f"lowest without one family: {worst['run']} {_f(worst['mean_ic'])}; "
              if worst else "") + (f"failing: {', '.join(bad)}; " if bad else "") + info
              + f"{logged} new trials logged (trial count {before} -> {after}).")
    return _verdict(name, ok, cond, numbers, detail)


def shuffle_within_date(frame: pl.DataFrame, seed: int, target: str = "target") -> pl.DataFrame:
    """`leakage.shuffle_labels` applied to the LABELLED rows only (`target` not null), so a target never
    lands on a row whose `label_end_*` is null (the runner's purge check would reject it). Unlabelled
    rows are kept unchanged. Sorted by date, security_id."""
    from ltforecast.features.leakage import shuffle_labels

    lab = pl.col(target).is_not_null()
    return pl.concat([shuffle_labels(frame.filter(lab), seed), frame.filter(~lab)]).sort(*KEYS)


def permutation_ok(mean_ic: float, tstat: float, max_ic: float, max_t: float) -> bool:
    """|mean IC| < max_ic OR |NW t| < max_t (a NaN statistic does not pass on its own)."""
    return (_finite(mean_ic) and abs(mean_ic) < max_ic) or (_finite(tstat) and abs(tstat) < max_t)


def permutation(
    frame: pl.DataFrame, folds: Sequence[Fold], rules: ValidationRules, make_model: ModelFactory,
    params: RobustnessParams, *, exp_dir: str | Path | None = None, log_config: dict | None = None,
    target: str = "target", lags: int = 12, min_n: int = 10,
) -> TestResult:
    """The ablation model trained and walked forward on labels shuffled within date
    (`shuffle_within_date`, seed params.permutation_seed). The verdict IC is the OOF prediction against
    the SHUFFLED target: features carry no information about it by construction, so any IC is chance or
    a leak in the pipeline. (Against the true labels a model fitted on noise can still split on a real
    factor with a random sign and show a consistent IC by chance; that IC is reported, not judged.)
    pass: `permutation_ok` with params.max_shuffled_ic / max_shuffled_tstat. Logged as one trial."""
    from ltforecast.validation.runner import walk_forward

    name = "permutation"
    cond = f"shuffled-label |mean IC| < {params.max_shuffled_ic} OR |NW t| < {params.max_shuffled_tstat}"
    shuffled = shuffle_within_date(frame, params.permutation_seed, target)
    before = _trials(exp_dir)
    oof = walk_forward(make_model, shuffled, folds, rules, target=target)
    s = oof_ic(oof, shuffled.select(*KEYS, target), target=target, lags=lags, min_n=min_n)
    t = oof_ic(oof, frame.select(*KEYS, target), target=target, lags=lags, min_n=min_n)
    n = _log(exp_dir, "robustness/permutation",
             {"kind": "robustness", "notes": "robustness", "test": name, "target": target,
              "shuffle_seed": params.permutation_seed, "folds": [f.name for f in folds]} | (log_config or {}), s)
    numbers = {"mean_ic": s["mean_ic"], "nw_tstat": s["nw_tstat"], "n_months": s["n_months"],
               "true_label_mean_ic": t["mean_ic"], "true_label_nw_tstat": t["nw_tstat"],
               "seed": params.permutation_seed, "trials_before": before, "trials_after": _trials(exp_dir),
               "new_trials": n or 0}
    detail = (f"shuffled-label IC {_f(s['mean_ic'])} (NW t {_f(s['nw_tstat'], '.2f')}, {s['n_months']} months); "
              f"against the true labels {_f(t['mean_ic'])} (t {_f(t['nw_tstat'], '.2f')}, reported only).")
    if not s["n_months"]:
        return _not_run(name, cond, "no OOF month with enough names.", numbers)
    return _verdict(name, permutation_ok(s["mean_ic"], s["nw_tstat"], params.max_shuffled_ic,
                                         params.max_shuffled_tstat), cond, numbers, detail)


# 6. feature shift ----------------------------------------------------------------------------------


def _shift_defaults() -> dict:
    """The Phase 3 shift-test thresholds (`leakage.shift_test` defaults, as `steps.run_features` uses)."""
    from ltforecast.features.leakage import shift_test

    p = inspect.signature(shift_test).parameters
    return {k: p[k].default for k in ("lags", "min_n", "min_gain", "min_tstat")}


def feature_shift(ev: pl.DataFrame, shift_table: pl.DataFrame | None, *, pred: str = "pred",
                  target: str = "target", **thresholds: Any) -> TestResult:
    """Plan 3.3 at model level: `leakage.shift_test` on the OOF `pred` (the same stock's prediction one
    month earlier vs the current one, both against the label at t), with the Phase 3 thresholds
    (`thresholds` override lags / min_n / min_gain / min_tstat). `shift_table`: the Phase 3 per-feature
    result (data/reports/feature_shift_test.csv); None when it is missing.
    pass: pred not flagged and no feature flagged. Missing CSV: fail if pred is flagged, else not_run."""
    from ltforecast.features.leakage import shift_test

    name = "feature_shift"
    cond = "the month-old prediction is not clearly better than the current one, and no feature is flagged (Phase 3)"
    th = _shift_defaults() | thresholds
    res = shift_test(ev.select(*KEYS, pred, target), [pred], target, **th).row(0, named=True)
    flagged_features = (shift_table.filter(pl.col("flagged"))["feature"].to_list()
                        if shift_table is not None and shift_table.height else [])
    numbers = {"pred": res, "thresholds": th,
               "n_features_tested": None if shift_table is None else shift_table.height,
               "n_features_flagged": None if shift_table is None else len(flagged_features),
               "features_flagged": flagged_features}
    detail = (f"pred IC {_f(res['ic'])} vs month-old {_f(res['ic_shifted'])}: gain {_f(res['gain'])} "
              f"(t {_f(res['gain_tstat'], '.2f')}; flag needs >= {th['min_gain']} and t >= {th['min_tstat']}), "
              f"{'FLAGGED' if res['flagged'] else 'not flagged'}; ")
    if shift_table is None:
        detail += "Phase 3 feature_shift_test.csv missing (run `ltforecast features`)."
        if res["flagged"]:
            return TestResult(name, "fail", cond, numbers, detail)
        return _not_run(name, cond, detail, numbers)
    detail += (f"Phase 3: {len(flagged_features)} of {shift_table.height} features flagged"
               + (f" ({', '.join(flagged_features)})." if flagged_features else "."))
    return _verdict(name, not res["flagged"] and not flagged_features, cond, numbers, detail)


# 7. alternative benchmarks -------------------------------------------------------------------------


def ew_excess(fwd: str = FWD) -> pl.Expr:
    """Log excess return vs the equal-weight universe: log(1 + fwd) - log(1 + mean fwd of the date's
    rows with a return). The frame must hold the whole universe of each date."""
    return (pl.col(fwd) + 1).log() - (pl.col(fwd).mean().over("date") + 1).log()


def sector_neutral_excess(excess: str = OUTCOME, sector: str = "sector", min_names: int = 5) -> pl.Expr:
    """`excess` minus the mean `excess` of its (date, sector) group; groups with fewer than `min_names`
    rows with an excess (or a null sector) use the date mean instead."""
    grp = ["date", sector]
    n = pl.col(excess).count().over(grp)
    ref = (pl.when(pl.col(sector).is_not_null() & (n >= min_names)).then(pl.col(excess).mean().over(grp))
           .otherwise(pl.col(excess).mean().over("date")))
    return pl.col(excess) - ref


def _bench_view(ev: pl.DataFrame, outcome: str, criteria: Any, *, pred: str, target: str, prob_bins: int,
                min_bin_rows: int, lags: int, n_deciles: int, min_n: int) -> dict:
    rep = M.evaluate(ev, pred=pred, target=target, ret=outcome, lags=lags, n_deciles=n_deciles, min_n=min_n)
    c1, c2 = M.check_criteria(rep, criteria)[:2]
    out = {"mean_ic": rep["ic"]["mean_ic"], "nw_tstat": rep["ic"]["nw_tstat"],
           "pct_positive_years": rep["pct_positive_years"], "mean_spread": rep["mean_spread"],
           "top_decile_mean_excess": rep["deciles"]["mean_ret"][-1] if rep["deciles"].height else None,
           "criterion_1": c1.status, "criterion_2": c2.status, "prob_calibration_gap": None}
    if {"prob", "prob_calibrated"} <= set(ev.columns):
        cal = ev.filter(pl.col("prob_calibrated").fill_null(False)).with_columns(
            pl.when(pl.col(outcome).is_null()).then(None).otherwise((pl.col(outcome) > 0).cast(pl.Float64)).alias("_beat"))
        out["prob_calibration_gap"] = M.max_calibration_gap(M.calibration_table(cal, "prob", "_beat", prob_bins),
                                                            min_bin_rows)
    return out


def alt_benchmarks(ev: pl.DataFrame, criteria: Any, params: RobustnessParams, *, pred: str = "pred",
                   target: str = "target", outcome: str = OUTCOME, fwd: str = FWD, sector: str = "sector",
                   prob_bins: int = 10, min_bin_rows: int = 100, lags: int = 12, n_deciles: int = 10,
                   min_n: int = 10) -> TestResult:
    """Criteria 1 (IC) and 2 (positive spread years) under three benchmarks: cap-weighted (the labels:
    IC vs `target`, spreads of `outcome`), equal-weight (`ew_excess`) and sector-neutral
    (`sector_neutral_excess`, params.min_sector_names). Also reported: the P(beat) calibration gap
    (calibrated rows, beat = excess > 0) and the top-decile mean excess.
    pass: for both alternatives, criteria 1 and 2 have the cap-weighted verdicts and the mean IC has
    its sign. Rank IC is invariant to a per-date benchmark shift, so EW can only move level-based
    numbers (spread levels are shift-invariant too; P(beat) and the top-decile excess are not)."""
    name = "alt_benchmarks"
    cond = ("criteria 1 and 2 reach the cap-weighted verdicts and the IC sign is unchanged under the "
            "equal-weight and the sector-neutral benchmark")
    df = ev.with_columns(ew_excess(fwd).alias("_ex_ew"),
                         sector_neutral_excess(outcome, sector, params.min_sector_names).alias("_ex_sn"))
    kw = {"pred": pred, "prob_bins": prob_bins, "min_bin_rows": min_bin_rows, "lags": lags, "n_deciles": n_deciles,
          "min_n": min_n}
    views = {"cap_weighted": _bench_view(df, outcome, criteria, target=target, **kw),
             "equal_weight": _bench_view(df, "_ex_ew", criteria, target="_ex_ew", **kw),
             "sector_neutral": _bench_view(df, "_ex_sn", criteria, target="_ex_sn", **kw)}
    base = views["cap_weighted"]
    if not _finite(base["mean_ic"]):
        return _not_run(name, cond, "no cap-weighted IC month.", {"views": views})
    changed = []
    for v in ("equal_weight", "sector_neutral"):
        x = views[v]
        if x["criterion_1"] != base["criterion_1"]:
            changed.append(f"{v}: criterion 1 {base['criterion_1']} -> {x['criterion_1']}")
        if x["criterion_2"] != base["criterion_2"]:
            changed.append(f"{v}: criterion 2 {base['criterion_2']} -> {x['criterion_2']}")
        if not (_finite(x["mean_ic"]) and np.sign(x["mean_ic"]) == np.sign(base["mean_ic"])):
            changed.append(f"{v}: IC sign {_f(base['mean_ic'])} -> {_f(x['mean_ic'])}")
    numbers = {"cap_weighted_ic": base["mean_ic"], "equal_weight_ic": views["equal_weight"]["mean_ic"],
               "sector_neutral_ic": views["sector_neutral"]["mean_ic"], "n_changed": len(changed),
               "views": views, "changed": changed,
               "note": "rank IC is invariant to a per-date benchmark shift: EW changes level-based numbers only"}
    detail = "; ".join(f"{v}: IC {_f(x['mean_ic'])} (t {_f(x['nw_tstat'], '.2f')}), spread positive in "
                       f"{_f(x['pct_positive_years'], '.0%')} of years, P(beat) gap {_f(x['prob_calibration_gap'], '.3f')}"
                       for v, x in views.items()) + "."
    if changed:
        detail = "changed: " + "; ".join(changed) + ". " + detail
    return _verdict(name, not changed, cond, numbers, detail)


# 8. portfolio --------------------------------------------------------------------------------------


def annual_portfolios(scores: pl.DataFrame, labels: pl.DataFrame, *, top_fraction: float, cost: float,
                      score: str = "score") -> pl.DataFrame:
    """Annually rebalanced equal-weight top portfolios, one cohort per rebalance calendar month.

    `scores` (date, security_id, `score`): the top floor(n x top_fraction) names (at least 1; ties by
    security_id) of each date by `score`. `labels` (date, security_id, fwd_ret_12m, bench_ret_12m): the
    date's universe rows. SIMPLE returns, held 12 months:
      gross        = mean fwd_ret_12m of the portfolio names that have one;
      turnover     = 1 - |P_t & P_prev| / |P_t|, P_prev = the cohort's previous portfolio (first = 1);
      net          = gross - 2 x cost x turnover (one-way `cost` on the bought and on the sold weight);
      excess_cap   = net - bench_ret_12m (cap-weighted universe);
      excess_ew    = net - mean fwd_ret_12m of the date's universe rows (equal-weight universe).
    Columns: cohort (month 1-12), date, n_names, gross, turnover, net, bench_cap, bench_ew, excess_cap,
    excess_ew. Sorted by cohort, date."""
    s = scores.select(*KEYS, pl.col(score).cast(pl.Float64)).filter(pl.col(score).is_finite()).sort(*KEYS)
    k = (pl.len().over("date") * top_fraction + 1e-9).floor().clip(lower_bound=1)
    top = s.filter((-pl.col(score)).rank("ordinal").over("date") <= k).select(*KEYS)
    dates = (top.select("date").unique().sort("date")
             .with_columns(pl.col("date").dt.month().cast(pl.Int64).alias("cohort"))
             .with_columns(pl.col("date").shift(1).over("cohort").alias("prev")))
    overlap = (
        top.join(dates, on="date")
        .join(top.rename({"date": "prev"}).with_columns(pl.lit(1).alias("_in_prev")), on=["prev", "security_id"],
              how="left")
        .group_by("date")
        .agg(pl.len().alias("n_names"), pl.col("_in_prev").sum().alias("_overlap"))
    )
    bench = labels.group_by("date").agg(pl.col(BENCH).drop_nulls().first().alias("bench_cap"),
                                        pl.col(FWD).mean().alias("bench_ew"))
    gross = top.join(labels.select(*KEYS, FWD), on=list(KEYS), how="left").group_by("date").agg(
        pl.col(FWD).mean().alias("gross"))
    return (
        dates.join(overlap, on="date").join(gross, on="date", how="left").join(bench, on="date", how="left")
        .with_columns(pl.when(pl.col("prev").is_null()).then(1.0)
                      .otherwise(1.0 - pl.col("_overlap") / pl.col("n_names")).alias("turnover"))
        .with_columns((pl.col("gross") - 2 * cost * pl.col("turnover")).alias("net"))
        .with_columns((pl.col("net") - pl.col("bench_cap")).alias("excess_cap"),
                      (pl.col("net") - pl.col("bench_ew")).alias("excess_ew"))
        .select("cohort", "date", "n_names", "gross", "turnover", "net", "bench_cap", "bench_ew", "excess_cap",
                "excess_ew")
        .sort("cohort", "date")
    )


def portfolio(scores: pl.DataFrame, labels: pl.DataFrame, params: RobustnessParams, *, cost: float,
              score: str = "score", model: str = "ensemble") -> TestResult:
    """`annual_portfolios`; per cohort the means over its years of excess_cap, excess_ew and turnover
    (the first year's turnover of 1 included), then the plain mean over the cohorts (each rebalance
    month weighs the same). pass: mean net excess > 0 vs both benchmarks AND mean turnover <=
    params.max_annual_turnover. The January cohort's per-year table is reported (else the first cohort)."""
    name = "portfolio"
    cond = (f"mean annual net excess > 0 vs the cap-weighted AND the equal-weight universe, and mean one-way "
            f"turnover <= {params.max_annual_turnover:.0%}")
    tab = annual_portfolios(scores, labels, top_fraction=params.portfolio_top_fraction, cost=cost, score=score)
    if tab.is_empty():
        return _not_run(name, cond, "no rebalance date.")
    per = (tab.group_by("cohort").agg(pl.col("excess_cap").mean(), pl.col("excess_ew").mean(),
                                      pl.col("turnover").mean(), pl.len().alias("n_years")).sort("cohort"))
    m = {c: float(per[c].mean()) if per[c].drop_nulls().len() else math.nan
         for c in ("excess_cap", "excess_ew", "turnover")}
    show = 1 if 1 in per["cohort"].to_list() else int(per["cohort"][0])
    numbers = {"model": model, "top_fraction": params.portfolio_top_fraction, "cost_one_way": cost,
               "mean_excess_cap": m["excess_cap"], "mean_excess_ew": m["excess_ew"], "mean_turnover": m["turnover"],
               "n_cohorts": per.height, "cohorts": per, "cohort_shown": show,
               "per_year": tab.filter(pl.col("cohort") == show).drop("cohort")}
    ok = (_finite(m["excess_cap"]) and m["excess_cap"] > 0 and _finite(m["excess_ew"]) and m["excess_ew"] > 0
          and _finite(m["turnover"]) and m["turnover"] <= params.max_annual_turnover + M._EPS)
    detail = (f"{model} rank, top {params.portfolio_top_fraction:.0%}, {per.height} staggered cohorts: mean net "
              f"excess {_f(m['excess_cap'], '.2%')} vs cap-weighted, {_f(m['excess_ew'], '.2%')} vs equal-weight, "
              f"mean one-way turnover {_f(m['turnover'], '.0%')} ({cost * 1e4:.0f} bps one way).")
    return _verdict(name, ok, cond, numbers, detail)


# 9. vendor swap ------------------------------------------------------------------------------------


def vendor_swap() -> TestResult:
    return _not_run("vendor_swap", "results survive a second data source", "single data vendor.")


# 10-12. TP/SL ----------------------------------------------------------------------------------------


def _hold_pair(k_tp: float | None, k_sl: float | None) -> bool:
    return k_tp is None and k_sl is None


def _rule_stats(ret: pl.DataFrame, crash_years: Sequence[int]) -> dict:
    from ltforecast.exits import max_drawdown, net_sharpe

    ex = ret.filter(~pl.col("date").dt.year().is_in(list(crash_years)))
    return {"sharpe": net_sharpe(ret), "max_dd": max_drawdown(ret), "sharpe_ex_crash": net_sharpe(ex),
            "n_days": ret.height}


def majority(cells: Sequence[Mapping[str, Any]], pair: str = "pair_sharpe", hold: str = "hold_sharpe"
             ) -> tuple[bool, int, int]:
    """(pair wins a strict majority, wins, cells counted): a cell counts when both Sharpes are finite;
    the pair wins it when its net Sharpe >= hold's."""
    counted = [c for c in cells if _finite(c.get(pair)) and _finite(c.get(hold))]
    wins = sum(1 for c in counted if c[pair] >= c[hold])
    return (bool(counted) and wins * 2 > len(counted)), wins, len(counted)


def tercile_codes(paths: Paths, col: str = "sigma") -> np.ndarray:
    """1..3: the tercile of `col` among the positions entered on the same date (ceil(average rank x 3 / n))."""
    e = paths.entries.select("date", pl.col(col).cast(pl.Float64))
    return e.select(((pl.col(col).rank("average").over("date") * 3 / pl.len().over("date")).ceil().clip(1, 3))
                    .cast(pl.Int64)).to_series().to_numpy()


def tpsl_by_regime(paths: Paths | None, rules: BarrierRules, k_tp: float | None, k_sl: float | None, params: RobustnessParams,
                   *, cost: float) -> TestResult:
    """The chosen fixed pair (`exits.fixed`, levels from `pipeline.level_ratios` on the entries' sigma)
    vs plain hold, on the same positions (finite hold return, as `select_pair`). Cells: each sub-period
    of params.sub_periods (positions by entry year) and each sigma tercile (per entry date); per cell
    `exits.portfolio_returns` of each rule -> net Sharpe and max drawdown, and the net Sharpe with the
    daily returns dated in params.crash_years removed. pass: the pair's Sharpe >= hold's in a strict
    majority of the cells (cells with an undefined Sharpe are not counted) AND also on the returns
    without the crash years. not_run when the chosen pair is hold."""
    from ltforecast.exits import fixed, hold, portfolio_returns
    from ltforecast.pipeline import level_ratios

    name = "tpsl_by_regime"
    crash = ", ".join(str(y) for y in params.crash_years)
    cond = (f"the pair's net Sharpe >= hold's in a majority of sub-period and sigma-tercile cells, also with "
            f"the {crash} returns removed")
    if _hold_pair(k_tp, k_sl):
        return _not_run(name, cond, "hold chosen (no TP/SL pair to test).")
    sigma = paths.entries["sigma"].cast(pl.Float64).to_numpy()
    tp, sl = level_ratios(sigma, k_tp, k_sl, rules)
    pair_x, hold_x = fixed(paths, tp, sl), hold(paths)
    known = np.isfinite(hold_x[1])
    years = paths.entries["date"].dt.year().to_numpy()
    terc = tercile_codes(paths)
    masks = [(f"{a}-{b}", (years >= a) & (years <= b)) for a, b in params.sub_periods]
    masks += [(f"sigma tercile {t}", terc == t) for t in (1, 2, 3)]
    cells = []
    for label, m in masks:
        m = m & known
        row = {"cell": label, "n_positions": int(m.sum())}
        if m.any():
            p = _rule_stats(portfolio_returns(m, paths, *pair_x, cost), params.crash_years)
            h = _rule_stats(portfolio_returns(m, paths, *hold_x, cost), params.crash_years)
            row |= {"pair_sharpe": p["sharpe"], "hold_sharpe": h["sharpe"], "pair_max_dd": p["max_dd"],
                    "hold_max_dd": h["max_dd"], "pair_sharpe_ex_crash": p["sharpe_ex_crash"],
                    "hold_sharpe_ex_crash": h["sharpe_ex_crash"], "n_days": p["n_days"]}
        cells.append(row)
    ok_all, w_all, n_all = majority(cells)
    ok_ex, w_ex, n_ex = majority(cells, "pair_sharpe_ex_crash", "hold_sharpe_ex_crash")
    # crash years are removed by RETURN date: absent = no daily return of any position dated in that year
    ret_years = set(portfolio_returns(known, paths, *hold_x, cost)["date"].dt.year().unique().to_list())
    absent = [y for y in params.crash_years if y not in ret_years]
    numbers = {"k_tp": k_tp, "k_sl": k_sl, "cells": cells, "wins": w_all, "counted": n_all, "wins_ex_crash": w_ex,
               "counted_ex_crash": n_ex, "crash_years": list(params.crash_years), "crash_years_absent": absent,
               "uncounted_cells": [c["cell"] for c in cells if not (_finite(c.get("pair_sharpe"))
                                                                    and _finite(c.get("hold_sharpe")))]}
    detail = (f"pair (k_tp={k_tp}, k_sl={k_sl}) beats or matches hold in {w_all} of {n_all} cells; without "
              f"{crash}: {w_ex} of {n_ex}"
              + (f" (no return dated in {', '.join(map(str, absent))}: removing it changes nothing)" if absent else "")
              + ".")
    if n_all == 0:
        return _not_run(name, cond, "no cell with a defined Sharpe. " + detail, numbers)
    return _verdict(name, ok_all and ok_ex, cond, numbers, detail)


def tpsl_gap_risk(paths: Paths | None, rules: BarrierRules, *, base_verdict: str, base_pair: tuple, cost: float,
                  params: RobustnessParams, select: Callable[..., ExitSelection] | None = None,
                  base_holdout: Mapping[str, Any] | None = None) -> TestResult:
    """Gap risk (plan 7, DESIGN_710 B.11) on the FROZEN chosen pair (k_tp, k_sl) of the train run.

    `exits.select_pair` is run on the same OOF positions with the grid restricted to that one pair
    (plus hold, always in the table), so `exits.holdout_verdict` must pick it on every held-out fold:
    the Sharpe / drawdown / Newey-West gate of the train verdict applied to the deployed levels.
    Twice: as trained (stops filled at their level, 1x costs) and stressed (every stop filled at the
    next trading day's open, stop_fill="next_open", and params.gap_risk_cost_multiplier x costs).
    pass: the two verdicts (exit_orders vs risk_reference) are equal. Both sides are the same
    statistic; the train run's `base_verdict` (leave one fold out over the whole re-selection) is a
    different one and is reported only.

    Information only (never decides): the full grid re-selected under the stress (`select`, default
    `exits.select_pair`), its verdict and pick, and `stop_dropped` (the frozen pair has a stop but the
    stressed re-pick has none). Trailing / signal variants are skipped and nothing is logged.
    not_run when the chosen pair is hold or there are fewer folds than select_pair needs."""
    from ltforecast.exits import select_pair
    from ltforecast.validation.experiments import MIN_SELECTION_FOLDS

    name = "tpsl_gap_risk"
    mult = params.gap_risk_cost_multiplier
    k_tp, k_sl = base_pair
    cond = (f"the chosen pair's held-out verdict vs hold is unchanged with stops filled at the next open "
            f"and {mult:g}x costs")
    if _hold_pair(k_tp, k_sl):
        return _not_run(name, cond, "hold chosen (no TP/SL pair to test).")
    folds = paths.entries["fold"].unique().to_list()
    if len(folds) < MIN_SELECTION_FOLDS:  # select_pair's own minimum (the train run needed it too)
        return _not_run(name, cond, f"{len(folds)} fold(s): select_pair needs {MIN_SELECTION_FOLDS}.")
    frozen = dataclasses.replace(rules, k_tp=(k_tp,), k_sl=(k_sl,))
    kw = {"k_trail": (), "signal_days": None}
    as_trained = select_pair(paths, frozen, cost=cost, **kw)
    stressed = select_pair(paths, frozen, cost=cost * mult, stop_fill="next_open", **kw)
    full = (select or select_pair)(paths, rules, cost=cost * mult, stop_fill="next_open", **kw)
    stop_dropped = k_sl is not None and full.k_sl is None
    numbers = {"pair": [k_tp, k_sl], "frozen_verdict": as_trained.verdict, "frozen_holdout": as_trained.holdout,
               "frozen_stressed_verdict": stressed.verdict, "frozen_stressed_holdout": stressed.holdout,
               "cost_one_way": cost, "stressed_cost_one_way": cost * mult,
               "base_verdict": base_verdict, "base_holdout": dict(base_holdout or {}),
               "stressed_verdict": full.verdict, "stressed_pair": [full.k_tp, full.k_sl],
               "stressed_holdout": full.holdout, "stop_dropped": stop_dropped,
               "frozen_matches_train": as_trained.verdict == base_verdict}
    flip = as_trained.verdict != stressed.verdict

    def nw(h: Mapping[str, Any] | None) -> str:
        return "" if not h else f" (held-out NW t {_f(h.get('nw_tstat'), '.2f')})"

    detail = (f"pair (k_tp={k_tp}, k_sl={k_sl}) vs hold: {as_trained.verdict}{nw(as_trained.holdout)} -> "
              f"{stressed.verdict}{nw(stressed.holdout)} under next-open stop fills and "
              f"{cost * mult * 1e4:.0f} bps one way. "
              + ("" if as_trained.verdict == base_verdict else
                 f"Note: the pair's own verdict ({as_trained.verdict}) differs from the train run's {base_verdict} "
                 f"(leave one fold out over the whole grid). ")
              + "Information only: the full grid re-selected under the "
              f"stress picks k_tp={full.k_tp}, k_sl={full.k_sl} ({full.verdict}; train run {base_verdict})"
              + ("; the stressed re-pick drops the stop" if stop_dropped else "") + ".")
    return _verdict(name, not flip, cond, numbers, ("FLIPPED: " if flip else "") + detail)


def _grid_index(grid: Sequence[float | None], k: float | None) -> int | None:
    for i, g in enumerate(grid):
        if (g is None and k is None) or (g is not None and k is not None and math.isclose(g, k)):
            return i
    return None


def neighbours(grid_tp: Sequence[float | None], grid_sl: Sequence[float | None], k_tp: float | None,
               k_sl: float | None) -> list[tuple[float | None, float | None]]:
    """The pairs one grid step (in config order; None = "no barrier" sits at its place in the list,
    normally last) from (k_tp, k_sl) in k_tp and/or k_sl, the pair itself excluded."""
    i, j = _grid_index(grid_tp, k_tp), _grid_index(grid_sl, k_sl)
    if i is None or j is None:
        raise ValueError(f"pair ({k_tp}, {k_sl}) is not on the grid {list(grid_tp)} x {list(grid_sl)}")
    return [(grid_tp[a], grid_sl[b]) for a in range(max(i - 1, 0), min(i + 2, len(grid_tp)))
            for b in range(max(j - 1, 0), min(j + 2, len(grid_sl))) if (a, b) != (i, j)]


def tpsl_neighbours(summary: Sequence[Mapping[str, Any]], grid_tp: Sequence[float | None],
                    grid_sl: Sequence[float | None], k_tp: float | None, k_sl: float | None,
                    params: RobustnessParams) -> TestResult:
    """Smoothness of the TP/SL choice: `summary` rows (k_tp, k_sl, mean_sharpe; `ExitSelection.summary`
    or the train report's exits.summary) of the +-1 grid-step neighbours (`neighbours`) vs the chosen
    pair. pass: every neighbour's mean net Sharpe within params.max_neighbour_sharpe_gap of the chosen
    pair's, OR the chosen pair is hold."""
    name = "tpsl_neighbours"
    gap = params.max_neighbour_sharpe_gap
    cond = f"every +-1 grid step neighbour's mean net Sharpe within {gap} of the chosen pair's, or hold chosen"
    if _hold_pair(k_tp, k_sl):
        return TestResult(name, "pass", cond, {"k_tp": None, "k_sl": None}, "hold chosen: nothing to compare.")

    def sharpe(a, b):
        for r in summary:
            if _grid_index([r["k_tp"]], a) == 0 and _grid_index([r["k_sl"]], b) == 0:
                return r["mean_sharpe"]
        return None

    own = sharpe(k_tp, k_sl)
    rows = []
    for a, b in neighbours(grid_tp, grid_sl, k_tp, k_sl):
        s = sharpe(a, b)
        d = s - own if _finite(s) and _finite(own) else None
        rows.append({"k_tp": a, "k_sl": b, "mean_sharpe": s, "diff": d, "within": d is not None and abs(d) <= gap + M._EPS})
    numbers = {"k_tp": k_tp, "k_sl": k_sl, "mean_sharpe": own, "neighbours": rows}
    if not _finite(own):
        return _not_run(name, cond, "the chosen pair has no mean Sharpe in the exits summary.", numbers)
    bad = [r for r in rows if not r["within"]]
    worst = max(rows, key=lambda r: abs(r["diff"]) if r["diff"] is not None else math.inf, default=None)
    detail = (f"chosen (k_tp={k_tp}, k_sl={k_sl}) mean Sharpe {_f(own, '.3f')}; {len(rows)} neighbours, "
              f"{len(bad)} off by more than {gap}"
              + (f"; largest gap ({worst['k_tp']}, {worst['k_sl']}) {_f(worst['diff'], '+.3f')}" if worst else "") + ".")
    return _verdict(name, not bad, cond, numbers, detail)


# orchestration -------------------------------------------------------------------------------------


@dataclass
class RobustnessData:
    """What `run_all` reads (dev rows only). ev: forecast OOF joined with the dev labels, `sector`
    (features table) and raw `log_mcap` (features_raw)."""

    inputs: Any                      # pipeline.Inputs
    forecast: pl.DataFrame
    ev: pl.DataFrame
    state: dict
    train_report: dict | None
    b2_oof: pl.DataFrame | None
    shift_table: pl.DataFrame | None
    active: str


def load_data(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, *, out_dir: Path | str | None = None
              ) -> RobustnessData:
    """Inputs (`pipeline.load_inputs`: dev rows, the train folds), the OOF forecast and train_state.json
    of the run (`pipeline.run_paths(store, out_dir)`; `check_train_state` refuses a stale state), the
    B2 OOF, the train report, the Phase 3 shift-test CSV (data/reports) and the active model."""
    from ltforecast.models.deploy import read_deployment
    from ltforecast.pipeline import check_train_state, load_inputs, reports_dir, run_paths

    rp = run_paths(store, out_dir)
    state_path = rp.oof / "train_state.json"
    fc_path = rp.oof / "forecast.parquet"
    if not state_path.exists() or not fc_path.exists():
        raise FileNotFoundError(f"{rp.oof} has no train outputs: run `ltforecast train` first")
    state = json.loads(state_path.read_text())
    inp = load_inputs(store, cfg, mcfg, catalog)
    check_train_state(state, mcfg, inp.through)
    fc = pl.read_parquet(fc_path).filter(pl.col("date") <= inp.through)
    ev = (fc.join(inp.labels, on=list(KEYS), how="left")
          .join(inp.frame.select(*KEYS, "sector"), on=list(KEYS), how="left")
          .join(inp.features_raw.select(*KEYS, "log_mcap"), on=list(KEYS), how="left"))
    rep_path = rp.reports / "train_report.json"
    b2_path = rp.oof / "b2_composite.parquet"
    shift_path = reports_dir(store) / "feature_shift_test.csv"
    return RobustnessData(
        inputs=inp, forecast=fc, ev=ev, state=state,
        train_report=json.loads(rep_path.read_text()) if rep_path.exists() else None,
        b2_oof=pl.read_parquet(b2_path) if b2_path.exists() else None,
        shift_table=pl.read_csv(shift_path) if shift_path.exists() else None,
        active=read_deployment(store).active,
    )


def _active_scores(data: RobustnessData) -> tuple[pl.DataFrame, str]:
    """(date, security_id, score) of the active model's OOF rank and the model's name. b2: the per-date
    percentile of the B2 OOF; ensemble (and "none", which deploys nothing: the ensemble is then tested
    as the candidate) the forecast rank_pct."""
    if data.active == "b2":
        if data.b2_oof is None:
            raise FileNotFoundError("active model is b2 but models/oof/b2_composite.parquet is missing")
        from ltforecast.pipeline import rank_pct

        b2 = data.b2_oof.join(data.forecast.select("date").unique(), on="date", how="semi")
        return b2.select(*KEYS, rank_pct("pred").alias("score")), "b2"
    label = "ensemble" if data.active == "ensemble" else "ensemble (active model: none)"
    return data.forecast.select(*KEYS, pl.col("rank_pct").alias("score")), label


def _exit_paths(data: RobustnessData, cfg: Config, mcfg: ModelConfig) -> Paths:
    """Top-quintile OOF positions and their price paths, exactly as `pipeline.train` step 7 builds them."""
    from ltforecast.exits import exit_entries, position_paths

    inp = data.inputs
    horizon = cfg.labels.horizons[cfg.labels.barriers.horizon]
    sigma = data.forecast.select("security_id", "date", pl.col("sigma_hat").alias("sigma"))
    ent = exit_entries(data.forecast, sigma, mcfg.levels.top_fraction)
    return position_paths(inp.prices, ent, inp.delist, inp.calendar, horizon, stale_days=cfg.labels.stale_price_days)


def _exit_summary(data: RobustnessData, paths: Callable[[], Paths], cfg: Config, cost: float) -> list[dict]:
    """The exits summary of the train run (train_report.json exits.summary), else recomputed with
    `exits.select_pair` on the OOF positions (not logged: the train run already counted those trials)."""
    rep = data.train_report or {}
    summary = (rep.get("exits") or {}).get("summary")
    if summary:
        return list(summary)
    from ltforecast.exits import select_pair

    return select_pair(paths(), cfg.labels.barriers, cost=cost, k_trail=()).summary.to_dicts()


def run_all(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, *, only: Sequence[str] | None = None,
            out_dir: Path | str | None = None, make_factory: FactoryMaker | None = None,
            data: RobustnessData | None = None) -> list[TestResult]:
    """Run the twelve tests (or the names in `only`, in TEST_NAMES order) and return their results.

    The ablation / permutation model is one LightGBM (seed mcfg.lgbm.seeds[0]) at the winner params of
    train_state.json (a --fast train stores its fast params; `check_train_state` requires the same fast
    flag), walked forward on the train folds; `make_factory` replaces it (tests). Trials go to
    mcfg.experiments_dir. A test that raises is recorded as not_run with the error, so one broken test
    never hides the others."""
    from ltforecast.models.lgbm import LGBMParams

    names = [n for n in TEST_NAMES if only is None or n in set(only)]
    unknown = sorted(set(only or ()) - set(TEST_NAMES))
    if unknown:
        raise ValueError(f"unknown robustness tests {unknown}; known: {list(TEST_NAMES)}")
    data = data or load_data(store, cfg, mcfg, catalog, out_dir=out_dir)
    p, inp, ev, state = mcfg.robustness, data.inputs, data.ev, data.state
    lags, n_dec = mcfg.metrics.nw_lags, mcfg.metrics.n_deciles
    cost = mcfg.costs_bps / 1e4
    barriers = cfg.labels.barriers
    k_tp, k_sl = state.get("k_tp"), state.get("k_sl")
    lgbm_params = LGBMParams(**state["lgbm_params"]) if state.get("lgbm_params") else mcfg.lgbm.params
    seed = mcfg.lgbm.seeds[0]
    make_factory = make_factory or lgbm_factory(lgbm_params, seed)
    log_cfg = {"lgbm": dataclasses.asdict(lgbm_params), "seed": seed, "fast": mcfg.fast}
    cols = catalog.model_columns()
    paths_cache: dict[str, Paths] = {}

    def paths() -> Paths:
        if "p" not in paths_cache:
            paths_cache["p"] = _exit_paths(data, cfg, mcfg)
        return paths_cache["p"]

    def scores_and_model():
        return _active_scores(data)

    tests: dict[str, Callable[[], TestResult]] = {
        "sub_periods": lambda: sub_periods(ev, p, lags=lags, min_n=p.min_ic_names),
        "size_terciles": lambda: size_terciles(ev, lags=lags, min_n=p.min_ic_names),
        "sectors": lambda: sectors(ev, p, n_buckets=n_dec, lags=lags, min_n=p.min_ic_names),
        "family_ablation": lambda: family_ablation(
            inp.frame, inp.folds, mcfg.validation, family_columns(catalog), cols, make_factory, p,
            exp_dir=mcfg.experiments_dir, log_config=log_cfg, lags=lags,
            report_only={"sector_relative": catalog.sector_relative_names()}),
        "permutation": lambda: permutation(
            inp.frame, inp.folds, mcfg.validation, make_factory(cols), p, exp_dir=mcfg.experiments_dir,
            log_config=log_cfg | {"n_cols": len(cols)}, lags=lags),
        "feature_shift": lambda: feature_shift(ev, data.shift_table),
        "alt_benchmarks": lambda: alt_benchmarks(
            ev, mcfg.criteria, p, prob_bins=mcfg.metrics.prob_bins, min_bin_rows=mcfg.calibration.min_bin_rows,
            lags=lags, n_deciles=n_dec),
        "portfolio": lambda: (lambda s: portfolio(s[0], inp.labels, p, cost=cost, model=s[1]))(scores_and_model()),
        "vendor_swap": vendor_swap,
        "tpsl_by_regime": lambda: tpsl_by_regime(None if _hold_pair(k_tp, k_sl) else paths(), barriers, k_tp, k_sl, p,
                                                 cost=cost),
        "tpsl_gap_risk": lambda: tpsl_gap_risk(None if _hold_pair(k_tp, k_sl) else paths(), barriers,
                                               base_verdict=state["verdict"],
                                               base_pair=(k_tp, k_sl), cost=cost, params=p,
                                               base_holdout=state.get("exit_holdout")),
        "tpsl_neighbours": lambda: tpsl_neighbours(
            [] if _hold_pair(k_tp, k_sl) else _exit_summary(data, paths, cfg, cost), barriers.k_tp, barriers.k_sl,
            k_tp, k_sl, p),
    }
    out = []
    for n in names:
        try:
            out.append(tests[n]())
        except Exception as e:  # noqa: BLE001 - recorded as not_run, listed under "What failed"
            out.append(_not_run(n, "see plan 7", f"error: {type(e).__name__}: {e}"))
    return out


# reports -------------------------------------------------------------------------------------------


def _scalar_numbers(numbers: Mapping[str, Any], limit: int = 6) -> str:
    """The first `limit` scalar entries of `numbers` for the markdown table (tables stay in the JSON)."""
    parts = []
    for k, v in numbers.items():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, np.integer)):
            parts.append(f"{k}={int(v)}")
        elif isinstance(v, (float, np.floating)):
            parts.append(f"{k}={_f(float(v))}")
        elif isinstance(v, str) and len(v) <= 24:
            parts.append(f"{k}={v}")
        if len(parts) >= limit:
            break
    return ", ".join(parts) or "-"


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def report_markdown(results: Sequence[TestResult], *, provenance: Mapping[str, Any] | None = None,
                    created_utc: str | None = None) -> str:
    """robustness.md: provenance (SYNTHETIC DATA stamp), one table row per test (name, result, pass
    condition, numbers), each test's detail, then "What failed": every fail and not_run with its reason."""
    prov = dict(provenance or {})
    lines = ["# Robustness and stress tests (plan section 7)", ""]
    if prov.get("synthetic"):
        lines += ["> **SYNTHETIC DATA.** These tests ran on simulated data: they check the machinery and say "
                  "nothing about real markets.", ""]
    src = "synthetic" if prov.get("synthetic") else ("real" if prov.get("synthetic") is False else "unknown")
    counts = {s: sum(r.status == s for r in results) for s in STATUSES}
    lines += [f"Data provenance: {src}" + (f" ({prov.get('source')})" if prov.get("source") else "") + ". "
              f"Development rows only (walk-forward OOF of `train`); no gap or holdout row was read.",
              f"Created {created_utc or dt.datetime.now(dt.UTC).isoformat(timespec='seconds')}. "
              f"{counts['pass']} pass, {counts['fail']} fail, {counts['not_run']} not run.", "",
              "| # | test | result | pass condition | numbers |", "|---|---|---|---|---|"]
    for i, r in enumerate(results, 1):
        lines.append(f"| {i} | {r.name} | {r.status.upper()} | {_cell(r.condition)} | {_cell(_scalar_numbers(r.numbers))} |")
    lines += ["", "## Details", ""]
    lines += [f"- **{r.name}** ({r.status}): {_cell(r.detail)}" for r in results]
    bad = [r for r in results if r.status != "pass"]
    lines += ["", "## What failed", ""]
    if bad:
        lines += [f"- **{r.name}** — {r.status.upper()}: {_cell(r.detail)} (condition: {_cell(r.condition)})" for r in bad]
    else:
        lines.append("Nothing: every test passed.")
    lines += ["", "Thresholds are pre-set in config/model.yaml `robustness` and never tuned. Full numbers: robustness.json."]
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_reports(store: Store, results: Sequence[TestResult], *, out_dir: Path | str | None = None,
                  provenance: Mapping[str, Any] | None = None, extra: Mapping[str, Any] | None = None
                  ) -> tuple[Path, Path]:
    """Write <reports>/robustness.json and robustness.md (reports = `pipeline.run_paths(store,
    out_dir).reports`, default data/reports), each atomically. `provenance` defaults to
    `pipeline.provenance(store)`. JSON: {created_utc, synthetic, provenance, counts, tests: [TestResult
    .to_json()], what_failed: [names], ...extra}. Returns (json path, md path)."""
    from ltforecast.pipeline import provenance as _prov
    from ltforecast.pipeline import run_paths

    prov = dict(provenance) if provenance is not None else _prov(store)
    created = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    rep = run_paths(store, out_dir).reports
    doc = {"created_utc": created, "synthetic": prov.get("synthetic"), "provenance": prov,
           "counts": {s: sum(r.status == s for r in results) for s in STATUSES},
           "tests": [r.to_json() for r in results],
           "what_failed": [r.name for r in results if r.status != "pass"]} | dict(extra or {})
    jpath, mpath = rep / "robustness.json", rep / "robustness.md"
    _atomic_write(jpath, json.dumps(M.to_jsonable(doc), indent=2, sort_keys=True, allow_nan=False) + "\n")
    _atomic_write(mpath, report_markdown(results, provenance=prov, created_utc=created))
    return jpath, mpath

"""Phase 9: the one-time evaluation on the locked holdout (plan 0 + 9, DESIGN_710 D).

`evaluate_holdout(store, cfg, mcfg, catalog, *, repo_dir)` runs once per data directory:
  1. lock: data/holdout/RESULT.json exists -> HoldoutAlreadyEvaluated (never overwritten or deleted by
     code). LABELS_OPENED.json without RESULT.json (a run that read the holdout labels and then died)
     is refused the same way: the holdout has been seen, so code never runs it again. Then the repository's
     experiment log (`prior_evaluations`): a row showing this holdout range was opened in ANY data directory
     (a rebuilt one included) refuses too; a synthetic rehearsal never blocks real data. Best effort: a
     fresh clone or a deleted runs.csv does not remember. Then `check_fast`: --fast model settings on
     non-synthetic data are refused unless allow_fast.
  2. freeze: src/, config/, pyproject.toml of `repo_dir` must be clean (else HoldoutRefused listing the
     files); model.yaml and universe.yaml must be tracked there and parse equal to the loaded configs.
     Recorded: commit, sha256 of both yaml files, the model-config hashes. Real data -> a local
     lightweight tag holdout-<YYYYMMDD> (never pushed), created only after every check below passed;
     synthetic (or unknown provenance) data -> no tag, and the record says why.
  3. labels complete: label_end_<primary> non-null on >= production.holdout_min_label_coverage of the
     holdout universe rows, and the last price date >= the last holdout date's label end; else
     HoldoutRefused with the date they will be complete. Reads only date, period and the non-null
     count of label_end (no label value).
  4. retrain on all dev rows: the train outputs must match (train_report git_commit == commit,
     train_report and train_state code_hash == experiments.code_hash of the frozen tree, train_state
     config hash / fast flag / dev data fingerprint), else HoldoutRefused("re-run train"). The commit
     alone cannot tell a run of uncommitted (since reverted) edits from a run of the committed code;
     the code hash can, so a missing or "unknown" one is refused too.
     models/final is reused only if its metadata matches commit, code hash, config hashes, dev
     fingerprint, trained_through == dev_end and dev-only periods; otherwise `pipeline.fit_final()`
     (dev rows only), whose metadata must then carry the frozen commit and code hash.
     Steps 1-4's checks are all read-only: nothing is written (no tag, no directory) before they pass.
  5. score the holdout month-ends with `pipeline.score` (full cross-sections; prices cut at the last
     holdout date). Then, and only then: LABELS_OPENED.json is created (exclusive), the HoldoutToken is
     issued and the holdout labels are read through `dataset.modeling_frame(periods=("holdout",))`.
     Every input that reads prices after a prediction date (barrier labels, exit paths) also comes after.
     Right after the marker (before the token): deployment.json = "none" (NOT DEPLOYED, decided_by
     holdout) and an experiment-log row OPENED_LOG_NAME with the data dir, so a run killed later leaves
     neither the train fallback active nor the opening unrecorded. An exception before RESULT.json writes
     holdout/ABORTED.json and a NOT DEPLOYED "aborted" decision (never a RESULT.json), then re-raises.
  6. evaluate with `pipeline.evaluate_forecast` (the train code: all six criteria via
     `metrics.check_criteria`, paired IC test vs B2 with metrics.nw_lags). B2 = the score's b2_score,
     B0 = 0. TP/SL: the FROZEN pair vs plain hold on the top fraction by prediction, 20 bps per side,
     no selection: `beats_hold` = pair net Sharpe > hold's AND pair max drawdown no worse AND the
     Newey-West t (exits.VERDICT_NW_LAGS) of the daily (pair - hold) net return >= exits.VERDICT_MIN_TSTAT
     (the walk-forward verdict's gate, applied to the single holdout window) only labels the levels EXIT
     ORDERS vs RISK REFERENCE; hit-probability calibration on barrier labels of the frozen pair built with
     the frozen sigma_hat. Criterion 6 itself is re-judged per plan 0 (`judge_tpsl`, CRIT6_PLAN: match or
     beat hold + calibrated; the hold pair passes by identity) in BOTH columns (walk-forward from
     train_report.json's exits / hit_calibration), and criterion 2 on 12-month holdout years from the
     holdout start (`holdout_year_blocks`, YEARS_NOTE), not calendar years. Each re-judged row keeps the
     train code's status as `original_status`.
  7. decide (`decide`, the rule quoted in RULE).
  8. write: RESULT.json FIRST (temp file + fsync + os.link: atomic and exclusive; losing a race raises
     HoldoutAlreadyEvaluated and writes nothing else), then data/holdout/forecast.parquet,
     data/reports/holdout_report.md, the experiment-log row (name "holdout", n_trials 0: nothing is
     selected) and `deploy.write_deployment(decided_by="holdout")`.

`post_holdout_token(store)` is the only other way to a HoldoutToken: it refuses (HoldoutLockedError)
unless RESULT.json exists, and is meant for `production.retrain` only.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import yaml

from ltforecast.dataset import KEYS, HoldoutLockedError, HoldoutToken, label_columns, modeling_frame
from ltforecast.validation.experiments import UNKNOWN as UNKNOWN_HASH
from ltforecast.validation.experiments import code_hash

if TYPE_CHECKING:
    from ltforecast.config import Config
    from ltforecast.features.catalog import Catalog
    from ltforecast.modelconfig import ModelConfig
    from ltforecast.store import Store

RESULT_FILE = "RESULT.json"
OPENED_FILE = "LABELS_OPENED.json"
ABORTED_FILE = "ABORTED.json"
OPENED_LOG_NAME = "holdout_labels_opened"   # experiment-log row written when the labels are opened
LOG_NAMES = ("holdout", OPENED_LOG_NAME)
PARTIAL_YEAR_MIN_MONTHS = 6   # a trailing holdout "year" shorter than this is left out of criterion 2
CRIT6_PLAN = ("Plan 0, criterion 6: \"TP/SL rules match or beat a plain 12-month hold on net Sharpe ratio and max "
              "drawdown, and P(TP hit first) is calibrated within +/-5 percentage points. If the rules don't beat "
              "holding, the levels are still shown, but labeled as risk reference levels rather than exit orders.\" "
              "So criterion 6 passes when the pair's net Sharpe >= hold's and its max drawdown is no worse (the "
              "hold pair matches hold by identity) and the hit probabilities are calibrated; the stricter "
              "beats-hold test (Newey-West t >= 2) only labels the levels EXIT ORDERS vs RISK REFERENCE.")
YEARS_NOTE = ("On the holdout a \"year\" of criterion 2 is a 12-month block counted from the holdout start (Nov -> "
              "Oct for the real holdout), not a calendar year; a block shorter than "
              f"{PARTIAL_YEAR_MIN_MONTHS} months (only the last can be) is left out unless no block is longer.")
FROZEN_PATHS = ("src", "config", "pyproject.toml")
DECISIONS = ("deploy_ensemble", "deploy_b2", "no_deploy")
DECISION_TO_ACTIVE = {"deploy_ensemble": "ensemble", "deploy_b2": "b2", "no_deploy": "none"}
TAG_PREFIX = "holdout-"
RULE = (
    "Plan 0: the system is working only if ALL six pre-registered criteria hold in walk-forward testing "
    "AND on the locked holdout. Plan 9.5 go / no-go: meets the criteria and beats B2 -> deploy the ML "
    "ensemble; beats B0 but not B2 -> deploy B2 (the factor composite); fails -> do not deploy. "
    "Operationally: all six criteria pass in walk-forward (train_report.json) AND on the holdout, AND the "
    "ensemble beats B2 on the holdout (paired IC test: positive mean difference, Newey-West t >= {t:g}) "
    "-> deploy_ensemble; else the ensemble beats B0 on the holdout (mean rank IC > 0 with Newey-West "
    "t >= {t:g}; B0's IC is exactly 0) -> deploy_b2; else no_deploy. " + CRIT6_PLAN
)
NO_RETEST = ("Do not tweak and re-test on the holdout: once the holdout has informed a change, it is no "
             "longer a holdout (plan 9.5).")


class HoldoutAlreadyEvaluated(RuntimeError):
    """The holdout has been evaluated (RESULT.json) or its labels were opened: it never runs again."""


class HoldoutRefused(RuntimeError):
    """A precondition of the holdout evaluation failed; nothing was written. `files` lists dirty
    paths (freeze check); `complete_on` is when the holdout labels will have matured (maturity check)."""

    def __init__(self, message: str, *, files: Sequence[str] = (), complete_on: dt.date | None = None):
        super().__init__(message)
        self.files = list(files)
        self.complete_on = complete_on


@dataclass(frozen=True)
class Decision:
    outcome: str      # one of DECISIONS
    active: str       # deploy.ACTIVE: ensemble | b2 | none
    reason: str
    rule: str


@dataclass(frozen=True)
class Freeze:
    repo_dir: str
    commit: str
    model_yaml_sha256: str
    universe_yaml_sha256: str
    model_config_hash: str
    effective_config_hash: str
    tag: str | None
    tag_note: str
    code_hash: str = ""           # experiments.code_hash of the frozen tree (src/, config/, pyproject, uv.lock)
    fast: bool = False            # the --fast (test-size) model settings were used


@dataclass(frozen=True)
class Maturity:
    dates: list[dt.date]          # holdout prediction dates (labels table)
    rows: int                     # holdout universe rows
    matured_rows: int             # rows with a non-null label_end of the primary horizon
    coverage: float
    last_price: dt.date | None
    last_label_end: dt.date       # label end of the last holdout date (estimated past the calendar)
    complete: bool
    detail: str


@dataclass
class HoldoutResult:
    decision: Decision
    result: dict                  # the RESULT.json content
    report: dict                  # pipeline.evaluate_forecast report on the holdout (+ holdout extras)
    freeze: Freeze
    forecast: pl.DataFrame
    paths: dict[str, Path] = field(default_factory=dict)


# paths -------------------------------------------------------------------------------------------


def holdout_dir(store: Store) -> Path:
    return store.root / "holdout"


def result_path(store: Store) -> Path:
    return holdout_dir(store) / RESULT_FILE


def opened_path(store: Store) -> Path:
    return holdout_dir(store) / OPENED_FILE


def read_result(store: Store) -> dict | None:
    """The stored RESULT.json (what the CLI prints on a second call), or None before the evaluation."""
    path = result_path(store)
    return json.loads(path.read_text()) if path.exists() else None


def post_holdout_token(store: Store, *, experiments_dir: Path | str | None = None) -> HoldoutToken:
    """A HoldoutToken for `production.retrain` once the holdout has been evaluated (RESULT.json exists);
    before that HoldoutLockedError: the holdout must stay unseen until Phase 9 has run. With
    `experiments_dir`, a missing RESULT.json whose holdout the experiment log shows was opened elsewhere
    (a rebuilt data directory) is reported as such: restore that result, never evaluate it again."""
    if not result_path(store).is_file():
        prior = _logged_openings(experiments_dir) if experiments_dir is not None else []
        if prior:
            where = ", ".join(sorted({str(r.get("data_dir") or "an unknown data directory") for r in prior}))
            raise HoldoutLockedError(
                f"{result_path(store)} does not exist, but the experiment log shows the holdout was already opened "
                f"in {where}: do not evaluate it again; copy that data directory's holdout/{RESULT_FILE} and "
                f"holdout/{OPENED_FILE} and models/deployment.json (+ deployment_history.jsonl) into {store.root} (the "
                "same commit and holdout range) to unlock retrain")
        raise HoldoutLockedError(
            f"{result_path(store)} does not exist: the holdout has not been evaluated in this data directory, so it "
            "stays locked. If it was never evaluated, run `ltforecast holdout` once; if it was evaluated in another "
            f"data directory, restore that holdout/{RESULT_FILE}, holdout/{OPENED_FILE} and models/deployment.json "
            "here: do not evaluate it again")
    return HoldoutToken._issue()


def _check_lock(store: Store) -> None:
    res, opened = result_path(store), opened_path(store)
    if res.exists():
        raise HoldoutAlreadyEvaluated(f"the holdout was already evaluated ({res}); it runs once and is never re-run")
    if opened.exists():
        raise HoldoutAlreadyEvaluated(
            f"the holdout labels were opened by an earlier run ({opened}) that wrote no result: the holdout has "
            "been seen, so code will not evaluate it again. Inspect that run (holdout/ABORTED.json if it recorded "
            "its error); removing the marker by hand breaks the one-look rule")


def _logged_openings(experiments_dir: Path | str) -> list[dict]:
    """config dicts of every experiment-log row that records a holdout opening or evaluation."""
    from ltforecast.validation.experiments import read_runs

    runs = read_runs(experiments_dir)
    if not runs.height:
        return []
    runs = runs.filter(pl.col("name").is_in(list(LOG_NAMES)))
    return [json.loads(c) | {"_timestamp_utc": t} for c, t in zip(runs["config_json"], runs["timestamp_utc"])]


def prior_evaluations(experiments_dir: Path | str, start: dt.date, end: dt.date, *,
                      synthetic: bool | None) -> list[dict]:
    """Experiment-log rows (config dicts) showing the holdout [start, end] was already opened or evaluated
    from this repository, in any data directory and under any commit: a row whose holdout range overlaps.
    A synthetic rehearsal (row synthetic is True) never blocks a run on real data (`synthetic` False);
    every other row blocks, a row without the flag included. Best effort: the log is local (a fresh clone
    or a deleted runs.csv does not remember)."""
    out = []
    for row in _logged_openings(experiments_dir):
        rng = row.get("holdout")
        try:
            lo, hi = (dt.date.fromisoformat(str(x)[:10]) for x in rng)
        except (TypeError, ValueError):
            lo, hi = start, end  # a holdout row without a readable range: assume it is this holdout
        if hi < start or lo > end:
            continue
        if synthetic is False and row.get("synthetic") is True:
            continue
        out.append(row)
    return out


def _check_repo_lock(store: Store, cfg: Config, mcfg: ModelConfig, synthetic: bool | None) -> None:
    prior = prior_evaluations(mcfg.experiments_dir, cfg.dates.holdout_start, cfg.dates.holdout_end, synthetic=synthetic)
    if prior:
        r = prior[-1]
        raise HoldoutAlreadyEvaluated(
            f"the experiment log ({Path(mcfg.experiments_dir) / 'runs.csv'}) shows this holdout "
            f"({cfg.dates.holdout_start} -> {cfg.dates.holdout_end}) was already opened at {r.get('_timestamp_utc')} "
            f"in {r.get('data_dir') or 'an unknown data directory'} (commit {str(r.get('commit'))[:12]}): it is "
            f"evaluated once per repository, so it is not evaluated again in {store.root}. Inspect that run; copy "
            f"its holdout/{RESULT_FILE}, holdout/{OPENED_FILE} and models/deployment.json (+ deployment_history.jsonl) "
            "here if this is the same data")


def check_fast(*, fast: bool, synthetic: bool | None, allow_fast: bool) -> None:
    """Refuse (HoldoutRefused) to spend the one-time holdout on the --fast (test-size) model settings unless
    the data is synthetic or `allow_fast` (explicit consent) is given. Unknown provenance counts as real."""
    if fast and synthetic is not True and not allow_fast:
        raise HoldoutRefused(
            "the holdout would be spent on the --fast (test-size: fewer seeds, no tuning grid) model settings on "
            f"{'real' if synthetic is False else 'unknown-provenance'} data; it runs once, so the full model could "
            "never be evaluated afterwards. Re-run train and fit-final without --fast, or pass allow_fast "
            "(`--allow-fast-on-real-data`) if this is really intended")


# criteria 2 and 6 on the holdout ----------------------------------------------------------------------


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def holdout_year_blocks(monthly: pl.DataFrame, start: dt.date) -> pl.DataFrame:
    """Monthly top-minus-bottom spreads (date, spread) grouped into 12-month blocks counted from `start`
    (block = months since start's month // 12). Columns: block, first_date, last_date, spread (mean),
    n_months; sorted."""
    base = start.year * 12 + start.month
    block = ((pl.col("date").dt.year().cast(pl.Int64) * 12 + pl.col("date").dt.month().cast(pl.Int64) - base) // 12)
    return (
        monthly.filter(pl.col("spread").is_not_null())
        .group_by(block.alias("block"))
        .agg(pl.col("date").min().alias("first_date"), pl.col("date").max().alias("last_date"),
             pl.col("spread").mean(), pl.len().cast(pl.Int64).alias("n_months"))
        .sort("block")
    )


def judge_spread_years(blocks: pl.DataFrame, threshold: float) -> tuple[bool, str, float]:
    """Criterion 2 on holdout years: (pass, detail, share of positive years). Blocks shorter than
    PARTIAL_YEAR_MIN_MONTHS are left out unless no block is that long; no block at all fails."""
    used = blocks.filter(pl.col("n_months") >= PARTIAL_YEAR_MIN_MONTHS)
    if not used.height:
        used = blocks
    dropped = blocks.height - used.height
    pct = float((used["spread"] > 0).mean()) if used.height else math.nan
    ok = _finite(pct) and pct >= threshold - 1e-12
    listed = ", ".join(f"{r['first_date']:%Y-%m}..{r['last_date']:%Y-%m} {r['spread']:+.4f} ({r['n_months']} months)"
                       for r in used.iter_rows(named=True))
    detail = (f"top-minus-bottom spread positive in {_num(pct, '.0%')} of {used.height} holdout years "
              f"(12-month blocks from the holdout start: {listed or 'none'}; need >= {threshold:.0%})"
              + (f"; {dropped} partial block(s) under {PARTIAL_YEAR_MIN_MONTHS} months left out" if dropped else ""))
    return ok, detail, pct


def judge_tpsl(*, k_tp: Any, k_sl: Any, sharpe: Any, hold_sharpe: Any, max_dd: Any, hold_max_dd: Any,
               hit_gap: Any, hit_applicable: Any, tolerance: float) -> tuple[bool, str]:
    """Criterion 6 per plan 0 (CRIT6_PLAN): (pass, detail). The same rule the train code applies
    (`metrics.judge_tpsl`, used by `metrics.check_criteria`): the hold pair passes by identity; a barrier
    pair passes when net Sharpe >= hold's, max drawdown no worse and the hit-probability calibration gap
    <= `tolerance`. No significance gate (that one only decides EXIT ORDERS vs RISK REFERENCE)."""
    from ltforecast.validation.metrics import judge_tpsl as _judge

    return _judge(k_tp=k_tp, k_sl=k_sl, sharpe=sharpe, hold_sharpe=hold_sharpe, max_dd=max_dd,
                  hold_max_dd=hold_max_dd, hit_gap=hit_gap, hit_applicable=hit_applicable, tolerance=tolerance)


def apply_tpsl(rows: Sequence[Any], ok: bool, detail: str, *, beats_hold: bool) -> list[dict]:
    """`rows` (criteria dicts or CheckResults) as dicts with the tpsl_rules row re-judged: status from `ok`,
    detail = `detail` + the exit-rule label, the status it had as `original_status`."""
    out = []
    for c in rows:
        c = dict(c) if isinstance(c, dict) else {"name": c.name, "status": c.status, "detail": c.detail}
        if c.get("name") == "tpsl_rules":
            label = "EXIT ORDERS" if beats_hold else "RISK REFERENCE levels"
            c = c | {"original_status": c.get("status"), "status": "pass" if ok else "fail",
                     "detail": f"{detail}; levels labeled {label} (beats-hold test, not part of this criterion); "
                               f"train-code check_criteria status: {c.get('status')}"}
        out.append(c)
    return out


def walk_forward_criteria(rows: Sequence[Any], train_report: dict, tolerance: float) -> list[dict]:
    """The walk-forward criteria of train_report.json with criterion 6 re-judged by `judge_tpsl` on its
    held-out-fold numbers (train_report["exits"]["holdout"], ["hit_calibration"]). A report without the
    exits block is kept as written."""
    ex = train_report.get("exits")
    if not isinstance(ex, dict):
        return [dict(c) if isinstance(c, dict) else {"name": c.name, "status": c.status, "detail": c.detail}
                for c in rows]
    oos, hc = ex.get("holdout") or {}, train_report.get("hit_calibration") or {}
    ok, detail = judge_tpsl(k_tp=ex.get("k_tp"), k_sl=ex.get("k_sl"), sharpe=oos.get("sharpe"),
                            hold_sharpe=oos.get("hold_sharpe"), max_dd=oos.get("max_dd"),
                            hold_max_dd=oos.get("hold_max_dd"), hit_gap=hc.get("gap"),
                            hit_applicable=hc.get("applicable"), tolerance=tolerance)
    return apply_tpsl(rows, ok, "walk-forward held-out folds, " + detail, beats_hold=ex.get("verdict") == "exit_orders")


# decision ------------------------------------------------------------------------------------------


def _status(c: Any) -> str:
    return c["status"] if isinstance(c, dict) else c.status


def _ge(x: Any, threshold: float) -> bool:
    """x >= threshold, False for None / NaN (a statistic that could not be computed never passes)."""
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and x >= threshold - 1e-12


def _gt0(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def decide(*, walk_forward_checks: Sequence[Any], holdout_checks: Sequence[Any], vs_b2: dict, ensemble_ic: dict,
           min_tstat: float = 2.0) -> Decision:
    """The go / no-go rule (RULE) on criteria rows (CheckResult or {"status": ...}; "skip" is not a pass;
    an empty list never passes), the holdout paired IC test vs B2 ({"mean_diff", "nw_tstat"}) and the
    ensemble's holdout IC summary ({"mean_ic", "nw_tstat"}). NaN / None statistics fail."""
    wf_pass = bool(walk_forward_checks) and all(_status(c) == "pass" for c in walk_forward_checks)
    ho_pass = bool(holdout_checks) and all(_status(c) == "pass" for c in holdout_checks)
    beats_b2 = _gt0(vs_b2.get("mean_diff")) and _ge(vs_b2.get("nw_tstat"), min_tstat)
    beats_b0 = _gt0(ensemble_ic.get("mean_ic")) and _ge(ensemble_ic.get("nw_tstat"), min_tstat)
    rule = RULE.format(t=min_tstat)
    n_wf = sum(_status(c) == "pass" for c in walk_forward_checks)
    n_ho = sum(_status(c) == "pass" for c in holdout_checks)
    facts = (f"walk-forward criteria {n_wf}/{len(walk_forward_checks)} pass, holdout criteria "
             f"{n_ho}/{len(holdout_checks)} pass; vs B2 on the holdout: mean IC diff "
             f"{_num(vs_b2.get('mean_diff'), '+.4f')}, NW t {_num(vs_b2.get('nw_tstat'), '.2f')}; ensemble "
             f"holdout IC {_num(ensemble_ic.get('mean_ic'), '.4f')}, NW t {_num(ensemble_ic.get('nw_tstat'), '.2f')}")
    if wf_pass and ho_pass and beats_b2:
        out, why = "deploy_ensemble", "all six criteria pass in walk-forward and on the holdout and the ensemble beats B2"
    elif beats_b0:
        missing = [s for s, ok in (("walk-forward criteria", wf_pass), ("holdout criteria", ho_pass),
                                   ("beats B2 on the holdout", beats_b2)) if not ok]
        out, why = "deploy_b2", f"the ensemble beats B0 on the holdout but not the full bar ({', '.join(missing)} failed)"
    else:
        out, why = "no_deploy", "the ensemble does not beat B0 (IC = 0) on the holdout"
    return Decision(out, DECISION_TO_ACTIVE[out], f"{why}; {facts}", rule)


def _num(x: Any, spec: str) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return format(x, spec)


# freeze (git) ----------------------------------------------------------------------------------


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess:
    # --no-optional-locks: `status` must not refresh (rewrite) the index; the checks are read-only
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=repo_dir, capture_output=True, text=True,
                          timeout=60)


def _git_out(repo_dir: Path, *args: str) -> str:
    done = _git(repo_dir, *args)
    if done.returncode != 0:
        raise HoldoutRefused(f"git {' '.join(args)} failed in {repo_dir}: {done.stderr.strip()}")
    return done.stdout


def git_freeze(repo_dir: Path | str) -> tuple[str, list[str]]:
    """(HEAD commit, dirty paths under FROZEN_PATHS, untracked included) of `repo_dir`, which must be the
    top level of a git work tree (never a sub-directory that would resolve into a parent repository)."""
    repo = Path(repo_dir).resolve()
    top = _git(repo, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != repo:
        raise HoldoutRefused(f"{repo} is not the top level of a git work tree: the code cannot be frozen")
    commit = _git_out(repo, "rev-parse", "--verify", "HEAD^{commit}").strip()
    status = _git_out(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *FROZEN_PATHS)
    dirty, parts, i = [], status.split("\0"), 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if not entry:
            continue
        dirty.append(entry[3:])
        if entry[0] in "RC":  # a rename / copy carries its source path as the next field
            i += 1
    return commit, sorted(dirty)


def _tracked(repo: Path, path: Path) -> bool:
    try:
        rel = path.resolve().relative_to(repo)
    except ValueError:
        return False
    return _git(repo, "ls-files", "--error-unmatch", "--", rel.as_posix()).returncode == 0


def _tag_state(repo: Path, tag: str, commit: str) -> bool:
    """True if `tag` already names `commit`, False if it does not exist; refuse if it names another."""
    done = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    if done.returncode != 0:
        return False
    if done.stdout.strip() != commit:
        raise HoldoutRefused(f"tag {tag} already exists in {repo} and names {done.stdout.strip()[:12]}, "
                             f"not HEAD {commit[:12]}")
    return True


def create_tag(repo_dir: Path | str, tag: str, commit: str) -> None:
    """A local lightweight tag (never pushed). An existing tag on the same commit is kept."""
    repo = Path(repo_dir).resolve()
    if not _tag_state(repo, tag, commit):
        _git_out(repo, "tag", tag, commit)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# label maturity (no label values) --------------------------------------------------------------


def label_maturity(store: Store, cfg: Config, min_coverage: float) -> Maturity:
    """Step 3. Reads only `date`, `period` and the non-null count of label_end_<primary> of the holdout
    rows, the benchmark calendar and the last price date: no label value."""
    from ltforecast.pipeline import matured_cutoff

    d = cfg.dates
    h_name = cfg.labels.primary
    horizon = cfg.labels.horizons[h_name]
    end_col = f"label_end_{h_name}"
    in_range = pl.col("date").is_between(d.holdout_start, d.holdout_end)
    agg = (
        store.scan("labels").filter(in_range | (pl.col("period") == "holdout"))
        .group_by("date")
        .agg(pl.len().alias("n"), pl.col(end_col).is_not_null().sum().alias("n_matured"),
             (pl.col("period") != "holdout").sum().alias("n_bad"), in_range.first().alias("in_range"))
        .sort("date").collect()
    )
    if agg.is_empty():
        raise HoldoutRefused(f"the labels table has no holdout rows ({d.holdout_start} -> {d.holdout_end}): "
                             "run `ltforecast labels` on data that reaches the holdout")
    if int(agg["n_bad"].sum()) or not agg["in_range"].all():
        raise HoldoutLockedError("stored label periods disagree with the configured holdout dates: rebuild the labels")
    dates = agg["date"].to_list()
    rows, matured = int(agg["n"].sum()), int(agg["n_matured"].sum())
    coverage = matured / rows
    cal = store.scan("benchmark_daily").select("date").collect().to_series().sort()
    last_price = store.scan("prices_daily").select(pl.col("date").max()).collect().item()
    last = dates[-1]
    c = cal.to_numpy()
    i = int(np.searchsorted(c, np.datetime64(last, "D"), side="right")) - 1 + horizon
    if i < len(c):
        last_end = cal[i]
    else:  # past the calendar: estimate with weekdays (holidays make the real date a little later)
        base = c[-1] if len(c) else np.datetime64(last, "D")
        last_end = np.busday_offset(base, i - (len(c) - 1), roll="forward").astype(dt.date)
    matured_last = (last_price is not None and matured_cutoff([last], cal, last_price, horizon) == last)
    ok_cov = coverage >= min_coverage - 1e-12
    complete = bool(ok_cov and matured_last and last_price >= last_end)
    detail = (f"{matured}/{rows} holdout rows ({coverage:.1%}) have a matured {h_name} label (need >= "
              f"{min_coverage:.0%}); the last holdout date {last} needs prices through {last_end}, the data ends "
              f"{last_price}")
    return Maturity(dates, rows, matured, coverage, last_price, last_end, complete, detail)


# train outputs and the final models --------------------------------------------------------------


def _code_ok(stored: Any, code_hash: str) -> bool:
    """A recorded code hash vouches for the frozen tree only if it is a real hash equal to it."""
    return isinstance(stored, str) and stored not in ("", UNKNOWN_HASH) and stored == code_hash


def check_train_outputs(state: dict, train_report: dict, commit: str, mcfg: ModelConfig, cfg: Config,
                        fingerprint: dict[str, str], *, code_hash: str) -> None:
    """Step 4: refuse (HoldoutRefused, "re-run train") unless the walk-forward outputs came from the frozen
    commit AND the frozen code (`code_hash` = experiments.code_hash of the frozen tree, recorded in both
    train_report.json and train_state.json), this model config and fast flag, the same dev end and the same
    dev data."""
    from ltforecast.pipeline import check_train_state

    if train_report.get("git_commit") != commit:
        raise HoldoutRefused(f"train_report.json is from commit {str(train_report.get('git_commit'))[:12]}, the "
                             f"frozen tree is {commit[:12]}: re-run `ltforecast train` on the frozen commit")
    for name, rec in (("train_report.json", train_report), ("train_state.json", state)):
        if not _code_ok(rec.get("code_hash"), code_hash):
            got = rec.get("code_hash")
            raise HoldoutRefused(
                f"{name} was written by code {'of unknown hash' if not got or got == UNKNOWN_HASH else str(got)[:12]}"
                f", not the frozen tree (code hash {code_hash[:12]}): uncommitted edits at train time leave the "
                "commit unchanged; re-run `ltforecast train` on the frozen commit")
    if train_report.get("data_scope") or state.get("periods") or state.get("asof"):
        raise HoldoutRefused("the train outputs come from an unlocked (retrain) run: re-run `ltforecast train`")
    try:
        check_train_state(state, mcfg, cfg.dates.dev_end)
    except ValueError as e:
        raise HoldoutRefused(f"train outputs do not match: {e}") from e
    if str(state.get("dev_end")) != cfg.dates.dev_end.isoformat():
        raise HoldoutRefused(f"train ran through {state.get('dev_end')}, not dev_end {cfg.dates.dev_end}: re-run train")
    stored = state.get("data_fingerprint") or {}
    if stored != fingerprint:
        changed = sorted(set(stored) ^ set(fingerprint) | {k for k in fingerprint if stored.get(k) != fingerprint[k]})
        raise HoldoutRefused(f"development data changed since train on {len(changed)} dates "
                             f"(first {changed[0] if changed else '?'}): re-run `ltforecast train`")


def final_matches(meta: dict | None, commit: str, mcfg: ModelConfig, cfg: Config, fingerprint: dict[str, str],
                  *, code_hash: str) -> tuple[bool, str]:
    """(reuse models/final?, why). Only a dev-only fit through dev_end on the frozen commit and code
    (`code_hash`; missing / unknown -> no), model config and dev data is reused; anything else is refit."""
    from ltforecast.pipeline import effective_config_hash, model_config_hash

    if meta is None:
        return False, "no models/final"
    checks = [
        ("git commit", meta.get("git_commit") == commit),
        ("code hash", _code_ok(meta.get("code_hash"), code_hash)),
        ("model config hash", meta.get("model_config_hash") == model_config_hash(mcfg)),
        ("effective config hash", meta.get("effective_config_hash") == effective_config_hash(mcfg)),
        ("dev data fingerprint", meta.get("data_fingerprint") == fingerprint),
        ("trained_through == dev_end", str(meta.get("trained_through")) == cfg.dates.dev_end.isoformat()),
        ("dev rows only", meta.get("periods", ["dev"]) == ["dev"] and "asof" not in meta),
    ]
    bad = [name for name, ok in checks if not ok]
    return (not bad), ("matches" if not bad else "differs in " + ", ".join(bad))


# write-once ------------------------------------------------------------------------------------


def write_once(path: Path, data: bytes) -> None:
    """Create `path` with `data` atomically and exclusively: a temp file is written and fsynced, then
    hard-linked to `path` (fails if it exists; readers never see a partial file). Where hard links are
    unsupported, O_CREAT | O_EXCL. Raises HoldoutAlreadyEvaluated if `path` exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise HoldoutAlreadyEvaluated(f"{path} already exists: the holdout result is write-once") from None
        except OSError:  # no hard links on this file system: exclusive create
            try:
                fd2 = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            except FileExistsError:
                raise HoldoutAlreadyEvaluated(f"{path} already exists: the holdout result is write-once") from None
            with os.fdopen(fd2, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
    finally:
        tmp.unlink(missing_ok=True)


def _json_bytes(obj: Any) -> bytes:
    from ltforecast.validation.metrics import to_jsonable

    return (json.dumps(to_jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


# holdout TP/SL (frozen pair, no selection) -----------------------------------------------------


def frozen_pair_vs_hold(forecast: pl.DataFrame, prices: pl.DataFrame, delist: pl.DataFrame, calendar: pl.Series,
                        horizon: int, models: Any, *, top_fraction: float, cost: float, stale_days: int | None):
    """The frozen (k_tp, k_sl) of `models` against plain hold on the top `top_fraction` of each holdout date
    by `pred` (exits.exit_entries), net of `cost` per side. Returns an exits.ExitSelection with one
    "holdout" fold, so `pipeline.evaluate_forecast` judges criterion 6 with the train code. No pair is
    chosen here. verdict "exit_orders" iff pair Sharpe > hold Sharpe, pair max drawdown >= hold's and
    the Newey-West t (VERDICT_NW_LAGS) of the daily (pair - hold) net return >= VERDICT_MIN_TSTAT."""
    from ltforecast.exits import (
        VERDICT_MIN_TSTAT, VERDICT_NW_LAGS, ExitSelection, exit_entries, fixed, hold, max_drawdown, net_sharpe,
        portfolio_returns, position_paths,
    )
    from ltforecast.pipeline import level_ratios
    from ltforecast.validation.metrics import newey_west_tstat

    k_tp, k_sl = models.k_tp, models.k_sl
    sigma = forecast.select("security_id", "date", pl.col("sigma_hat").alias("sigma"))
    ent = exit_entries(forecast.with_columns(pl.lit("holdout").alias("fold")), sigma, top_fraction)
    paths = position_paths(prices, ent, delist, calendar, horizon, stale_days=stale_days)
    h_day, h_ret = hold(paths)
    known = np.isfinite(h_ret)
    tp, sl = level_ratios(paths.entries["sigma"].to_numpy().astype(np.float64), k_tp, k_sl, models.barriers)
    p_day, p_ret = fixed(paths, tp, sl)
    r_hold = portfolio_returns(known, paths, h_day, h_ret, cost)
    r_pair = portfolio_returns(known, paths, p_day, p_ret, cost)
    j = r_pair.join(r_hold, on="date", how="inner", suffix="_hold").sort("date")
    diff = (j["ret"] - j["ret_hold"]).to_numpy() if j.height else np.empty(0)
    diff = diff[np.isfinite(diff)]
    t = float(newey_west_tstat(diff, VERDICT_NW_LAGS)) if diff.size >= 2 else math.nan
    s_pair, s_hold = net_sharpe(r_pair), net_sharpe(r_hold)
    dd_pair, dd_hold = max_drawdown(r_pair), max_drawdown(r_hold)
    has_barrier = k_tp is not None or k_sl is not None
    beats = bool(has_barrier and _gt0(s_pair - s_hold if math.isfinite(s_pair) and math.isfinite(s_hold) else math.nan)
                 and dd_pair >= dd_hold and _ge(t, VERDICT_MIN_TSTAT))
    schema = {"k_tp": pl.Float64, "k_sl": pl.Float64, "fold": pl.String, "sharpe": pl.Float64, "max_dd": pl.Float64}
    table = pl.DataFrame([{"k_tp": None, "k_sl": None, "fold": "holdout", "sharpe": s_hold, "max_dd": dd_hold},
                          {"k_tp": k_tp, "k_sl": k_sl, "fold": "holdout", "sharpe": s_pair, "max_dd": dd_pair}],
                         schema=schema)
    summary = pl.DataFrame(
        [{"k_tp": None, "k_sl": None, "mean_sharpe": s_hold, "mean_max_dd": dd_hold, "eligible": True},
         {"k_tp": k_tp, "k_sl": k_sl, "mean_sharpe": s_pair, "mean_max_dd": dd_pair, "eligible": dd_pair >= dd_hold}],
        schema={"k_tp": pl.Float64, "k_sl": pl.Float64, "mean_sharpe": pl.Float64, "mean_max_dd": pl.Float64,
                "eligible": pl.Boolean},
    )
    # plan 0 "match or beat" (criterion 6, judge_tpsl without the calibration part); `beats` above is only
    # the EXIT ORDERS label
    matches = bool(not has_barrier or (_finite(s_pair) and _finite(s_hold) and s_pair >= s_hold - 1e-9
                                       and dd_pair >= dd_hold - 1e-12))
    info = {"sharpe": s_pair, "max_dd": dd_pair, "hold_sharpe": s_hold, "hold_max_dd": dd_hold, "nw_tstat": t,
            "matches_hold": matches,
            "n_days": int(diff.size), "picks": [{"fold": "holdout", "k_tp": k_tp, "k_sl": k_sl}],
            "n_positions": int(known.sum()), "cost": cost}
    variants = pl.DataFrame(schema={"variant": pl.String, "param": pl.Float64, "fold": pl.String,
                                    "sharpe": pl.Float64, "max_dd": pl.Float64})
    return ExitSelection(k_tp=k_tp, k_sl=k_sl, table=table, summary=summary,
                         hold={"sharpe": s_hold, "max_dd": dd_hold},
                         verdict="exit_orders" if beats else "risk_reference", variants=variants, n_trials=0,
                         holdout=info)


def hit_rates(forecast: pl.DataFrame, barriers: pl.DataFrame) -> dict:
    """Realized tp / sl / time-first rates vs the mean predicted p_tp / p_sl / p_none over the rows with a
    barrier outcome."""
    from ltforecast.hitprob import CLASSES, PROB_COLS

    rows = forecast.join(barriers.select(*KEYS, "outcome"), on=list(KEYS), how="inner") \
        .filter(pl.col("outcome").is_in(list(CLASSES)))
    out = {"n": rows.height}
    for cls, col in zip(CLASSES, PROB_COLS):
        out[cls] = {"realized": float((rows["outcome"] == cls).mean()) if rows.height else math.nan,
                    "predicted": float(rows[col].mean()) if rows.height else math.nan}
    return out


# the evaluation --------------------------------------------------------------------------------


def evaluate_holdout(store: Store, cfg: Config, mcfg: ModelConfig, catalog: Catalog, *, repo_dir: Path | str,
                     model_config_path: Path | str | None = None, config_path: Path | str | None = None,
                     now: dt.datetime | None = None, allow_fast: bool = False) -> HoldoutResult:
    """The one-time holdout evaluation (module docstring, steps 1-8). `repo_dir` = the git work tree to
    freeze (the repository root in production; a tmp repo in tests). The config files default to
    <repo_dir>/config/model.yaml and universe.yaml and must parse equal to `mcfg.raw` / `cfg.raw`.
    `now` (UTC) stamps the tag and the decision date (default: the clock). `allow_fast`: consent to spend
    the holdout on --fast model settings on non-synthetic data (refused otherwise, `check_fast`)."""
    from ltforecast import pipeline as P
    from ltforecast.labels import delisting_returns
    from ltforecast.levels import barrier_labels
    from ltforecast.models import deploy
    from ltforecast.validation.experiments import log_run

    now = now or dt.datetime.now(dt.UTC)
    repo = Path(repo_dir).resolve()
    prod = mcfg.production

    # 1. lock: this data directory, then the repository's experiment log (a rebuilt data directory)
    _check_lock(store)
    prov = P.provenance(store)
    synthetic = prov.get("synthetic")
    _check_repo_lock(store, cfg, mcfg, synthetic)
    check_fast(fast=mcfg.fast, synthetic=synthetic, allow_fast=allow_fast)

    # 2. freeze (read-only: the tag is created after every check passed)
    commit, dirty = git_freeze(repo)
    if dirty:
        raise HoldoutRefused(f"the work tree is not clean under {', '.join(FROZEN_PATHS)}: commit or remove "
                             f"{', '.join(dirty)} before the holdout", files=dirty)
    frozen_code = code_hash(root=repo)  # the tree is clean under FROZEN_PATHS: this is the committed code
    model_path = Path(model_config_path) if model_config_path else repo / "config" / "model.yaml"
    uni_path = Path(config_path) if config_path else repo / "config" / "universe.yaml"
    for path, raw, what in ((model_path, mcfg.raw, "model config"), (uni_path, cfg.raw, "universe config")):
        if not path.is_file() or not _tracked(repo, path):
            raise HoldoutRefused(f"the {what} {path} is not a committed file of {repo}: it cannot be frozen")
        if yaml.safe_load(path.read_text()) != raw:
            raise HoldoutRefused(f"the loaded {what} is not the frozen file {path}")
    tag =f"{TAG_PREFIX}{now:%Y%m%d}"
    if synthetic is False:
        _tag_state(repo, tag, commit)  # refuse now if the name is taken by another commit
        tag_note = f"local lightweight tag {tag} (never pushed)"
    else:
        tag_note = ("no tag: SYNTHETIC data" if synthetic else "no tag: data provenance unknown") \
            + f" (commit {commit[:12]} recorded instead)"
    freeze = Freeze(str(repo), commit, _sha256(model_path), _sha256(uni_path), P.model_config_hash(mcfg),
                    P.effective_config_hash(mcfg), tag if synthetic is False else None, tag_note, frozen_code,
                    bool(mcfg.fast))

    # 3. labels complete (no label values)
    mat = label_maturity(store, cfg, prod.holdout_min_label_coverage)
    if not mat.complete:
        raise HoldoutRefused(f"holdout labels are not complete: {mat.detail}; they will be complete on about "
                             f"{mat.last_label_end}", complete_on=mat.last_label_end)
    feat_dates = set(store.scan("features").filter(
        pl.col("date").is_between(cfg.dates.holdout_start, cfg.dates.holdout_end)
    ).select("date").unique().collect()["date"].to_list())
    missing = [d for d in mat.dates if d not in feat_dates]
    if missing:
        raise HoldoutRefused(f"{len(missing)} holdout dates have no features (first {missing[0]}): "
                             "run `ltforecast features`")

    # 4. train outputs must match the frozen state; models/final reused only if it matches too
    rp = P.run_paths(store)
    state_path, report_path = rp.oof / "train_state.json", rp.reports / "train_report.json"
    if not state_path.exists() or not report_path.exists():
        raise HoldoutRefused("no train outputs (train_state.json / train_report.json): run `ltforecast train` first")
    state, train_report = json.loads(state_path.read_text()), json.loads(report_path.read_text())
    dev = modeling_frame(store, cfg, catalog).filter(pl.col("date") <= cfg.dates.dev_end)
    fingerprint = P.data_fingerprint(dev)
    del dev
    check_train_outputs(state, train_report, commit, mcfg, cfg, fingerprint, code_hash=frozen_code)
    wf_checks = train_report.get("criteria") or []
    meta_path = rp.final / "metadata.json"
    reuse, reuse_why = final_matches(json.loads(meta_path.read_text()) if meta_path.exists() else None,
                                     commit, mcfg, cfg, fingerprint, code_hash=frozen_code)

    # every check passed: from here on the run writes
    if freeze.tag:
        create_tag(repo, freeze.tag, commit)
    if not reuse:
        P.fit_final(store, cfg, mcfg, catalog)
    models = P.load_final(rp.final)
    if (str(models.meta.get("trained_through")) != cfg.dates.dev_end.isoformat() or models.meta.get("git_commit") != commit
            or not _code_ok(models.meta.get("code_hash"), frozen_code)):
        # fit_final broke its contract, or the running code is not the frozen tree (e.g. repo_dir is not the
        # checkout the package is imported from)
        raise RuntimeError("models/final does not hold the frozen dev-only fit (commit, code hash, trained_through)")

    # 5. score the holdout month-ends (full cross-sections), THEN open the labels
    d = cfg.dates
    hrange = pl.col("date").is_between(d.holdout_start, d.holdout_end)
    features = store.scan("features").filter(hrange).collect()
    features_raw = store.scan("features_raw").filter(hrange).collect()
    securities = store.scan("securities").collect()
    prices_to_last = store.scan("prices_daily").filter(pl.col("date") <= mat.dates[-1]).select(
        "security_id", "date", "open", "close", "adj_close", "ret").collect()
    forecast = P.score(models, features, features_raw, prices_to_last, securities, dates=mat.dates)
    del prices_to_last

    holdout_dir(store).mkdir(parents=True, exist_ok=True)
    run_id = models.meta.get("run_id")
    # the marker is the exclusive claim on the holdout; from here on its labels count as seen
    write_once(opened_path(store), _json_bytes({"opened_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                                "commit": commit, "final_run_id": run_id,
                                                "data_dir": str(store.root.resolve())}))
    # NOT DEPLOYED until this run writes its decision: if it dies (an exception, an OOM kill), neither the
    # train fallback nor an older decision stays active over a holdout that was seen without a result
    deploy.write_deployment(store, deploy.Deployment(
        "none", "holdout", "holdout labels opened, evaluation not concluded: NOT DEPLOYED until it writes its "
        "decision (an aborted evaluation is resolved by hand)", now.date(), commit, run_id))
    log_cfg = {"commit": commit, "code_hash": frozen_code, "model_yaml_sha256": freeze.model_yaml_sha256,
               "final_run_id": run_id, "holdout": [d.holdout_start, d.holdout_end],
               "data_dir": str(store.root.resolve()), "synthetic": synthetic, "fast": bool(mcfg.fast)}
    # outside the data directory: a rebuilt data directory still knows the holdout was opened (_check_repo_lock)
    log_run(mcfg.experiments_dir, OPENED_LOG_NAME, log_cfg | {"kind": "holdout_opened"}, {}, n_trials=0)
    paths = {"result": result_path(store), "forecast": holdout_dir(store) / "forecast.parquet",
             "report_md": P.reports_dir(store) / "holdout_report.md"}
    try:
        token = HoldoutToken._issue()
        frame = modeling_frame(store, cfg, catalog, periods=("holdout",), unlock=token)
        labels = frame.select(*KEYS, *label_columns(frame.columns))
        del frame

        # 6. evaluate (same code as train; no selection)
        prices = store.scan("prices_daily").select("security_id", "date", "open", "close", "adj_close", "ret").collect()
        calendar = store.scan("benchmark_daily").select("date").collect().to_series().sort()
        delist = delisting_returns(securities, cfg.delisting, calendar)
        horizon = cfg.labels.horizons[cfg.labels.barriers.horizon]
        cost = mcfg.costs_bps / 1e4
        sel = frozen_pair_vs_hold(forecast, prices, delist, calendar, horizon, models,
                                  top_fraction=mcfg.levels.top_fraction, cost=cost,
                                  stale_days=cfg.labels.stale_price_days)
        bar = barrier_labels(prices, forecast.select("security_id", "date", pl.col("sigma_hat").alias("sigma")),
                             delist, calendar, horizon, models.barriers, stale_days=cfg.labels.stale_price_days
                             ).select(*KEYS, "outcome", "exit_ret", "exit_day")
        del prices
        base_oof = {
            P.B2: forecast.select(*KEYS, pl.col("b2_score").alias("pred")),
            "b0_no_skill": forecast.select(*KEYS, pl.lit(0.0, dtype=pl.Float64).alias("pred")),
        }
        base_rows = []
        ic_b2 = P._evaluate(base_oof[P.B2], labels, mcfg)["ic_by_date"]
        from ltforecast.validation import metrics as M
        for name, oof in base_oof.items():
            rep = P._evaluate(oof, labels, mcfg)
            row = P._ic_row(name, rep)
            t = M.paired_ic_test(rep["ic_by_date"], ic_b2, mcfg.metrics.nw_lags)
            row["vs_b2_mean_diff"], row["vs_b2_tstat"] = t["mean_diff"], t["nw_tstat"]
            base_rows.append(row)
        base_table = pl.DataFrame(base_rows)
        rates = hit_rates(forecast, bar)
        report, checks, _ = P.evaluate_forecast(
            forecast, labels, bar, base_oof, base_table, mcfg, sel=sel, conformal=None,
            extras={"hit_rates": rates, "n_dates": len(mat.dates)},
        )
        b2_row = next(r for r in base_rows if r["model"] == P.B2)
        # criterion 6 per plan 0 (CRIT6_PLAN): match or beat hold + calibrated hit probabilities, judged on the
        # single frozen-pair window; the beats-hold (t >= 2) test only labels the levels. check_criteria applies
        # the same rule (metrics.judge_tpsl); the row is re-judged here so the holdout detail names the frozen
        # pair and keeps the train code's status as original_status (they agree, or train outputs are stale)
        hx, hc = sel.holdout, report["hit_calibration"]
        tol6 = mcfg.criteria.tpsl_prob_tolerance
        ok6, why6 = judge_tpsl(k_tp=sel.k_tp, k_sl=sel.k_sl, sharpe=hx["sharpe"], hold_sharpe=hx["hold_sharpe"],
                               max_dd=hx["max_dd"], hold_max_dd=hx["hold_max_dd"], hit_gap=hc["gap"],
                               hit_applicable=hc["applicable"], tolerance=tol6)
        hit_calibrated = hc["applicable"] is False or (_finite(hc["gap"]) and hc["gap"] <= tol6 + 1e-12)
        report["criteria"] = apply_tpsl(report["criteria"], ok6, why6 + (
            f"; frozen pair k_tp={sel.k_tp}, k_sl={sel.k_sl} on the holdout (no selection), NW t of the daily "
            f"difference {_num(hx['nw_tstat'], '.2f')} over {hx['n_days']} days"), beats_hold=sel.verdict == "exit_orders")
        # criterion 2 on holdout years (YEARS_NOTE): 12-month blocks from the holdout start, not calendar years
        outcome = mcfg.calibration.outcome
        monthly = M.spread_by_date(P._join(forecast, labels, [outcome]), "pred", outcome, mcfg.metrics.n_deciles)
        years = holdout_year_blocks(monthly, d.holdout_start)
        ok2, why2, _ = judge_spread_years(years, mcfg.criteria.min_positive_spread_years)
        for c in report["criteria"]:
            if c["name"] == "spread_positive_years":
                c.update(original_status=c["status"], status="pass" if ok2 else "fail",
                         detail=f"{why2}; train-code status by calendar year (not used): {c['status']}, {c['detail']}")
        report["holdout_years"] = years
        report["all_criteria_pass"] = all(c["status"] == "pass" for c in report["criteria"])
        wf_rows = walk_forward_criteria(wf_checks, train_report, tol6)

        # 7. decide
        ens_ic = report["evaluation"]["ic"]
        decision = decide(walk_forward_checks=wf_rows, holdout_checks=report["criteria"], vs_b2=report["vs_b2"],
                          ensemble_ic=ens_ic, min_tstat=prod.holdout_min_tstat)

        # 8. write: RESULT.json first (write-once), then everything else
        result = {
            "decision": decision.outcome, "active": decision.active, "reason": decision.reason, "rule": decision.rule,
            "evaluated_utc": now.isoformat(timespec="seconds"),
            "freeze": dataclasses.asdict(freeze),
            "synthetic": synthetic,
            "holdout": {"start": d.holdout_start, "end": d.holdout_end, "dates": len(mat.dates),
                        "first_date": mat.dates[0], "last_date": mat.dates[-1], "rows_scored": forecast.height,
                        "label_coverage": mat.coverage},
            "final_models": {"run_id": models.meta.get("run_id"), "reused": reuse, "reuse_check": reuse_why,
                             "trained_through": models.meta.get("trained_through"),
                             "fit_date_max": models.meta.get("fit_date_max")},
            "walk_forward": {"all_criteria_pass": bool(wf_rows) and all(c["status"] == "pass" for c in wf_rows),
                             "criteria": [{k: c.get(k) for k in ("n", "name", "status")}
                                          | ({"original_status": c["original_status"], "detail": c.get("detail")}
                                             if "original_status" in c else {}) for c in wf_rows]},
            "criteria": [{k: c[k] for k in ("n", "name", "title", "status", "detail")}
                         | ({"original_status": c["original_status"]} if "original_status" in c else {})
                         for c in report["criteria"]],
            "holdout_years": years,
            "years_note": YEARS_NOTE,
            "all_criteria_pass": report["all_criteria_pass"],
            "ensemble_ic": {k: ens_ic[k] for k in ("mean_ic", "nw_tstat", "n_months")},
            "vs_b2": report["vs_b2"],
            "b2_ic": {"mean_ic": b2_row["mean_ic"], "nw_tstat": b2_row["nw_tstat"], "n_months": b2_row["n_months"]},
            "b0_ic": {"mean_ic": 0.0},
            "tpsl": {"k_tp": sel.k_tp, "k_sl": sel.k_sl, "beats_hold": sel.verdict == "exit_orders",
                     "train_verdict": models.verdict, **sel.holdout, "hit_rates": rates,
                     "hit_calibration_gap": report["hit_calibration"]["gap"], "hit_calibrated": hit_calibrated},
            "coverage": report["coverage"],
            "prob_calibration_gap": report["prob_calibration_gap"],
        }
        write_once(paths["result"], _json_bytes(result))
    except HoldoutAlreadyEvaluated:
        raise  # another run wrote the result: leave its decision alone
    except BaseException as e:
        _record_abort(store, e, freeze, now, commit, run_id)
        raise
    # the deployment right after the result: a later failed write never leaves the train fallback active
    deploy.write_deployment(store, deploy.Deployment(
        decision.active, "holdout", f"{decision.outcome}: {decision.reason}", now.date(), commit, run_id))

    tmp = paths["forecast"].with_name(f".forecast.{uuid.uuid4().hex}.parquet")
    forecast.write_parquet(tmp)
    os.replace(tmp, paths["forecast"])
    paths["report_md"].parent.mkdir(parents=True, exist_ok=True)
    paths["report_md"].write_text(report_markdown(result, report))
    log_run(mcfg.experiments_dir, "holdout", log_cfg | {"kind": "holdout"},
            {"decision": decision.outcome, "ensemble_ic": result["ensemble_ic"], "vs_b2": result["vs_b2"],
             "b2_ic": result["b2_ic"], "criteria": {c["name"]: c["status"] for c in result["criteria"]}},
            n_trials=0)
    return HoldoutResult(decision=decision, result=result, report=report, freeze=freeze, forecast=forecast,
                         paths=paths)


def _record_abort(store: Store, error: BaseException, freeze: Freeze, now: dt.datetime, commit: str,
                  run_id: str | None) -> None:
    """Best effort after the labels were opened and no result was written: holdout/ABORTED.json (the error
    and the freeze record) and a NOT DEPLOYED decision saying so. Never a RESULT.json: that would unlock
    retrain and the holdout periods with no real decision. Errors here are swallowed (the original error
    is re-raised by the caller); the marker and the earlier NOT DEPLOYED decision still hold."""
    what = f"{type(error).__name__}: {error}"
    try:
        write_once(holdout_dir(store) / ABORTED_FILE, _json_bytes({
            "aborted_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "error": what,
            "freeze": dataclasses.asdict(freeze), "final_run_id": run_id,
            "note": "the holdout labels were opened and no result was written: the holdout is spent; resolve by hand"}))
    except Exception:  # noqa: BLE001 - best effort
        pass
    try:
        from ltforecast.models import deploy

        deploy.write_deployment(store, deploy.Deployment(
            "none", "holdout", f"holdout evaluation aborted after the labels were opened ({what[:300]}): NOT "
            "DEPLOYED; resolve by hand", now.date(), commit, run_id))
    except Exception:  # noqa: BLE001 - best effort
        pass


# report ----------------------------------------------------------------------------------------


def report_markdown(result: dict, report: dict | None = None) -> str:
    """data/reports/holdout_report.md: the decision with the rule quoted, the criteria table (holdout and
    walk-forward), B2 / B0, TP/SL on the holdout, the freeze record and the no-retest note."""
    r = result
    out = ["# Holdout evaluation (plan 9, run once)", ""]
    if r.get("synthetic"):
        out += ["> **SYNTHETIC DATA.** These results come from simulated data with a planted signal. They test the "
                "machinery and say nothing about real markets.", ""]
    elif r.get("synthetic") is None:
        out += ["> Data provenance unknown (no data/core/PROVENANCE.json).", ""]
    h, f = r["holdout"], r["freeze"]
    out += [
        f"Evaluated {r['evaluated_utc']} on {h['dates']} prediction dates ({h['first_date']} -> {h['last_date']}), "
        f"{h['rows_scored']} stock-months scored, {_num(h['label_coverage'], '.1%')} of holdout labels matured.", "",
        "## Decision", "",
        f"**{r['decision'].upper()}** (active model: {r['active']}).", "",
        f"{r['reason']}.", "",
        f"> Rule (pre-registered): {r['rule']}", "",
        f"B2's own holdout rank IC is {_num(r['b2_ic']['mean_ic'], '.4f')} (NW t {_num(r['b2_ic']['nw_tstat'], '.2f')}); "
        "it is reported for context and does not change the rule. B0 (no skill) has IC exactly 0.", "",
        f"**{NO_RETEST}**", "",
        "## Pre-registered criteria on the holdout", "",
        f"{CRIT6_PLAN} {r.get('years_note') or YEARS_NOTE} A row whose status differs from the train code's "
        "check_criteria shows that status in its detail column.", "",
        "| # | criterion | holdout | walk-forward | detail (holdout) |", "|---|---|---|---|---|",
    ]
    wf = {c["name"]: c["status"] for c in r["walk_forward"]["criteria"]}
    for c in r["criteria"]:
        out.append(f"| {c['n']} | {c['title']} | **{c['status'].upper()}** | {wf.get(c['name'], 'n/a').upper()} "
                   f"| {c['detail']} |")
    e, v = r["ensemble_ic"], r["vs_b2"]
    t = r["tpsl"]
    rates = t.get("hit_rates") or {}
    out += ["", "## Point forecast", "",
            f"Ensemble holdout rank IC {_num(e['mean_ic'], '.4f')}, NW t {_num(e['nw_tstat'], '.2f')} over "
            f"{e['n_months']} months. Paired IC test vs B2: mean difference {_num(v['mean_diff'], '+.4f')}, NW t "
            f"{_num(v['nw_tstat'], '.2f')} over {v['n_months']} months.", ""]
    if report is not None and report.get("baselines") is not None:
        from ltforecast.pipeline import _md_table

        out += ["Baselines on the holdout (same scorer, same months):", "", _md_table(report["baselines"]), ""]
    out += ["## TP/SL on the holdout (frozen pair, no selection)", "",
            f"Pair k_tp={t['k_tp']}, k_sl={t['k_sl']} (walk-forward verdict: {t['train_verdict']}). Net Sharpe "
            f"{_num(t.get('sharpe'), '.2f')} vs hold {_num(t.get('hold_sharpe'), '.2f')}, max drawdown "
            f"{_num(t.get('max_dd'), '.1%')} vs hold {_num(t.get('hold_max_dd'), '.1%')}, NW t of the daily difference "
            f"{_num(t.get('nw_tstat'), '.2f')} over {t.get('n_days', 0)} days, {t.get('n_positions', 0)} positions, "
            f"{_num(t.get('cost'), '.2%')} per side. Beats hold: {'yes' if t['beats_hold'] else 'no'}.", ""]
    if rates.get("n"):
        out += [f"First-hit rates over {rates['n']} matured windows (realized vs mean predicted): "
                + ", ".join(f"{c} {_num(rates[c]['realized'], '.1%')} vs {_num(rates[c]['predicted'], '.1%')}"
                            for c in ("tp", "sl", "time"))
                + f"; largest calibration gap {_num(t.get('hit_calibration_gap'), '.3f')}.", ""]
    out += ["## Freeze record", "",
            f"- commit {f['commit']} ({f['tag_note']}), code hash {str(f.get('code_hash') or 'n/a')[:16]}",
            f"- model.yaml sha256 {f['model_yaml_sha256']}, universe.yaml sha256 {f['universe_yaml_sha256']}",
            f"- model config hash {f['model_config_hash']}, effective {f['effective_config_hash']}",
            f"- model settings: {'--fast (test-size)' if f.get('fast') else 'full'}",
            f"- final models run {r['final_models']['run_id']} (trained through {r['final_models']['trained_through']}, "
            f"{'reused' if r['final_models']['reused'] else 'refit on all dev rows'}: {r['final_models']['reuse_check']})",
            ""]
    return "\n".join(out)


def plan_text(store: Store, cfg: Config, mcfg: ModelConfig) -> str:
    """What `ltforecast holdout` would do (printed by the CLI without --i-understand-this-runs-once). Read-only."""
    res = read_result(store)
    if res is not None:
        return (f"The holdout was already evaluated ({res.get('evaluated_utc')}): decision {res.get('decision')}. "
                "It never runs again.")
    lines = [
        f"This evaluates the locked holdout ({cfg.dates.holdout_start} -> {cfg.dates.holdout_end}) ONCE for {store.root}:",
        "  freeze the code (clean git tree; tag holdout-<date> on real data), check the holdout labels have matured,",
        "  refit on all development rows if models/final does not match, score the holdout, then open its labels,",
        "  evaluate the six pre-registered criteria, decide deploy_ensemble | deploy_b2 | no_deploy, and write",
        f"  {result_path(store)} (write-once) and the deployment decision.",
    ]
    try:
        mat = label_maturity(store, cfg, mcfg.production.holdout_min_label_coverage)
        lines.append(f"Labels: {'complete' if mat.complete else 'NOT complete'} ({mat.detail}).")
    except (HoldoutRefused, FileNotFoundError, HoldoutLockedError) as e:
        lines.append(f"Labels: cannot run yet ({e}).")
    synthetic = None
    try:
        from ltforecast.pipeline import provenance

        synthetic = provenance(store).get("synthetic")
    except (OSError, ValueError):
        pass
    lines.append(f"Model settings: {'--fast (test-size)' if mcfg.fast else 'full'}.")
    if mcfg.fast and synthetic is not True:
        lines.append("WARNING: --fast on real or unknown-provenance data is refused: the holdout runs once and would "
                     "never see the full model (explicit consent: --allow-fast-on-real-data).")
    try:
        prior = prior_evaluations(mcfg.experiments_dir, cfg.dates.holdout_start, cfg.dates.holdout_end,
                                  synthetic=synthetic)
    except (OSError, ValueError):
        prior = []
    if prior:
        lines.append(f"REFUSED: the experiment log shows this holdout was already opened in "
                     f"{prior[-1].get('data_dir') or 'an unknown data directory'}; it is not evaluated again.")
    lines.append("Re-run with --i-understand-this-runs-once to proceed.")
    return "\n".join(lines)

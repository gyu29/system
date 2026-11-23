"""Which model is deployed (DESIGN_710 A): the ML ensemble, the factor composite B2, or nothing.

Files (under the data dir):
- data/models/deployment.json: the current decision, rewritten atomically by `write_deployment`.
- data/models/deployment_history.jsonl: append-only, one JSON line per decision ever written.

A decision is `Deployment(active, decided_by, reason, decided_at, commit, run_id)`:
- active: "ensemble" | "b2" | "none" ("none": reports print NOT DEPLOYED and no rank / probability);
- decided_by: "train" (the walk-forward recommendation, before the holdout), "holdout" (Phase 9
  go / no-go), "kill_switch" (Phase 10 monitor, ensemble -> b2 only), "retrain" (Phase 10 promotion).

`read_deployment` without deployment.json falls back to train_report.json's recommendation
("ship ensemble" -> ensemble, "ship B2" -> b2) with decided_by="train"; without a train report either,
active = "none" (nothing trained yet). When holdout/LABELS_OPENED.json exists without holdout/RESULT.json
(a holdout that opened its labels and did not conclude), it is "none" decided_by="holdout" instead.
The fallback is never written to disk by reading.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from ltforecast.store import Store

ACTIVE = ("ensemble", "b2", "none")
DECIDED_BY = ("train", "holdout", "kill_switch", "retrain")
RECOMMENDATION_TO_ACTIVE = {"ship ensemble": "ensemble", "ship B2": "b2"}
# score() columns behind the active model's (rank_pct, prob, prob_calibrated)
ACTIVE_SOURCE_COLS = {
    "ensemble": ("rank_pct", "prob", "prob_calibrated"),
    "b2": ("b2_rank_pct", "b2_prob", "b2_prob_calibrated"),
}
ACTIVE_COLS = ("active_model", "active_rank_pct", "active_prob", "active_prob_calibrated")


@dataclass(frozen=True)
class Deployment:
    active: str
    decided_by: str
    reason: str
    decided_at: dt.date
    commit: str | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        if self.active not in ACTIVE:
            raise ValueError(f"active must be one of {ACTIVE}, got {self.active!r}")
        if self.decided_by not in DECIDED_BY:
            raise ValueError(f"decided_by must be one of {DECIDED_BY}, got {self.decided_by!r}")
        if not isinstance(self.decided_at, dt.date) or isinstance(self.decided_at, dt.datetime):
            raise ValueError(f"decided_at must be a date, got {self.decided_at!r}")

    def to_json(self) -> dict:
        return dataclasses.asdict(self) | {"decided_at": self.decided_at.isoformat()}

    @classmethod
    def from_json(cls, d: dict) -> Deployment:
        unknown = sorted(set(d) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"deployment record has unknown keys {unknown}")
        return cls(**(d | {"decided_at": dt.date.fromisoformat(str(d["decided_at"]))}))


def deployment_path(store: Store) -> Path:
    return store.root / "models" / "deployment.json"


def history_path(store: Store) -> Path:
    return store.root / "models" / "deployment_history.jsonl"


def _from_train_report(store: Store) -> Deployment:
    path = store.root / "reports" / "train_report.json"
    if not path.exists():
        return Deployment("none", "train", "no deployment decision and no train report: nothing trained yet",
                          dt.date.today())
    rep = json.loads(path.read_text())
    rec = rep.get("recommendation")
    active = RECOMMENDATION_TO_ACTIVE.get(rec)
    if active is None:
        raise ValueError(f"{path}: unknown recommendation {rec!r}")
    created = str(rep.get("created_utc") or "")[:10]
    return Deployment(
        active, "train", f"train report recommendation: {rec} (walk-forward, before the holdout)",
        dt.date.fromisoformat(created) if created else dt.date.today(), rep.get("git_commit"), None,
    )


def read_deployment(store: Store) -> Deployment:
    """The current decision: deployment.json, else the train-report fallback (module docstring). Without
    deployment.json, a holdout that opened its labels (holdout/LABELS_OPENED.json) but wrote no
    holdout/RESULT.json is NOT DEPLOYED ("none" by the holdout), never the train recommendation.
    (The paths are holdout.opened_path / result_path; holdout.py imports deploy, so they are spelled here.)"""
    path = deployment_path(store)
    if path.exists():
        return Deployment.from_json(json.loads(path.read_text()))
    hold = store.root / "holdout"
    marker = hold / "LABELS_OPENED.json"
    if marker.exists() and not (hold / "RESULT.json").exists():
        try:
            opened = dt.date.fromisoformat(str(json.loads(marker.read_text()).get("opened_utc"))[:10])
        except (ValueError, AttributeError):
            opened = dt.date.today()
        return Deployment("none", "holdout", "holdout labels opened but evaluation not concluded; resolve by hand",
                          opened)
    return _from_train_report(store)


def write_deployment(store: Store, d: Deployment) -> Path:
    """Append `d` to deployment_history.jsonl (fsynced), then atomically replace deployment.json."""
    if not isinstance(d, Deployment):
        raise TypeError("write_deployment needs a Deployment")
    path = deployment_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(d.to_json(), sort_keys=True)
    with history_path(store).open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(d.to_json(), indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def read_history(store: Store) -> list[Deployment]:
    """Every decision ever written, oldest first."""
    path = history_path(store)
    if not path.exists():
        return []
    return [Deployment.from_json(json.loads(s)) for s in path.read_text().splitlines() if s.strip()]


# decisions taken about ONE models/final run (its metadata run_id is recorded in the Deployment); a
# "train" decision is the walk-forward recommendation and is not bound to a run
BOUND_BY = ("holdout", "retrain", "kill_switch")
NOT_DEPLOYED_RUN = "models/final is not the deployed run"


def deployment_mismatch(d: Deployment, final_run_id: str | None) -> str | None:
    """Why models/final (`final_run_id`) may not carry the decision `d`, or None when it may.

    A holdout / retrain decision is bound to the run it evaluated or promoted: any other models/final
    (a later `fit-final` or `train` + `fit-final` on the live locations) is NOT DEPLOYED. A kill switch
    inherits the run_id of the decision it replaced; one fired before any bound decision (run_id None)
    binds nothing."""
    if d.decided_by not in BOUND_BY or (d.decided_by == "kill_switch" and d.run_id is None):
        return None
    if final_run_id is not None and final_run_id == d.run_id:
        return None
    return f"{NOT_DEPLOYED_RUN}: final model {final_run_id} is not the deployed run {d.run_id} ({d.decided_by})"


def effective_deployment(d: Deployment, final_run_id: str | None) -> Deployment:
    """`d`, or a NOT DEPLOYED ("none") copy of it carrying the `deployment_mismatch` reason."""
    why = deployment_mismatch(d, final_run_id)
    return d if why is None else dataclasses.replace(d, active="none", reason=why)


def active_columns(df: pl.DataFrame, active: str) -> tuple[pl.Series, pl.Series]:
    """(rank_pct, prob) of the active model from a `pipeline.score` frame, as Float64 Series named
    "active_rank_pct" / "active_prob": the ensemble's rank_pct / prob, or B2's b2_rank_pct / b2_prob.
    "none": both all-null (nothing deployed: no rank and no probability is shown)."""
    if active not in ACTIVE:
        raise ValueError(f"active must be one of {ACTIVE}, got {active!r}")
    if active == "none":
        null = pl.Series([None] * df.height, dtype=pl.Float64)
        return null.alias("active_rank_pct"), null.alias("active_prob")
    rank, prob, _ = ACTIVE_SOURCE_COLS[active]
    missing = [c for c in (rank, prob) if c not in df.columns]
    if missing:
        raise ValueError(f"frame lacks {missing} needed for the active model {active!r}")
    return (df[rank].cast(pl.Float64).alias("active_rank_pct"), df[prob].cast(pl.Float64).alias("active_prob"))


def with_active_columns(df: pl.DataFrame, active: str) -> pl.DataFrame:
    """`df` plus ACTIVE_COLS: active_model (the name), active_rank_pct, active_prob (`active_columns`)
    and active_prob_calibrated (False for "none")."""
    rank, prob = active_columns(df, active)
    if active == "none":
        cal = pl.Series("active_prob_calibrated", [False] * df.height, dtype=pl.Boolean)
    else:
        src = ACTIVE_SOURCE_COLS[active][2]
        cal = (df[src].cast(pl.Boolean) if src in df.columns
               else pl.Series([False] * df.height, dtype=pl.Boolean)).alias("active_prob_calibrated")
    return df.with_columns(pl.lit(active, dtype=pl.String).alias("active_model"), rank, prob, cal)

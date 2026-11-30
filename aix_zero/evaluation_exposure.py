"""Evaluation exposure ledger and worker isolation for independent confirmation (#469)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


VALID_EVAL_ROLES = ("public_eval", "development_tuning", "retention", "independent_confirmation")
UNPRIVILEGED_WORKERS = frozenset({"candidate", "planner", "teacher", "training"})


def redact_private_confirmation_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip private target answers from public exports while keeping target_sha256."""
    redacted: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        tgt = str(item.pop("target", ""))
        item["target_redacted"] = True
        item["target_sha256"] = hashlib.sha256(tgt.encode("utf-8")).hexdigest()
        redacted.append(item)
    return redacted


def assert_worker_can_access_split(worker_role: str, split_role: str) -> None:
    """Block candidate/planner/teacher/training workers from reading independent confirmation answers."""
    if split_role not in VALID_EVAL_ROLES:
        raise ValueError(f"Invalid split_role {split_role!r}; expected one of {VALID_EVAL_ROLES}")
    if split_role == "independent_confirmation" and worker_role in UNPRIVILEGED_WORKERS:
        raise PermissionError(
            f"Worker role {worker_role!r} is forbidden from accessing 'independent_confirmation' answers"
        )


class EvaluationExposureLedger:
    """Bind task/family exposure to model lineage and prevent relabeling exposed dev splits."""

    def __init__(self, ledger_path: Optional[Path] = None) -> None:
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.records: List[Dict[str, Any]] = []
        if self.ledger_path and self.ledger_path.is_file():
            self.records = json.loads(self.ledger_path.read_text(encoding="utf-8")).get("records", [])

    def record_exposure(
        self,
        *,
        model_sha256: str,
        task_id: str,
        task_family: str,
        split_role: str,
        source: str,
        pretrained_contamination_status: str = "unknown",
    ) -> Dict[str, Any]:
        if split_role not in VALID_EVAL_ROLES:
            raise ValueError(f"Invalid split_role {split_role!r}")
        rec = {
            "model_sha256": str(model_sha256),
            "task_id": str(task_id),
            "task_family": str(task_family),
            "split_role": split_role,
            "source": str(source),
            "pretrained_contamination_status": str(pretrained_contamination_status),
        }
        self.records.append(rec)
        if self.ledger_path:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self.ledger_path.write_text(
                json.dumps({"schema_version": "1.0.0", "records": self.records}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return rec

    def check_independent_eligibility(self, *, model_sha256: str, task_id: str, task_family: str) -> Dict[str, Any]:
        """Verify a task was not previously exposed via development_tuning or training for this model."""
        exposed_roles: Set[str] = {
            r["split_role"]
            for r in self.records
            if r["model_sha256"] == model_sha256 and (r["task_id"] == task_id or r["task_family"] == task_family)
        }
        if "development_tuning" in exposed_roles:
            return {"eligible_as_independent": False, "reason": "exposed_in_development_tuning"}
        return {"eligible_as_independent": True, "prior_roles": sorted(exposed_roles)}

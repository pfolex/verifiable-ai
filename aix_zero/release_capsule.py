"""Evidence-bound release decision & reproducible experiment capsule (#470)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict


TYPED_DECISIONS = (
    "failed",
    "insufficient_evidence",
    "rejected",
    "eligible_for_review",
    "activated",
)


def build_evidence_bound_release_capsule(
    recipe_report: Dict[str, Any],
    *,
    output_path: Path,
    min_eval_cases: int = 2,
    min_retention_cases: int = 1,
    is_synthetic_fixture: bool = False,
    activate: bool = False,
) -> Dict[str, Any]:
    """Derive a fail-closed release decision from measured recipe evidence."""
    reasons = []
    decision = "eligible_for_review"

    if is_synthetic_fixture:
        decision = "insufficient_evidence"
        reasons.append("synthetic_fixture_cannot_support_release")
    elif not recipe_report.get("base_preserved", False) or not recipe_report.get("reload_verified", False):
        decision = "failed"
        reasons.append("base_integrity_or_reload_failed")
    elif not recipe_report.get("assistance_mode"):
        decision = "failed"
        reasons.append("missing_assistance_metadata")
    elif not recipe_report.get("paired_baseline_measured", True):
        decision = "insufficient_evidence"
        reasons.append("paired_baseline_not_measured")
    else:
        b_dev = recipe_report["baseline_dev"]
        c_dev = recipe_report["candidate_dev"]
        b_ret = recipe_report["baseline_retention"]
        c_ret = recipe_report["candidate_retention"]
        same_state = (
            recipe_report.get("base_state_sha256") is not None
            and recipe_report.get("base_state_sha256") == recipe_report.get("candidate_state_sha256")
        )

        if same_state and c_dev["correct"] > b_dev["correct"]:
            decision = "insufficient_evidence"
            reasons.append("identical_base_and_candidate_state_cannot_claim_gain")
        elif c_dev["total"] < int(min_eval_cases) or c_ret["total"] < int(min_retention_cases):
            decision = "insufficient_evidence"
            reasons.append("below_minimum_eval_or_retention_coverage")
        elif b_ret["correct"] == 0 and c_ret["correct"] == 0:
            decision = "insufficient_evidence"
            reasons.append("all_wrong_retention_cannot_imply_retained_capability")
        elif c_ret["correct"] < b_ret["correct"]:
            decision = "rejected"
            reasons.append("retention_regression")
        elif c_dev["correct"] <= b_dev["correct"]:
            decision = "rejected"
            reasons.append("no_paired_development_gain")
        else:
            reasons.append("paired_dev_gain_with_retention_preserved")

    if activate and decision == "eligible_for_review":
        decision = "activated"

    capsule = {
        "schema_version": "1.0.0",
        "recipe_id": recipe_report["recipe_id"],
        "subject_id": recipe_report["subject_id"],
        "decision": decision,
        "reasons": reasons,
        "identities": {
            "pack_manifest_sha256": recipe_report.get("pack_manifest_sha256"),
            "curriculum_sha256": recipe_report.get("curriculum_sha256"),
            "base_state_sha256": recipe_report["base_state_sha256"],
            "candidate_state_sha256": recipe_report["candidate_state_sha256"],
            "contract_id": recipe_report["contract_id"],
            "scorer_id": recipe_report["scorer_id"],
            "assistance_mode": recipe_report["assistance_mode"],
        },
        "measurements": {
            "baseline_dev_correct": recipe_report["baseline_dev"]["correct"],
            "candidate_dev_correct": recipe_report["candidate_dev"]["correct"],
            "dev_total": recipe_report["candidate_dev"]["total"],
            "baseline_retention_correct": recipe_report["baseline_retention"]["correct"],
            "candidate_retention_correct": recipe_report["candidate_retention"]["correct"],
            "retention_total": recipe_report["candidate_retention"]["total"],
            "tokens_used": recipe_report["tokens_used"],
            "elapsed_seconds": recipe_report["elapsed_seconds"],
        },
        "reproduction_status": "pending_second_operator",
    }
    canonical = json.dumps(capsule, sort_keys=True, separators=(",", ":")).encode("utf-8")
    capsule["capsule_sha256"] = hashlib.sha256(canonical).hexdigest()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(capsule, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return capsule


def verify_release_capsule(capsule_path: Path) -> Dict[str, Any]:
    """Verify release capsule digest against tampering."""
    raw = json.loads(Path(capsule_path).read_text(encoding="utf-8"))
    recorded = raw.pop("capsule_sha256", None)
    actual = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if recorded != actual:
        raise ValueError("Tampered release capsule: capsule_sha256 mismatch")
    if raw.get("decision") not in TYPED_DECISIONS:
        raise ValueError(f"Invalid capsule decision: {raw.get('decision')!r}")
    return {**raw, "capsule_sha256": recorded}

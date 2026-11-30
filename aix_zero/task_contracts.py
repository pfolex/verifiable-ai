"""Versioned shared task contracts and task-appropriate post-generation scoring (#467)."""

from __future__ import annotations

from fractions import Fraction
import re
from typing import Any, Dict, Optional, Sequence

from aix_zero.meta_ai_autopilot import score_rational_or_probability
from aix_zero.swe_three_arm_benchmark import evaluate_patch_in_disposable_git_worktree


def _extract_ans(text: str) -> str:
    m = re.search(r"<ans>(.*?)</ans>", text, re.S)
    return (m.group(1) if m else text).strip()


TASK_CONTRACT_VERSION = "1.0.0"

TASK_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "rational_exact": {
        "schema_version": TASK_CONTRACT_VERSION,
        "contract_id": "rational_exact",
        "target_format": "rational_or_integer",
        "scorer_id": "score_rational_exact",
        "scorer_version": "1.0.0",
        "max_new_tokens": 36,
        "expected_artifact": "xml_ans_or_numeric_completion",
    },
    "multiple_choice": {
        "schema_version": TASK_CONTRACT_VERSION,
        "contract_id": "multiple_choice",
        "target_format": "option_letter",
        "scorer_id": "score_multiple_choice",
        "scorer_version": "1.0.0",
        "max_new_tokens": 16,
        "expected_artifact": "single_option_letter",
    },
    "python_expression": {
        "schema_version": TASK_CONTRACT_VERSION,
        "contract_id": "python_expression",
        "target_format": "python_value_repr",
        "scorer_id": "score_python_expression_output",
        "scorer_version": "1.0.0",
        "max_new_tokens": 24,
        "expected_artifact": "exact_python_repr",
    },
    "isolated_code_patch": {
        "schema_version": TASK_CONTRACT_VERSION,
        "contract_id": "isolated_code_patch",
        "target_format": "unified_diff",
        "scorer_id": "evaluate_patch_in_disposable_git_worktree",
        "scorer_version": "1.0.0",
        "max_new_tokens": 256,
        "expected_artifact": "verified_unified_diff",
    },
}


def validate_task_contract(contract_id: str) -> Dict[str, Any]:
    """Validate and return a registered task contract before spending training compute."""
    if contract_id not in TASK_CONTRACTS:
        raise ValueError(f"Unsupported task contract {contract_id!r}; supported: {sorted(TASK_CONTRACTS)}")
    return dict(TASK_CONTRACTS[contract_id])


def score_task_completion(
    *,
    contract_id: str,
    completion: str,
    gold: str,
    valid_options: Sequence[str] = ("A", "B", "C", "D"),
    code_task: Optional[Dict[str, Any]] = None,
    scorer_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Score a generated completion using the task-appropriate immutable scorer."""
    contract = validate_task_contract(contract_id)
    if scorer_override is not None and scorer_override != contract["scorer_id"]:
        raise ValueError(
            f"Scorer mismatch for contract {contract_id!r}: cannot apply {scorer_override!r}, expected {contract['scorer_id']!r}"
        )

    ans = _extract_ans(completion)
    if contract_id == "rational_exact":
        res = score_rational_or_probability(completion, gold, is_probability=False)
        return {
            "contract_id": contract_id,
            "scorer_id": contract["scorer_id"],
            "correct": res["score"] == 1.0,
            "score": float(res["score"]),
            "extracted_answer": res.get("predicted"),
        }

    if contract_id == "multiple_choice":
        allowed = {str(o).upper() for o in valid_options}
        cand = ans.upper()
        if cand not in allowed:
            return {
                "contract_id": contract_id,
                "scorer_id": contract["scorer_id"],
                "correct": False,
                "score": 0.0,
                "extracted_answer": cand,
                "error": f"invalid_option:{cand}",
            }
        ok = cand == str(gold).strip().upper()
        return {
            "contract_id": contract_id,
            "scorer_id": contract["scorer_id"],
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "extracted_answer": cand,
        }

    if contract_id == "python_expression":
        if not ans:
            return {
                "contract_id": contract_id,
                "scorer_id": contract["scorer_id"],
                "correct": False,
                "score": 0.0,
                "extracted_answer": ans,
                "error": "empty_output",
            }
        ok = ans == str(gold).strip()
        return {
            "contract_id": contract_id,
            "scorer_id": contract["scorer_id"],
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "extracted_answer": ans,
        }

    # isolated_code_patch
    if code_task is None:
        raise ValueError("isolated_code_patch requires code_task metadata")
    patch_res = evaluate_patch_in_disposable_git_worktree(code_task, completion)
    return {
        "contract_id": contract_id,
        "scorer_id": contract["scorer_id"],
        "correct": bool(patch_res["verified_pass"]),
        "score": 1.0 if patch_res["verified_pass"] else 0.0,
        "failure_reason": patch_res.get("failure_reason"),
    }

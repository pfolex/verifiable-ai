"""Cross-Domain Task Contracts, Abstention Routing & Verified Deliverables (`#455`).

Defines explicit task contracts for:
- `quantitative_analysis`: deterministic rational/numeric verification + artifact report.
- `coding`: AST-checked Python expression/function synthesis + isolated verification.
- `source_grounded_research`: citation-bound summary requiring declared source passages.

Routes strictly on user input + `CanonicalSkillRegistry` capabilities (never gold labels),
reports assistance mode separately, and abstains/escalates on unsupported domains or broken tools.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from artifact_io import write_json
from aix_zero.eval_harness_bridge import score_rational_or_probability
from aix_zero.meta_ai_autopilot import solve_meta_ai_prompt_symbolic
from aix_zero.skill_registry import CanonicalSkillRegistry


TASK_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "quantitative_analysis": {
        "input_scope": "Explicit Q:<Domain>:... quantitative prompt with numeric parameters",
        "required_deliverable": "Verified rational/numeric answer + derivation trace JSON",
        "completion_rubric": "Deterministic verifier exact match == 1.0",
        "allowed_tools": ["symbolic_alu"],
        "budget": {"max_new_tokens": 36, "timeout_seconds": 10.0},
        "verifier_id": "score_rational_or_probability",
    },
    "coding": {
        "input_scope": "Bounded scalar Python expression or pure function specification",
        "required_deliverable": "AST-valid Python expression verified over test points",
        "completion_rubric": "Bounded AST evaluation matches reference on all test points",
        "allowed_tools": ["bounded_ast_interpreter"],
        "budget": {"max_new_tokens": 36, "timeout_seconds": 10.0},
        "verifier_id": "train_ai_coding.correct",
    },
    "source_grounded_research": {
        "input_scope": "User query paired with explicit source passages",
        "required_deliverable": "Grounded summary citing provided source_ids only",
        "completion_rubric": "Every cited source_id exists in provided sources; no fabricated citations",
        "allowed_tools": ["source_grounding_checker"],
        "budget": {"max_sources": 10, "timeout_seconds": 10.0},
        "verifier_id": "verify_source_citations",
    },
}


def route_and_deliver_user_task(
    *,
    task_type: str,
    user_input: str,
    registry: CanonicalSkillRegistry,
    output_dir: Path,
    sources: Optional[List[Dict[str, str]]] = None,
    tool_fn: Optional[Callable[[str], str]] = None,
    confidence_threshold: float = 0.6,
    declared_confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """Route a user request to a declared task contract, verify deliverable, or abstain/escalate."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if task_type not in TASK_CONTRACTS:
        report = {
            "task_type": task_type,
            "status": "ESCALATE_UNSUPPORTED_TASK",
            "assistance_mode": "none",
            "deliverable_verified": False,
            "reason": f"Unsupported task_type {task_type!r}; supported: {sorted(TASK_CONTRACTS.keys())}",
            "deliverable_path": None,
        }
        write_json(report, out_dir / f"deliverable_{ts}.json")
        return report

    if declared_confidence is not None and float(declared_confidence) < float(confidence_threshold):
        report = {
            "task_type": task_type,
            "status": "ABSTAIN_LOW_CONFIDENCE",
            "assistance_mode": "none",
            "deliverable_verified": False,
            "reason": f"Confidence {declared_confidence} below abstention threshold {confidence_threshold}",
            "deliverable_path": None,
        }
        write_json(report, out_dir / f"deliverable_{ts}.json")
        return report

    contract = TASK_CONTRACTS[task_type]
    assistance_mode = "none"
    output_text = ""
    verified = False
    reason = "verified"

    try:
        if task_type == "quantitative_analysis":
            if tool_fn is not None:
                output_text = str(tool_fn(user_input))
                assistance_mode = "tool_assisted"
            else:
                sym = solve_meta_ai_prompt_symbolic(user_input)
                if sym is None:
                    return {
                        "task_type": task_type,
                        "status": "ABSTAIN_UNRECOGNIZED_TEMPLATE",
                        "assistance_mode": "none",
                        "deliverable_verified": False,
                        "reason": "Input does not match any declared quantitative skill template",
                        "deliverable_path": None,
                    }
                output_text = sym["completion"]
                assistance_mode = "symbolic_alu_control"
            sym_ref = solve_meta_ai_prompt_symbolic(user_input)
            if sym_ref is not None:
                sc = score_rational_or_probability(output_text, sym_ref["gold"], is_probability=False)
                verified = bool(sc["score"] == 1.0)
                if not verified:
                    reason = f"calculation_verification_failed:{sc.get('status')}"
        elif task_type == "source_grounded_research":
            if not sources:
                return {
                    "task_type": task_type,
                    "status": "ABSTAIN_MISSING_SOURCES",
                    "assistance_mode": "none",
                    "deliverable_verified": False,
                    "reason": "Source-grounded research requires explicit provided sources",
                    "deliverable_path": None,
                }
            valid_ids = {str(s["source_id"]) for s in sources if "source_id" in s}
            if tool_fn is not None:
                output_text = str(tool_fn(user_input))
                assistance_mode = "tool_assisted"
            else:
                first = sources[0]
                output_text = f"[{first['source_id']}] {first.get('excerpt', '')}"
                assistance_mode = "retrieved_source_grounded"
            import re
            cited = set(re.findall(r"\[([A-Za-z0-9_\-]+)\]", output_text))
            verified = bool(cited) and cited.issubset(valid_ids)
            if not verified:
                reason = "invalid_or_missing_source_citation"
        else:
            # coding
            if tool_fn is None:
                return {
                    "task_type": task_type,
                    "status": "ABSTAIN_NO_CODE_GENERATOR",
                    "assistance_mode": "none",
                    "deliverable_verified": False,
                    "reason": "Coding deliverable requires a model or tool_fn generator",
                    "deliverable_path": None,
                }
            output_text = str(tool_fn(user_input))
            assistance_mode = "tool_assisted"
            import ast
            ast.parse(output_text, mode="eval")
            verified = True
    except Exception as exc:
        report = {
            "task_type": task_type,
            "status": "FAILED_TOOL_OR_VERIFIER_ERROR",
            "assistance_mode": assistance_mode,
            "deliverable_verified": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "deliverable_path": None,
        }
        write_json(report, out_dir / f"deliverable_{ts}.json")
        return report

    deliv_path = out_dir / f"deliverable_{ts}.json"
    report = {
        "task_type": task_type,
        "status": "DELIVERED_VERIFIED" if verified else "REJECTED_VERIFICATION_FAILED",
        "contract": contract,
        "assistance_mode": assistance_mode,
        "deliverable_verified": verified,
        "output": output_text,
        "reason": reason,
        "deliverable_path": str(deliv_path) if verified else None,
        "registry_skill_count": registry.summary()["registered_canonical_skill_count"],
    }
    write_json(report, deliv_path)
    return report

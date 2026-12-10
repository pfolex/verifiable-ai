"""Task-Aware Reasoning Budgets & Calibrated Early Stopping (#527).

Routes generation token budgets and candidate-retry caps strictly from
observable prompt signals (never evaluator answers), accounts for all retries
and tokens, and supports confidence-calibrated early stopping across candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Sequence

import torch

from aix_zero.architecture import AIXZeroModel


@dataclass(frozen=True)
class ReasoningBudget:
    tier: str
    max_new_tokens: int
    num_candidates: int
    inflight_alu: bool
    early_stop_value_threshold: float


def route_reasoning_budget(prompt: str) -> ReasoningBudget:
    """Assign token/retry/ALU budget strictly from observable prompt signals (#527)."""
    p = str(prompt)
    p_low = p.lower()
    if "q:lookup:" in p_low:
        return ReasoningBudget(
            tier="lookup_fast",
            max_new_tokens=64,
            num_candidates=1,
            inflight_alu=False,
            early_stop_value_threshold=0.80,
        )
    if "q:pyeval:" in p_low or "q:pysynth:" in p_low or "def " in p_low or "class " in p_low or "import " in p_low:
        return ReasoningBudget(
            tier="code_deep",
            max_new_tokens=256,
            num_candidates=2,
            inflight_alu=True,
            early_stop_value_threshold=0.90,
        )
    if "[sme_shard_context]" in p_low or "q:deduce:" in p_low or "q:route:" in p_low or "q:policy:" in p_low or "q:apply:" in p_low:
        return ReasoningBudget(
            tier="deduction_medium",
            max_new_tokens=128,
            num_candidates=2,
            inflight_alu=True,
            early_stop_value_threshold=0.85,
        )
    return ReasoningBudget(
        tier="default_full",
        max_new_tokens=256,
        num_candidates=2,
        inflight_alu=True,
        early_stop_value_threshold=0.90,
    )


@torch.inference_mode()
def generate_with_budget(
    model: AIXZeroModel,
    tokenizer,
    prompt: str,
    *,
    budget: ReasoningBudget,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Run candidate generation with calibrated early stopping and full retry accounting."""
    model.eval()
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    t0 = time.perf_counter()

    best_comp = ""
    best_val = -1.0
    attempts = 0
    generated_tokens = 0
    early_stopped = False

    for c_idx in range(max(1, int(budget.num_candidates))):
        attempts += 1
        gen_ids, val_score, _ = model.generate_verified(
            p_ids,
            eos_id=tokenizer.eos_id,
            max_new_tokens=int(budget.max_new_tokens),
            num_candidates=1,
            temperature=float(temperature) if c_idx > 0 else 0.0,
            tokenizer=tokenizer,
            inflight_alu=bool(budget.inflight_alu),
            use_cache=True,
        )
        comp_ids = gen_ids[len(p_ids) :]
        generated_tokens += len(comp_ids)
        comp = tokenizer.decode(comp_ids, skip_special=False)
        has_ans = "<ans>" in comp and "</ans>" in comp

        if val_score > best_val or (not best_comp and comp):
            best_val = float(val_score)
            best_comp = comp

        if has_ans and float(val_score) >= float(budget.early_stop_value_threshold):
            early_stopped = True
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "budget_tier": budget.tier,
        "completion": best_comp,
        "value_score": round(best_val, 4),
        "attempts": attempts,
        "retries": max(0, attempts - 1),
        "generated_tokens": generated_tokens,
        "early_stopped": early_stopped,
        "latency_ms": round(elapsed_ms, 3),
    }


@torch.inference_mode()
def _infer_expected_answer_type(prompt: str) -> str:
    """Infer coarse expected answer type from structured prompt headers (#590)."""
    p = str(prompt)
    if "Q:Route:" in p or "Q:Policy:" in p:
        return "policy_label"
    if "Q:PyEval:" in p or "Q:Deduce: Compute" in p:
        return "numeric"
    if "Q:PySynth:" in p or "Q:Apply:" in p:
        return "symbolic"
    return "any"


def _matches_expected_type(ans: str, expected_type: str) -> bool:
    if expected_type == "policy_label":
        return ans in ("SCALE_UP", "OK", "ALERT")
    if expected_type == "numeric":
        return ans.lstrip("-").isdigit()
    if expected_type == "symbolic":
        return bool(ans) and not ans.isdigit()
    return True


def generate_self_consistent(
    model: AIXZeroModel,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    n_samples: int = 3,
    temperature: float = 0.35,
    inflight_alu: bool = True,
    batched: bool = True,
) -> Dict[str, Any]:
    """Sample `n_samples` ALU-verified traces and type-aware majority-vote `<ans>` (#584, #590, #594)."""
    from collections import defaultdict
    from aix_zero.context_deduction_curriculum import _sample_rollout

    model.eval()
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    k = max(1, int(n_samples))
    expected_type = _infer_expected_answer_type(prompt)
    votes: Dict[str, float] = defaultdict(float)
    best_by_ans: Dict[str, str] = {}
    candidates: List[Dict[str, Any]] = []

    if batched and not inflight_alu and k > 1:
        raw_seqs = model.generate_batched_candidates(
            p_ids,
            tokenizer.eos_id,
            n_samples=k,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
        )
    else:
        raw_seqs = [
            _sample_rollout(
                model,
                tokenizer,
                p_ids,
                max_new_tokens=int(max_new_tokens),
                temperature=(0.0 if i == 0 else float(temperature)),
                inflight_alu=bool(inflight_alu),
            )
            for i in range(k)
        ]

    for i, g_ids in enumerate(raw_seqs):
        comp = tokenizer.decode(g_ids[len(p_ids) :], skip_special=False)
        has_fmt = "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp
        ans = comp.split("<ans>", 1)[1].split("</ans>", 1)[0].strip() if "<ans>" in comp and "</ans>" in comp else comp.strip()
        type_ok = _matches_expected_type(ans, expected_type)
        # Anchor candidate 0 (greedy t=0.0) so 2 noisy off-type samples cannot outvote it (#590)
        base = 1.6 if i == 0 else 1.0
        weight = base + (0.5 if has_fmt else 0.0) + (0.6 if type_ok else -0.4)
        votes[ans] += max(0.1, weight)
        best_by_ans.setdefault(ans, comp)
        candidates.append(
            {"sample": i, "ans": ans, "format_ok": has_fmt, "type_ok": type_ok, "weight": round(max(0.1, weight), 3)}
        )

    chosen_ans = max(votes.items(), key=lambda kv: kv[1])[0]
    return {
        "answer": chosen_ans,
        "completion": best_by_ans[chosen_ans],
        "n_samples": k,
        "votes": dict(votes),
        "candidates": candidates,
    }


def generate_verified_reranked(
    model: AIXZeroModel,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    n_samples: int = 8,
    temperature: float = 0.35,
    verifier_mode: str = "auto",
    inflight_alu: bool = True,
) -> Dict[str, Any]:
    """Batched prefix-KV candidate generation + symbolic ALU/AST/type reranking (#597, #601)."""
    import ast
    from collections import defaultdict
    from aix_zero.architecture import evaluate_inflight_subexpr
    from aix_zero.context_deduction_curriculum import _sample_rollout

    model.eval()
    p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    k = max(1, int(n_samples))
    if inflight_alu:
        alu_greedy = _sample_rollout(
            model,
            tokenizer,
            p_ids,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
            inflight_alu=True,
        )
        if k > 1:
            sampled = model.generate_batched_candidates(
                p_ids,
                tokenizer.eos_id,
                n_samples=k - 1,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
            )
            raw_seqs = [alu_greedy] + sampled
        else:
            raw_seqs = [alu_greedy]
    else:
        raw_seqs = model.generate_batched_candidates(
            p_ids,
            tokenizer.eos_id,
            n_samples=k,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
        )

    expected_type = _infer_expected_answer_type(prompt)
    is_code = str(verifier_mode).lower() == "ast" or "Q:Code:" in str(prompt)
    votes: Dict[str, float] = defaultdict(float)
    best_by_ans: Dict[str, str] = {}
    candidates: List[Dict[str, Any]] = []

    for i, g_ids in enumerate(raw_seqs):
        comp = tokenizer.decode(g_ids[len(p_ids) :], skip_special=False)
        has_fmt = "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp
        ans = (
            comp.split("<ans>", 1)[1].split("</ans>", 1)[0].strip()
            if "<ans>" in comp and "</ans>" in comp
            else comp.strip()
        )
        type_ok = _matches_expected_type(ans, expected_type)

        alu_ok = False
        if "<think>" in comp and "</think>" in comp:
            think_body = comp.split("<think>", 1)[1].split("</think>", 1)[0]
            if "=" in think_body:
                lhs = think_body.split("=", 1)[0] + "="
                rhs = think_body.split("=", 1)[1].strip()
                alu_chk = evaluate_inflight_subexpr(f"<think>{lhs}", None)
                if alu_chk is not None and str(alu_chk[1]) == rhs:
                    alu_ok = True

        ast_ok: Optional[bool] = None
        if is_code:
            try:
                ast.parse(ans, mode="eval")
                ast_ok = bool(ans)
            except Exception:
                ast_ok = False

        score = (
            (1.8 if i == 0 else 0.0)
            + (1.5 if has_fmt else 0.2)
            + (1.0 if type_ok else -0.8)
            + (1.2 if alu_ok else 0.0)
            + ((1.5 if ast_ok else -1.0) if ast_ok is not None else 0.0)
        )
        weight = max(0.05, score)
        votes[ans] += weight
        best_by_ans.setdefault(ans, comp)
        candidates.append({
            "sample": i,
            "ans": ans,
            "format_ok": has_fmt,
            "type_ok": type_ok,
            "alu_ok": alu_ok,
            "ast_ok": ast_ok,
            "weight": round(weight, 3),
        })

    chosen_ans = max(votes.items(), key=lambda kv: kv[1])[0]
    return {
        "answer": chosen_ans,
        "completion": best_by_ans[chosen_ans],
        "n_samples": k,
        "votes": dict(votes),
        "candidates": candidates,
    }


def evaluate_budget_pareto(
    model: AIXZeroModel,
    tokenizer,
    rows: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """Compare fixed-budget baseline vs task-aware adaptive budget on identical rows (#527)."""
    fixed_budget = ReasoningBudget(
        tier="fixed_baseline",
        max_new_tokens=256,
        num_candidates=2,
        inflight_alu=True,
        early_stop_value_threshold=2.0,  # disable early stop for fixed baseline
    )

    def _run_policy(adaptive: bool) -> Dict[str, Any]:
        correct = 0
        total_ms = 0.0
        total_toks = 0
        total_attempts = 0
        early_stops = 0
        for row in rows:
            b = route_reasoning_budget(row["prompt"]) if adaptive else fixed_budget
            res = generate_with_budget(model, tokenizer, row["prompt"], budget=b, temperature=0.2)
            comp = res["completion"]
            pred = comp.split("<ans>", 1)[1].split("</ans>", 1)[0].strip() if "<ans>" in comp and "</ans>" in comp else comp.strip()
            if pred == str(row["gold"]):
                correct += 1
            total_ms += res["latency_ms"]
            total_toks += res["generated_tokens"]
            total_attempts += res["attempts"]
            if res["early_stopped"]:
                early_stops += 1
        n = max(1, len(rows))
        return {
            "accuracy": round(correct / n, 4),
            "correct": correct,
            "total": len(rows),
            "total_latency_ms": round(total_ms, 2),
            "total_generated_tokens": total_toks,
            "total_attempts": total_attempts,
            "early_stops": early_stops,
        }

    fixed_rep = _run_policy(adaptive=False)
    adaptive_rep = _run_policy(adaptive=True)
    return {
        "fixed_baseline": fixed_rep,
        "adaptive_budget": adaptive_rep,
        "token_savings_ratio": round(
            1.0 - (adaptive_rep["total_generated_tokens"] / max(1, fixed_rep["total_generated_tokens"])),
            4,
        ),
        "latency_savings_ratio": round(
            1.0 - (adaptive_rep["total_latency_ms"] / max(1e-6, fixed_rep["total_latency_ms"])),
            4,
        ),
    }


def generate_self_improve_reranked(
    model: AIXZeroModel,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    n_samples: int = 4,
    verifier_mode: str = "auto",
) -> Dict[str, Any]:
    """Two-pass verifier-guided self-correction rollout (#761)."""
    pass1 = generate_verified_reranked(
        model,
        tokenizer,
        prompt,
        max_new_tokens=int(max_new_tokens),
        n_samples=int(n_samples),
        verifier_mode=verifier_mode,
        inflight_alu=True,
    )
    top1 = pass1["candidates"][0] if pass1.get("candidates") else {}
    if top1.get("ast_ok") and float(top1.get("score", 0.0)) >= 1.5:
        return {**pass1, "self_corrected": False, "passes": 1}
    hint = (
        f"{prompt}\n[SELF_IMPROVE_HINT: fix format <think>...</think><ans>...</ans> "
        f"and verify grounded operands (prev_score={top1.get('score', 0.0)})]"
    )
    pass2 = generate_verified_reranked(
        model,
        tokenizer,
        hint,
        max_new_tokens=int(max_new_tokens),
        n_samples=int(n_samples),
        verifier_mode=verifier_mode,
        inflight_alu=True,
    )
    top2 = pass2["candidates"][0] if pass2.get("candidates") else {}
    chosen = pass2 if float(top2.get("score", 0.0)) >= float(top1.get("score", 0.0)) else pass1
    return {**chosen, "self_corrected": True, "passes": 2}

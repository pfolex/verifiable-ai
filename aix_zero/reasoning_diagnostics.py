"""Reasoning Failure-Mode & Token-Efficiency Diagnostics for AIX (#589-#592).

Analyzes held-out deduction predictions across `kind_0..kind_9`, classifies
failure modes (format drift, false conflict/abstain, ALU arithmetic mismatch,
operand/identifier copy errors, policy label mismatches), and produces
structured recommendations for SFT/RLVR/decoding tuning.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from aix_zero.architecture import evaluate_inflight_subexpr


def extract_think_and_ans(completion: str) -> Dict[str, Any]:
    """Parse `<think>...</think><ans>...</ans>` tags from a model completion."""
    raw = str(completion)
    has_think = "<think>" in raw and "</think>" in raw
    has_ans = "<ans>" in raw and "</ans>" in raw
    think_body = raw.split("<think>", 1)[1].split("</think>", 1)[0].strip() if has_think else ""
    ans_body = raw.split("<ans>", 1)[1].split("</ans>", 1)[0].strip() if has_ans else raw.strip()
    return {
        "format_ok": has_think and has_ans,
        "think": think_body,
        "ans": ans_body,
    }


def classify_deduction_failure(
    row: Dict[str, str],
    pred: str,
    raw_completion: str,
) -> str:
    """Classify a single deduction prediction into a deterministic failure category."""
    gold = str(row.get("gold", "")).strip()
    pred_s = str(pred).strip()
    if pred_s == gold:
        return "correct"

    parsed = extract_think_and_ans(raw_completion)
    if not parsed["format_ok"]:
        return "format_error"

    if pred_s == "CONFLICT" and gold != "CONFLICT":
        return "false_conflict"
    if pred_s == "INSUFFICIENT_EVIDENCE" and gold != "INSUFFICIENT_EVIDENCE":
        return "false_abstain"
    if gold == "CONFLICT" and pred_s != "CONFLICT":
        return "missed_conflict"
    if gold == "INSUFFICIENT_EVIDENCE" and pred_s != "INSUFFICIENT_EVIDENCE":
        return "missed_abstain"

    prompt = str(row.get("prompt", ""))
    if "Q:Route:" in prompt or "Q:Policy:" in prompt:
        return "policy_label_mismatch"

    think = parsed["think"]
    if "=" in think and any(op in think for op in ("+", "-", "*")):
        lhs = think.split("=", 1)[0].strip()
        rhs = think.split("=", 1)[1].strip()
        alu_res = evaluate_inflight_subexpr(f"<think>{lhs}=", None)
        if alu_res is not None and str(alu_res[1]) != rhs:
            return "alu_arithmetic_mismatch"
        return "operand_or_key_copy_error"

    kind = str(row.get("kind", ""))
    if kind in ("kind_0", "kind_4", "kind_6", "kind_9"):
        return "operand_or_key_copy_error"

    return "other_mismatch"


def build_diagnostic_recommendations(
    failure_counts: Dict[str, int],
    per_kind: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Generate targeted training/decoding recommendations from observed failures."""
    recs: List[str] = []
    if failure_counts.get("format_error", 0) > 0:
        recs.append("Increase SFT steps or payload_weight to stabilize <think></think><ans></ans> tags.")
    if failure_counts.get("false_conflict", 0) > 0 or failure_counts.get("false_abstain", 0) > 0:
        recs.append("Use stratified RLVR without asymmetric conflict/abstain penalties (#590).")
    if failure_counts.get("missed_conflict", 0) > 0 or failure_counts.get("missed_abstain", 0) > 0:
        recs.append("Enable hard_oversample=True and stratified RLVR for kind_5 and kind_8 (#590).")
    if failure_counts.get("alu_arithmetic_mismatch", 0) > 0:
        recs.append("Enable inflight_alu=True during decoding to eliminate arithmetic slips.")
    if failure_counts.get("operand_or_key_copy_error", 0) > 0:
        recs.append("Enable use_vocab_copy_head=True and char_identifiers=True for unseen key copying (#586, #591).")
    if failure_counts.get("policy_label_mismatch", 0) > 0:
        recs.append("Use type-aware self-consistency voting with greedy anchor (#590).")

    weak_kinds = [
        k for k, v in sorted(per_kind.items()) if float(v.get("accuracy", 0.0)) < 0.5
    ]
    if weak_kinds:
        recs.append(f"Prioritize Stage-2 oversampling on weak kinds: {', '.join(weak_kinds)}.")
    if not recs:
        recs.append("All diagnostic checks nominal; scale to longer context or multi-shard distractors.")
    return recs


def diagnose_deduction_report(
    rows: Sequence[Dict[str, str]],
    completions: Sequence[str],
) -> Dict[str, Any]:
    """Analyze `(rows, completions)` and return a structured diagnostic summary."""
    if len(rows) != len(completions):
        raise ValueError(f"Length mismatch: {len(rows)} rows vs {len(completions)} completions")

    failure_counts: Counter[str] = Counter()
    per_kind_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    per_kind_failures: Dict[str, Counter[str]] = defaultdict(Counter)
    comp_lengths: List[int] = []
    samples: List[Dict[str, Any]] = []

    for row, comp in zip(rows, completions):
        parsed = extract_think_and_ans(comp)
        pred = parsed["ans"]
        kind = str(row.get("kind", "unknown"))
        category = classify_deduction_failure(row, pred, comp)

        failure_counts[category] += 1
        per_kind_counts[kind]["total"] += 1
        if category == "correct":
            per_kind_counts[kind]["correct"] += 1
        else:
            per_kind_failures[kind][category] += 1
            if len(samples) < 10:
                samples.append({
                    "kind": kind,
                    "gold": row.get("gold", ""),
                    "pred": pred,
                    "category": category,
                    "raw": comp,
                })
        comp_lengths.append(len(comp))

    total = len(rows)
    correct = int(failure_counts.get("correct", 0))
    per_kind: Dict[str, Dict[str, Any]] = {}
    for k in sorted(per_kind_counts.keys()):
        c = per_kind_counts[k]["correct"]
        t = per_kind_counts[k]["total"]
        per_kind[k] = {
            "correct": c,
            "total": t,
            "accuracy": round(c / max(1, t), 4),
            "failures": dict(per_kind_failures[k]),
        }

    recs = build_diagnostic_recommendations(dict(failure_counts), per_kind)
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / max(1, total), 4),
        "mean_completion_chars": round(sum(comp_lengths) / max(1, len(comp_lengths)), 2),
        "failure_counts": dict(failure_counts),
        "per_kind": per_kind,
        "failure_samples": samples,
        "recommendations": recs,
    }


def run_reasoning_diagnostics(
    checkpoint_path: Path,
    tokenizer_path: Path,
    *,
    tier: str = "8m",
    eval_count: int = 50,
    max_seq_len: int = 512,
    use_vocab_copy_head: bool = True,
    inflight_alu: bool = True,
    self_consistency_k: int = 1,
) -> Dict[str, Any]:
    """Load a checkpoint + tokenizer and run full failure-mode diagnostics on heldout_eval."""
    from safetensors.torch import load_file
    from aix_zero.architecture import AIXZeroModel
    from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
    from aix_zero.context_deduction_curriculum import (
        _sample_rollout,
        build_context_deduction_rows,
    )
    from aix_zero.reasoning_budget import generate_self_consistent
    from aix_zero.scaled_pretraining import (
        build_scaled_8m_cpu_config,
        build_scaled_30m_config,
        build_scaled_100m_moe_config,
    )

    tok = AIXSubwordTokenizer.load(Path(tokenizer_path))
    tier_l = str(tier).lower()
    if tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=int(max_seq_len))
    elif tier_l == "37m":
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=int(max_seq_len))
    else:
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=int(max_seq_len))
    cfg.use_vocab_copy_head = bool(use_vocab_copy_head)

    model = AIXZeroModel(cfg)
    model.load_state_dict(load_file(str(checkpoint_path)), strict=False)
    model.eval()

    rows = build_context_deduction_rows("heldout_eval", count=int(eval_count), seed=9999)
    completions: List[str] = []
    for row in rows:
        if int(self_consistency_k) > 1:
            sc = generate_self_consistent(
                model,
                tok,
                row["prompt"],
                max_new_tokens=40,
                n_samples=int(self_consistency_k),
                inflight_alu=bool(inflight_alu),
            )
            completions.append(str(sc["completion"]))
        else:
            p_ids = tok.encode(row["prompt"], add_bos=True, add_eos=False)
            g_ids = _sample_rollout(
                model,
                tok,
                p_ids,
                max_new_tokens=40,
                temperature=0.0,
                inflight_alu=bool(inflight_alu),
            )
            completions.append(tok.decode(g_ids[len(p_ids) :], skip_special=False))

    rep = diagnose_deduction_report(rows, completions)
    rep["checkpoint_path"] = str(checkpoint_path)
    rep["inflight_alu"] = bool(inflight_alu)
    rep["self_consistency_k"] = int(self_consistency_k)
    return rep


def run_targeted_rlvr_from_diagnostics(
    checkpoint_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    *,
    tier: str = "8m",
    eval_count: int = 50,
    train_count: int = 400,
    rlvr_steps: int = 60,
    weak_threshold: float = 0.75,
    use_vocab_copy_head: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Diagnose weak kinds, run surgical stratified RLVR with 20% anchor retention, and re-evaluate (#598)."""
    import random
    from safetensors.torch import load_file, save_file
    from aix_zero.architecture import AIXZeroModel
    from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
    from aix_zero.context_deduction_curriculum import (
        build_context_deduction_rows,
        run_context_deduction_rlvr,
    )
    from aix_zero.scaled_pretraining import (
        build_scaled_8m_cpu_config,
        build_scaled_30m_config,
        build_scaled_100m_moe_config,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    before = run_reasoning_diagnostics(
        checkpoint_path,
        tokenizer_path,
        tier=tier,
        eval_count=int(eval_count),
        use_vocab_copy_head=bool(use_vocab_copy_head),
        inflight_alu=True,
    )
    weak_kinds = sorted(
        k for k, v in before["per_kind"].items() if float(v.get("accuracy", 0.0)) < float(weak_threshold)
    )

    tok = AIXSubwordTokenizer.load(Path(tokenizer_path))
    tier_l = str(tier).lower()
    if tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=512)
    elif tier_l == "37m":
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=512)
    else:
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=512)
    cfg.use_vocab_copy_head = bool(use_vocab_copy_head)

    model = AIXZeroModel(cfg)
    model.load_state_dict(load_file(str(checkpoint_path)), strict=False)

    all_train = build_context_deduction_rows("train", count=int(train_count), seed=int(seed))
    rng = random.Random(int(seed))
    if weak_kinds:
        weak_set = set(weak_kinds)
        weak_rows = [r for r in all_train if r["kind"] in weak_set]
        strong_rows = [r for r in all_train if r["kind"] not in weak_set]
        anchor_n = max(1, int(0.25 * len(weak_rows))) if strong_rows else 0
        anchor_rows = rng.sample(strong_rows, min(anchor_n, len(strong_rows))) if anchor_n > 0 else []
        targeted_rows = weak_rows + anchor_rows
    else:
        targeted_rows = all_train

    rlvr_rep = run_context_deduction_rlvr(
        model,
        tok,
        targeted_rows,
        rlvr_steps=int(rlvr_steps),
    )

    out_ckpt = out_dir / "aix_zero_surgical_rlvr.safetensors"
    out_tok = out_dir / "bpe_tokenizer.json"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out_ckpt))
    tok.save(out_tok)

    after = run_reasoning_diagnostics(
        out_ckpt,
        out_tok,
        tier=tier,
        eval_count=int(eval_count),
        use_vocab_copy_head=bool(use_vocab_copy_head),
        inflight_alu=True,
    )
    return {
        "weak_kinds_targeted": weak_kinds,
        "targeted_train_rows": len(targeted_rows),
        "rlvr": rlvr_rep,
        "accuracy_before": before["accuracy"],
        "accuracy_after": after["accuracy"],
        "before_per_kind": before["per_kind"],
        "after_per_kind": after["per_kind"],
        "checkpoint_path": str(out_ckpt),
        "tokenizer_path": str(out_tok),
    }

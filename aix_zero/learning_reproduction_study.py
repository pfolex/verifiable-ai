"""Preregistered multi-seed learning & retention reproduction study (#508).

Reuses `AIXZeroBackendAdapter`, `build_meta_ai_self_improvement_curriculum`,
`score_rational_or_probability`, and `wilson_score_interval` to measure whether
training produces repeatable held-out gains without retention regression.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from typing import Any, Dict, List, Sequence

import torch

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.eval_harness_bridge import score_rational_or_probability
from aix_zero.meta_ai_autopilot import build_meta_ai_self_improvement_curriculum
from aix_zero.routed_specialist_training import wilson_score_interval


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024.0 * 1024.0) if os.uname().sysname == "Darwin" else ru / 1024.0, 2)


def _eval_slice(
    adapter: AIXZeroBackendAdapter,
    rows: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int = 64,
    inflight_alu: bool = False,
) -> Dict[str, Any]:
    correct = 0
    cases: List[Dict[str, Any]] = []
    for row in rows:
        out = adapter.generate(row["prompt"], max_new_tokens=max_new_tokens, inflight_alu=inflight_alu)
        comp = str(out["completion"])
        ok = score_rational_or_probability(comp, str(row["gold"]), is_probability=False)["score"] == 1.0
        if ok:
            correct += 1
        cases.append({
            "prompt": row["prompt"],
            "gold": row["gold"],
            "completion": comp,
            "correct": ok,
        })
    tot = len(rows)
    acc = round(correct / tot, 4) if tot else 0.0
    ci_lo, ci_hi = wilson_score_interval(correct, tot)
    return {
        "correct": correct,
        "total": tot,
        "accuracy": acc,
        "wilson_95_ci": [ci_lo, ci_hi],
        "cases": cases,
    }


def run_preregistered_learning_study(
    *,
    checkpoint_path: Path,
    output_dir: Path,
    seeds: Sequence[int] = (42, 101, 2026),
    steps: int = 12,
    lr: float = 2e-3,
    max_new_tokens: int = 64,
) -> Dict[str, Any]:
    """Run a preregistered 3-seed matched-family, transfer, and retention study (#508)."""
    t0 = time.perf_counter()
    ckpt = Path(checkpoint_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preregistered immutable splits:
    # - train_rows: cycle 1 & 2 (disjoint from dev/transfer)
    # - dev_rows (matched-family unseen): cycle 501 (12 items)
    # - transfer_rows (disjoint-cycle compositions): cycle 901 (8 items)
    # - retention_pool: cycle 3..4 items that the unchanged baseline ALREADY gets right
    c1 = build_meta_ai_self_improvement_curriculum(cycle_index=1)
    c2 = build_meta_ai_self_improvement_curriculum(cycle_index=2)
    train_rows = (c1 + c2)[:24]
    dev_rows = [it for it in build_meta_ai_self_improvement_curriculum(cycle_index=501) if it["prompt"] not in {r["prompt"] for r in train_rows}][:12]
    transfer_rows = [it for it in build_meta_ai_self_improvement_curriculum(cycle_index=901) if it["prompt"] not in {r["prompt"] for r in train_rows}][:8]
    ret_pool = build_meta_ai_self_improvement_curriculum(cycle_index=3)[:16]

    baseline_adapter = AIXZeroBackendAdapter(ckpt)
    base_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    base_dev = _eval_slice(baseline_adapter, dev_rows, max_new_tokens=max_new_tokens)
    base_transfer = _eval_slice(baseline_adapter, transfer_rows, max_new_tokens=max_new_tokens)
    base_ret_probe = _eval_slice(baseline_adapter, ret_pool, max_new_tokens=max_new_tokens)
    retention_rows = [ret_pool[i] for i, c in enumerate(base_ret_probe["cases"]) if c["correct"]]
    if not retention_rows:
        retention_rows = ret_pool[:8]
    base_ret = _eval_slice(baseline_adapter, retention_rows, max_new_tokens=max_new_tokens)

    train_examples = [{"prompt": r["prompt"], "completion": r["completion"]} for r in train_rows]
    base_dev_alu = _eval_slice(baseline_adapter, dev_rows, max_new_tokens=max_new_tokens, inflight_alu=True)
    last_reloaded = None
    seed_runs: List[Dict[str, Any]] = []
    for sd in seeds:
        st_t0 = time.perf_counter()
        torch.manual_seed(int(sd))
        cand = AIXZeroBackendAdapter(ckpt)
        tr = cand.train_step(train_examples, lr=float(lr), steps=int(steps))
        w_path = out_dir / f"candidate_seed_{int(sd)}.pt"
        torch.save(cand.model.state_dict(), w_path)

        # Reload independently to verify persistence
        reloaded = AIXZeroBackendAdapter(ckpt, state_dict_override_path=w_path)
        last_reloaded = reloaded
        c_dev = _eval_slice(reloaded, dev_rows, max_new_tokens=max_new_tokens)
        c_trans = _eval_slice(reloaded, transfer_rows, max_new_tokens=max_new_tokens)
        c_ret = _eval_slice(reloaded, retention_rows, max_new_tokens=max_new_tokens)
        tokens_used = sum(cand.count_example_tokens(ex["prompt"], ex["completion"]) for ex in train_examples) * int(steps)

        seed_runs.append({
            "seed": int(sd),
            "weights_path": str(w_path),
            "pre_loss": tr["pre_loss"],
            "post_loss": tr["post_loss"],
            "tokens_used": tokens_used,
            "elapsed_seconds": round(time.perf_counter() - st_t0, 3),
            "dev_accuracy": c_dev["accuracy"],
            "dev_correct": c_dev["correct"],
            "dev_delta": round(c_dev["accuracy"] - base_dev["accuracy"], 4),
            "transfer_accuracy": c_trans["accuracy"],
            "transfer_correct": c_trans["correct"],
            "retention_accuracy": c_ret["accuracy"],
            "retention_delta": round(c_ret["accuracy"] - base_ret["accuracy"], 4),
            "dev_cases": c_dev["cases"],
        })

    mean_dev_delta = round(sum(r["dev_delta"] for r in seed_runs) / max(1, len(seed_runs)), 4)
    mean_ret_delta = round(sum(r["retention_delta"] for r in seed_runs) / max(1, len(seed_runs)), 4)
    decision = "IMPROVED_REPRODUCIBLE" if (mean_dev_delta > 0 and mean_ret_delta >= 0 and all(r["dev_delta"] >= 0 for r in seed_runs)) else "NO_SIGNIFICANT_GAIN"

    cand_dev_alu = (
        _eval_slice(last_reloaded, dev_rows, max_new_tokens=max_new_tokens, inflight_alu=True)
        if last_reloaded is not None
        else base_dev_alu
    )

    report = {
        "schema_version": "1.1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration": {
            "checkpoint": str(ckpt),
            "checkpoint_sha256": base_sha,
            "scorer": "score_rational_or_probability",
            "assistance_mode": "neural_only",
            "seeds": [int(s) for s in seeds],
            "steps": int(steps),
            "lr": float(lr),
            "max_new_tokens": int(max_new_tokens),
        },
        "baseline": {
            "dev": {k: v for k, v in base_dev.items() if k != "cases"},
            "transfer": {k: v for k, v in base_transfer.items() if k != "cases"},
            "retention": {k: v for k, v in base_ret.items() if k != "cases"},
        },
        "alu_assisted_companion": {
            "baseline_dev": {k: v for k, v in base_dev_alu.items() if k != "cases"},
            "final_seed_dev": {k: v for k, v in cand_dev_alu.items() if k != "cases"},
        },
        "seed_runs": seed_runs,
        "summary": {
            "mean_dev_delta": mean_dev_delta,
            "mean_retention_delta": mean_ret_delta,
            "decision": decision,
            "peak_rss_mb": _peak_rss_mb(),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        },
    }
    (out_dir / "learning_reproduction_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

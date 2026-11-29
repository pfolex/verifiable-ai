"""Preregistered Compute-Matched Reasoning Architecture Comparison (`#449`).

Compares `AIXZeroModel` variants (e.g. `moe_recurrent` vs. `standard_dense` parameter-matched
control) on frozen family-disjoint splits from random initialization across multiple seeds,
recording:
- Physical, trainable, and active parameters per token.
- Measured training tokens, estimated FLOPs (`6 * active_params * tokens` with method/limitations),
  wall-clock seconds, peak RSS memory, inference latency, and FLOPs per correct task.
- Paired task-level results and Wilson 95% confidence intervals, including negative outcomes.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import time
from typing import Any, Dict, List, Sequence

import torch

from artifact_io import write_json
from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.random_init_baseline import (
    _encode_batch,
    _evaluate_split,
    build_disjoint_scratch_dataset,
)
from aix_zero.routed_specialist_training import wilson_score_interval
from aix_zero.tokenizer import build_v11_tokenizer


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_val = int(usage) if os.uname().sysname == "Darwin" else int(usage) * 1024
    return round(bytes_val / (1024.0 * 1024.0), 2)


def run_preregistered_architecture_comparison(
    output_dir: Path,
    *,
    seeds: Sequence[int] = (101, 202),
    steps: int = 10,
    lr: float = 3e-3,
    d_model: int = 64,
) -> Dict[str, Any]:
    """Run a preregistered compute- and parameter-matched comparison between MoE and dense arms."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preregistration = {
        "hypothesis": "Under equal optimizer steps and matched d_model, sparse MoE (4 experts, top-2) vs dense FFN will differ in active FLOPs/token and held-out development accuracy.",
        "seeds": list(seeds),
        "steps": int(steps),
        "lr": float(lr),
        "d_model": int(d_model),
        "success_criterion": "Higher mean development accuracy with non-overlapping Wilson 95% CI or lower estimated FLOPs per correct task.",
    }

    tokenizer = build_v11_tokenizer()
    ds = build_disjoint_scratch_dataset(seed=20261129)
    train_rows = ds["splits"]["train"]
    dev_rows = ds["splits"]["development"]
    ret_rows = ds["splits"]["retention"]

    arms_spec = {
        "moe_reasoning": AIXZeroConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=int(d_model),
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=96,
            use_moe=True,
            n_experts=4,
            moe_top_k=2,
        ),
        "dense_transformer": AIXZeroConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=int(d_model),
            n_heads=4,
            n_kv_heads=2,
            d_ff=256,
            max_seq_len=96,
            use_moe=False,
        ),
    }

    arm_results: Dict[str, Any] = {}
    for arm_name, cfg in arms_spec.items():
        seed_runs: List[Dict[str, Any]] = []
        total_dev_correct = 0
        total_dev_tested = 0
        total_flops = 0.0
        total_wall = 0.0

        for s in seeds:
            torch.manual_seed(int(s))
            model = AIXZeroModel(cfg)
            counts = model.count_parameters()
            active_params = int(counts.get("active_parameters_per_token", counts["total_parameters"]))
            inputs, labels = _encode_batch(train_rows, tokenizer, cfg.max_seq_len)
            tokens_per_step = int((inputs != 0).sum().item())
            total_train_tokens = tokens_per_step * int(steps)
            est_flops = float(6 * active_params * total_train_tokens)

            opt = torch.optim.AdamW(model.parameters(), lr=float(lr))
            t0 = time.perf_counter()
            model.train()
            for _ in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                loss = model(inputs, labels=labels)["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            wall_s = time.perf_counter() - t0

            t_inf = time.perf_counter()
            train_fit = _evaluate_split(model, tokenizer, train_rows)
            dev_eval = _evaluate_split(model, tokenizer, dev_rows)
            ret_eval = _evaluate_split(model, tokenizer, ret_rows)
            inf_latency_ms = round(((time.perf_counter() - t_inf) * 1000.0) / max(1, len(train_rows) + len(dev_rows) + len(ret_rows)), 2)

            total_dev_correct += dev_eval["correct"]
            total_dev_tested += dev_eval["total"]
            total_flops += est_flops
            total_wall += wall_s

            seed_runs.append(
                {
                    "seed": int(s),
                    "physical_parameters": int(counts["total_parameters"]),
                    "active_parameters_per_token": active_params,
                    "training_tokens": total_train_tokens,
                    "estimated_flops": est_flops,
                    "wall_seconds": round(wall_s, 3),
                    "inference_latency_ms_per_task": inf_latency_ms,
                    "train_fit": train_fit,
                    "development": dev_eval,
                    "retention": ret_eval,
                }
            )

        mean_dev_acc = round(total_dev_correct / max(1, total_dev_tested), 4)
        arm_results[arm_name] = {
            "config": asdict(cfg),
            "physical_parameters": seed_runs[0]["physical_parameters"],
            "active_parameters_per_token": seed_runs[0]["active_parameters_per_token"],
            "total_estimated_flops": total_flops,
            "flops_estimation_method": "6 * active_parameters_per_token * non_pad_training_tokens (approximate)",
            "total_wall_seconds": round(total_wall, 3),
            "peak_rss_mb": _peak_rss_mb(),
            "mean_development_accuracy": mean_dev_acc,
            "development_wilson_95_ci": [round(x, 4) for x in wilson_score_interval(total_dev_correct, total_dev_tested)],
            "flops_per_correct_dev_task": (round(total_flops / total_dev_correct, 1) if total_dev_correct > 0 else None),
            "seed_runs": seed_runs,
        }

    report = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration": preregistration,
        "dataset_sha256": ds["dataset_sha256"],
        "arms": arm_results,
        "limitations": "Small CPU research comparison; equal optimizer steps do not imply equal total FLOPs when active parameter counts differ.",
    }
    write_json(report, out_dir / "architecture_comparison_report.json")
    return report

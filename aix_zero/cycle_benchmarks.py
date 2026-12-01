"""Cycle-level benchmark & comparison runner for `aix start` and `aix status` (#491)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.external_benchmark_adapter import (
    evaluate_backend_on_pinned_external_benchmark,
    load_pinned_external_benchmark,
)
from aix_zero.routed_specialist_training import (
    compute_model_state_sha256,
    measure_discovered_template_accuracy,
)


def _ollama_reachable(url: str = "http://localhost:11434/api/tags", timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) == 200
    except Exception:
        return False


def _metric_delta(cur: Optional[float], ref: Optional[float]) -> Optional[float]:
    if cur is None or ref is None:
        return None
    return round(float(cur) - float(ref), 4)


def run_cycle_benchmark_and_comparison(
    *,
    state_dir: Path,
    repo_root: Path,
    cycle_index: int,
    model: Any,
    tokenizer: Any,
    bank: Any,
    v11_ckpt_path: Path,
    live_backbone_path: Optional[Path],
    discovered_items: List[Dict[str, Any]],
    arena_overall_accuracy: float,
    ai_coding_steps: int = 30,
    include_swe: bool = False,
) -> Dict[str, Any]:
    """Run cycle benchmarks and record cycle-over-cycle + vs-baseline comparison deltas."""
    t0 = time.perf_counter()
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    history_path = s_dir / "benchmark_comparison_history.json"

    # 1. Pinned external GSM8K at max_seq_len=512 (#484)
    gsm_path = Path(repo_root) / "aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"
    gsm_acc: Optional[float] = None
    gsm_tested = 0
    if gsm_path.is_file() and v11_ckpt_path.is_file():
        override = live_backbone_path if (live_backbone_path is not None and live_backbone_path.is_file()) else None
        ext_adapter = AIXZeroBackendAdapter(
            v11_ckpt_path,
            state_dict_override_path=override,
            max_seq_len=512,
        )
        bundle = load_pinned_external_benchmark(gsm_path)
        ext_rep = evaluate_backend_on_pinned_external_benchmark(
            ext_adapter,
            bundle,
            max_new_tokens=36,
            output_path=s_dir / "external_benchmark_scorecard.json",
        )
        gsm_acc = float(ext_rep.get("accuracy", 0.0))
        gsm_tested = int(ext_rep.get("tested_samples", 0))

    # 2. Discovered-subject 4-template neural-only accuracy (#477)
    active_sha = compute_model_state_sha256(model)
    tpl_rep = measure_discovered_template_accuracy(
        model,
        tokenizer,
        discovered_items,
        bank=bank,
        active_base_checkpoint_sha256=active_sha,
    )
    tpl_dict = tpl_rep.get("templates", {})
    disc_tot = sum(int(v.get("total", 0)) for v in tpl_dict.values())
    disc_corr = sum(int(v.get("correct", 0)) for v in tpl_dict.values())
    disc_acc = round(disc_corr / disc_tot, 4) if disc_tot else 0.0

    # 3. AI-Coding AST Dev generalization (#478)
    ai_coding_dev_acc: Optional[float] = None
    if int(ai_coding_steps) > 0:
        from aix_zero.standard_benchmarks import evaluate_ai_coding_expression_suite

        ac_rep = evaluate_ai_coding_expression_suite(
            model,
            tokenizer,
            train_steps=int(ai_coding_steps),
        )
        ai_coding_dev_acc = float(ac_rep["dev_after"]["accuracy"])

    # 4. Optional live Ollama 3-arm SWE check (#483)
    swe_summary: Optional[Dict[str, float]] = None
    if include_swe and _ollama_reachable():
        from aix_zero.swe_three_arm_benchmark import run_live_ollama_swe_comparison

        swe_rep = run_live_ollama_swe_comparison(
            peer_model="deepseek-r1:1.5b",
            output_path=s_dir / "swe_three_arm_live_ollama_report.json",
        )
        swe_summary = {
            arm: float(v.get("pass_rate", 0.0))
            for arm, v in swe_rep.get("arms", {}).items()
        }

    entry: Dict[str, Any] = {
        "cycle_index": int(cycle_index),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_state_sha256": active_sha,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "metrics": {
            "arena_overall_accuracy": round(float(arena_overall_accuracy), 4),
            "discovered_4template_accuracy": disc_acc,
            "discovered_4template_tested": disc_tot,
            "gsm8k_512_accuracy": gsm_acc,
            "gsm8k_512_tested": gsm_tested,
            "ai_coding_dev_accuracy": ai_coding_dev_acc,
            "swe_live_pass_rates": swe_summary,
        },
    }

    history: List[Dict[str, Any]] = []
    if history_path.is_file():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []

    prev_metrics = history[-1]["metrics"] if history else None
    base_metrics = history[0]["metrics"] if history else None
    cur_m = entry["metrics"]

    comparisons = {
        "vs_previous_cycle": history[-1]["cycle_index"] if history else None,
        "vs_baseline_cycle": history[0]["cycle_index"] if history else None,
        "delta_vs_previous": {
            "arena_overall_accuracy": _metric_delta(cur_m["arena_overall_accuracy"], prev_metrics["arena_overall_accuracy"] if prev_metrics else None),
            "discovered_4template_accuracy": _metric_delta(cur_m["discovered_4template_accuracy"], prev_metrics["discovered_4template_accuracy"] if prev_metrics else None),
            "gsm8k_512_accuracy": _metric_delta(cur_m["gsm8k_512_accuracy"], prev_metrics.get("gsm8k_512_accuracy") if prev_metrics else None),
            "ai_coding_dev_accuracy": _metric_delta(cur_m["ai_coding_dev_accuracy"], prev_metrics.get("ai_coding_dev_accuracy") if prev_metrics else None),
        },
        "delta_vs_baseline": {
            "arena_overall_accuracy": _metric_delta(cur_m["arena_overall_accuracy"], base_metrics["arena_overall_accuracy"] if base_metrics else None),
            "discovered_4template_accuracy": _metric_delta(cur_m["discovered_4template_accuracy"], base_metrics["discovered_4template_accuracy"] if base_metrics else None),
            "gsm8k_512_accuracy": _metric_delta(cur_m["gsm8k_512_accuracy"], base_metrics.get("gsm8k_512_accuracy") if base_metrics else None),
            "ai_coding_dev_accuracy": _metric_delta(cur_m["ai_coding_dev_accuracy"], base_metrics.get("ai_coding_dev_accuracy") if base_metrics else None),
        },
    }
    entry["comparisons"] = comparisons
    history.append(entry)
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return entry


def run_head_to_head_model_comparison(
    *,
    state_dir: Path,
    repo_root: Path,
    ollama_models: Sequence[str] = ("deepseek-r1:1.5b",),
    include_swe: bool = True,
) -> Dict[str, Any]:
    """Compare AIXZero (817K v11 + 37.5M BPE if present) against live Ollama models on GSM8K-512 & SWE (#492)."""
    t0 = time.perf_counter()
    s_dir = Path(state_dir)
    r_root = Path(repo_root)
    gsm_path = r_root / "aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"
    v11_ckpt = r_root / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"

    models_report: Dict[str, Any] = {}
    if gsm_path.is_file() and v11_ckpt.is_file():
        bundle = load_pinned_external_benchmark(gsm_path)
        adapter_817k = AIXZeroBackendAdapter(v11_ckpt, max_seq_len=512)
        rep_817k = evaluate_backend_on_pinned_external_benchmark(adapter_817k, bundle, max_new_tokens=36)
        models_report["aix_zero_817k_v11"] = {
            "physical_parameters": int(adapter_817k.model.count_parameters()["total_parameters"]),
            "gsm8k_512_accuracy": float(rep_817k["accuracy"]),
            "gsm8k_512_tested": int(rep_817k["tested_samples"]),
        }

    scaled_ckpt = s_dir / "scaled_30m_bpe/aix_zero_30m_pretrained.safetensors"
    scaled_tok = s_dir / "scaled_30m_bpe/bpe_tokenizer.json"
    if scaled_ckpt.is_file() and scaled_tok.is_file() and gsm_path.is_file():
        from safetensors.torch import load_file
        import torch
        from aix_zero.architecture import AIXZeroModel
        from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
        from aix_zero.checkpoint_registry import infer_config_from_state_dict
        from aix_zero.eval_harness_bridge import score_rational_or_probability

        st = load_file(str(scaled_ckpt))
        m_37m = AIXZeroModel(infer_config_from_state_dict(st))
        m_37m.load_state_dict(st, strict=True)
        m_37m.eval()
        tok_bpe = AIXSubwordTokenizer.load(scaled_tok)
        rows = [json.loads(line) for line in gsm_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        hits = 0
        with torch.no_grad():
            for row in rows:
                p_ids = tok_bpe.encode(row["prompt"], add_bos=True, add_eos=False)
                gen_ids, _, _ = m_37m.generate_verified(p_ids, eos_id=tok_bpe.eos_id, max_new_tokens=36, temperature=0.0)
                gen_str = tok_bpe.decode(gen_ids[len(p_ids) :], skip_special=False)
                gold_ans = str(row.get("answer") or row.get("gold") or row.get("target") or "")
                if score_rational_or_probability(gen_str, gold_ans, is_probability=False)["score"] == 1.0:
                    hits += 1
        models_report["aix_zero_37m_bpe"] = {
            "physical_parameters": int(m_37m.count_parameters()["total_parameters"]),
            "gsm8k_512_accuracy": round(hits / max(1, len(rows)), 4),
            "gsm8k_512_tested": len(rows),
        }

    swe_comparisons: Dict[str, Any] = {}
    if include_swe and _ollama_reachable():
        from aix_zero.swe_three_arm_benchmark import run_live_ollama_swe_comparison

        for om in ollama_models:
            swe_rep = run_live_ollama_swe_comparison(peer_model=om, extended_tasks=True)
            swe_comparisons[om] = {
                arm: {
                    "verified": v["verified_patches_numerator"],
                    "offered": v["offered_tasks_denominator"],
                    "pass_rate": v["pass_rate"],
                }
                for arm, v in swe_rep["arms"].items()
            }

    out = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models_gsm8k_512": models_report,
        "swe_6task_ollama_comparisons": swe_comparisons,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    (s_dir / "head_to_head_model_comparison.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out

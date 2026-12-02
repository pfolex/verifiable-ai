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

    # 4. Open-source benchmark suite (lm_eval GSM8K, IFEval, RULER/NIAH, Garak/Safety, + EvalPlus/SWE/LiveCodeBench when include_swe=True)
    from aix_zero.open_benchmark_adapters import run_all_open_source_benchmarks

    open_bench = run_all_open_source_benchmarks(
        state_dir=s_dir,
        repo_root=Path(repo_root),
        model=model,
        tokenizer=tokenizer,
        v11_ckpt_path=v11_ckpt_path,
        live_backbone_path=live_backbone_path,
        run_swe=bool(include_swe),
    )

    # 5. Optional live Ollama 3-arm SWE check (#483)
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
            "open_source_tracks": {
                k: float(v.get("accuracy", 0.0))
                for k, v in open_bench.get("tracks", {}).items()
            },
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
    generate_aix_vs_llms_progression_report(s_dir)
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
        arc_acc_817k: Optional[float] = None
        try:
            import lm_eval
            from aix_zero.lm_eval_integration import AIXLMEvalBackend

            lm_b = AIXLMEvalBackend(v11_ckpt, raise_on_overlength=False, max_seq_len=512)
            ev = lm_eval.simple_evaluate(model=lm_b, tasks=["arc_easy"], limit=5, verbosity="WARNING")
            arc_res = ev.get("results", {}).get("arc_easy", {})
            arc_acc_817k = round(float(arc_res.get("acc,none", arc_res.get("acc", 0.0))), 4)
        except Exception:
            arc_acc_817k = None
        models_report["aix_zero_817k_v11"] = {
            "physical_parameters": int(adapter_817k.model.count_parameters()["total_parameters"]),
            "gsm8k_512_accuracy": float(rep_817k["accuracy"]),
            "gsm8k_512_tested": int(rep_817k["tested_samples"]),
            "lm_eval_arc_easy_limit5": arc_acc_817k,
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
        arc_acc_37m: Optional[float] = None
        try:
            import lm_eval
            from aix_zero.lm_eval_integration import AIXLMEvalBackend

            lm_37m = AIXLMEvalBackend(
                scaled_ckpt,
                raise_on_overlength=False,
                preloaded_model=m_37m,
                preloaded_tokenizer=tok_bpe,
            )
            ev_37m = lm_eval.simple_evaluate(model=lm_37m, tasks=["arc_easy"], limit=5, verbosity="WARNING")
            arc_r37 = ev_37m.get("results", {}).get("arc_easy", {})
            arc_acc_37m = round(float(arc_r37.get("acc,none", arc_r37.get("acc", 0.0))), 4)
        except Exception:
            arc_acc_37m = None
        models_report["aix_zero_37m_bpe"] = {
            "physical_parameters": int(m_37m.count_parameters()["total_parameters"]),
            "gsm8k_512_accuracy": round(hits / max(1, len(rows)), 4),
            "gsm8k_512_tested": len(rows),
            "lm_eval_arc_easy_limit5": arc_acc_37m,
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
    generate_aix_vs_llms_progression_report(s_dir)
    return out


def generate_aix_vs_llms_progression_report(
    state_dir: Path,
    *,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a time-series JSON & Markdown report comparing AIX progression over cycles vs. external LLMs."""
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)

    history_path = s_dir / "benchmark_comparison_history.json"
    history: List[Dict[str, Any]] = []
    if history_path.is_file():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []

    h2h_path = s_dir / "head_to_head_model_comparison.json"
    h2h = json.loads(h2h_path.read_text(encoding="utf-8")) if h2h_path.is_file() else {}

    swe_path = s_dir / "swe_three_arm_live_ollama_report.json"
    swe_live = json.loads(swe_path.read_text(encoding="utf-8")) if swe_path.is_file() else {}

    qwen_path = s_dir / "byom_qwen25_15b_lm_eval_32k_report.json"
    qwen_rep = json.loads(qwen_path.read_text(encoding="utf-8")) if qwen_path.is_file() else {}

    open_path = s_dir / "open_source_benchmarks_scorecard.json"
    open_rep = json.loads(open_path.read_text(encoding="utf-8")) if open_path.is_file() else {}

    lb_path = s_dir / "public_leaderboard_comparison.json"
    lb_rep = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.is_file() else {}

    first = history[0] if history else None
    latest = history[-1] if history else None
    progression_deltas: Dict[str, Optional[float]] = {}
    if first and latest:
        fm = first.get("metrics", {})
        lm = latest.get("metrics", {})
        for key in (
            "arena_overall_accuracy",
            "discovered_4template_accuracy",
            "ai_coding_dev_accuracy",
            "gsm8k_512_accuracy",
        ):
            progression_deltas[key] = _metric_delta(lm.get(key), fm.get(key))

    external_llms: Dict[str, Any] = {}
    for model_name, arms in (h2h.get("swe_6task_ollama_comparisons") or {}).items():
        external_llms[f"ollama:{model_name}"] = {
            "swe_6task_peer_solo_pass_rate": arms.get("peer_solo", {}).get("pass_rate"),
            "swe_6task_aix_solo_pass_rate": arms.get("aix_solo", {}).get("pass_rate"),
            "swe_6task_collaborative_pass_rate": arms.get("collaborative_aix_plus_peer", {}).get("pass_rate"),
        }
    if not external_llms and isinstance(swe_live.get("arms"), dict):
        arms = swe_live["arms"]
        external_llms["ollama:live_peer"] = {
            "swe_peer_solo_pass_rate": arms.get("peer_solo", {}).get("pass_rate"),
            "swe_aix_solo_pass_rate": arms.get("aix_solo", {}).get("pass_rate"),
            "swe_collaborative_pass_rate": arms.get("collaborative_aix_plus_peer", {}).get("pass_rate"),
        }
    if qwen_rep:
        external_llms["hf:Qwen/Qwen2.5-1.5B-Instruct"] = {
            "gsm8k_sample_accuracy": qwen_rep.get("accuracy") or qwen_rep.get("results", {}).get("gsm8k_pinned_sample", {}).get("exact_match,flexible-extract"),
            "max_gen_toks": qwen_rep.get("max_gen_toks"),
            "elapsed_seconds": qwen_rep.get("elapsed_seconds"),
        }

    report = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "recorded_benchmark_cycles": len(history),
        "first_cycle": first.get("cycle_index") if first else None,
        "latest_cycle": latest.get("cycle_index") if latest else None,
        "aix_progression_deltas": progression_deltas,
        "aix_timeline": [
            {
                "cycle_index": e.get("cycle_index"),
                "timestamp_utc": e.get("timestamp_utc"),
                "metrics": e.get("metrics", {}),
            }
            for e in history
        ],
        "aix_models_gsm8k_512": h2h.get("models_gsm8k_512", {}),
        "external_llm_comparisons": external_llms,
        "open_source_benchmark_tracks": open_rep.get("tracks", {}),
    }

    md_lines = [
        "# AIX Capability Progression vs. External LLMs",
        "",
        f"- **Generated:** `{report['generated_at_utc']}`",
        f"- **Recorded Benchmark Cycles:** `{len(history)}` (first: `{report['first_cycle']}`, latest: `{report['latest_cycle']}`)",
        "",
        "## 1. AIX Progression Over Time",
        "",
        "| Cycle | Arena (Neural) | Discovered-4T | AI-Coding Dev | GSM8K-512 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in history:
        m = e.get("metrics", {})
        def _fmt(v: Any) -> str:
            return f"{float(v)*100:.1f}%" if isinstance(v, (int, float)) else "n/a"
        md_lines.append(
            f"| #{e.get('cycle_index')} | {_fmt(m.get('arena_overall_accuracy'))} | "
            f"{_fmt(m.get('discovered_4template_accuracy'))} | {_fmt(m.get('ai_coding_dev_accuracy'))} | "
            f"{_fmt(m.get('gsm8k_512_accuracy'))} |"
        )
    if not history:
        md_lines.append("| (none) | n/a | n/a | n/a | n/a |")

    md_lines.extend(["", "## 2. Head-to-Head vs. External LLMs", ""])
    if report["aix_models_gsm8k_512"]:
        md_lines.append("### GSM8K-512 & ARC-Easy (AIX Models)")
        for name, info in report["aix_models_gsm8k_512"].items():
            acc = info.get("gsm8k_512_accuracy")
            acc_s = f"{float(acc)*100:.1f}%" if isinstance(acc, (int, float)) else "n/a"
            arc = info.get("lm_eval_arc_easy_limit5")
            arc_s = f" | ARC-Easy(5): **{float(arc)*100:.1f}%**" if isinstance(arc, (int, float)) else ""
            md_lines.append(f"- `{name}` ({info.get('physical_parameters')} params): GSM8K-512 **{acc_s}** (`{info.get('gsm8k_512_tested')}` tested){arc_s}")
        md_lines.append("")
    if external_llms:
        md_lines.append("### External LLMs (SWE & GSM8K)")
        for llm_id, info in external_llms.items():
            md_lines.append(f"- `{llm_id}`: `{json.dumps(info)}`")
    if open_rep.get("tracks"):
        md_lines.extend([
            "",
            "## 3. Public Open-Source Benchmark Tracks",
            "",
            "| Track | Harness Mode | Score | Accuracy |",
            "| --- | --- | --- | --- |",
        ])
        for tname, tinfo in open_rep["tracks"].items():
            tacc = f"{float(tinfo.get('accuracy', 0.0))*100:.1f}%"
            md_lines.append(
                f"| `{tname}` | `{tinfo.get('harness_mode')}` | {tinfo.get('correct')}/{tinfo.get('total')} | {tacc} |"
            )
    if lb_rep.get("leaderboard"):
        md_lines.extend([
            "",
            f"## 4. Public `lm-eval` Leaderboard (`{lb_rep.get('task')}`, limit={lb_rep.get('limit')})",
            "",
            "| Rank | Model | Params | Accuracy |",
            "| --- | --- | --- | --- |",
        ])
        for idx, r in enumerate(lb_rep["leaderboard"], 1):
            acc_v = f"{float(r['acc'])*100:.1f}%" if isinstance(r.get("acc"), (int, float)) else f"err: {r.get('error', 'n/a')}"
            md_lines.append(f"| {idx} | `{r['model']}` | {r.get('physical_parameters', 'n/a')} | **{acc_v}** |")

    json_out = Path(output_json) if output_json is not None else (s_dir / "aix_vs_llms_comparison_report.json")
    md_out = Path(output_md) if output_md is not None else (s_dir / "aix_vs_llms_comparison_report.md")
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["json_report_path"] = str(json_out)
    report["markdown_report_path"] = str(md_out)
    return report


def build_self_diagnostic_training_plan(state_dir: Path) -> Dict[str, Any]:
    """Diagnose weakest benchmarks & neural mastery gaps and emit actionable next training steps (#502)."""
    s_dir = Path(state_dir)
    open_sc_path = s_dir / "open_source_benchmarks_scorecard.json"
    sme_path = s_dir / "subject_expertise_index.json"
    cap_path = s_dir / "latest_release_capsule.json"

    weak_tracks: List[str] = []
    if open_sc_path.is_file():
        try:
            weak_tracks = list(json.loads(open_sc_path.read_text(encoding="utf-8")).get("weak_tracks", []))
        except Exception:
            weak_tracks = []

    neural_mastered = 0
    total_subjects = 0
    needs_replay: List[str] = []
    if sme_path.is_file():
        try:
            sme = json.loads(sme_path.read_text(encoding="utf-8"))
            neural_mastered = int(sme.get("neural_mastered_subject_count", 0))
            total_subjects = int(sme.get("total_subject_count", 0))
            needs_replay = [
                k for k, v in (sme.get("subjects") or {}).items()
                if v.get("neural_mastery_status") == "NEEDS_NEURAL_REPLAY"
            ][:8]
        except Exception:
            pass

    capsule_decision = "unknown"
    if cap_path.is_file():
        try:
            capsule_decision = str(json.loads(cap_path.read_text(encoding="utf-8")).get("decision", "unknown"))
        except Exception:
            pass

    actions: List[str] = []
    if "lm_eval_gsm8k" in weak_tracks or "lm_eval_arc_easy" in weak_tracks:
        actions.append("Mix real ARC-Easy/GSM8K train splits into specialist_train_pool & 37.5M BPE pretraining")
    if total_subjects > 0 and neural_mastered < total_subjects:
        actions.append(f"Consolidate {total_subjects - neural_mastered} NEEDS_NEURAL_REPLAY subjects via specialist replay")
    if capsule_decision == "rejected":
        actions.append("Target weak_dev_domains on heldout_eval_subset to achieve candidate_dev > baseline_dev")

    return {
        "schema_version": "1.0.0",
        "weak_tracks": weak_tracks,
        "neural_mastered": neural_mastered,
        "total_subjects": total_subjects,
        "capsule_decision": capsule_decision,
        "priority_replay_domains": needs_replay,
        "recommended_actions": actions,
    }


def run_public_leaderboard_comparison(
    *,
    state_dir: Path,
    repo_root: Path,
    task: str = "arc_easy",
    limit: int = 20,
    hf_peers: Sequence[str] = ("Qwen/Qwen2.5-1.5B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
) -> Dict[str, Any]:
    """Run an apples-to-apples public `lm_eval` leaderboard comparison across AIXZero and cached HF LLMs."""
    import lm_eval
    from safetensors.torch import load_file
    from aix_zero.architecture import AIXZeroModel
    from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
    from aix_zero.checkpoint_registry import infer_config_from_state_dict
    from aix_zero.lm_eval_integration import AIXLMEvalBackend

    t0 = time.perf_counter()
    s_dir = Path(state_dir)
    r_root = Path(repo_root)
    v11_ckpt = r_root / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"

    rows: List[Dict[str, Any]] = []

    def _extract_acc(res: Dict[str, Any]) -> float:
        t_res = res.get("results", {}).get(task, {})
        return round(float(t_res.get("acc,none", t_res.get("acc", 0.0))), 4)

    # 1. AIXZero 817K v11
    if v11_ckpt.is_file():
        b_817 = AIXLMEvalBackend(v11_ckpt, raise_on_overlength=False, max_seq_len=512)
        ev_817 = lm_eval.simple_evaluate(model=b_817, tasks=[task], limit=int(limit), verbosity="WARNING")
        rows.append({
            "model": "AIXZero-817K-v11",
            "source": "aix_zero_native",
            "physical_parameters": int(b_817.adapter.model.count_parameters()["total_parameters"]),
            "task": task,
            "limit": int(limit),
            "acc": _extract_acc(ev_817),
        })

    # 2. AIXZero 7.8M & 37.5M BPE tiers
    for label, subdir in (("AIXZero-7.8M-BPE", "scaled_8m_bpe"), ("AIXZero-37.5M-BPE", "scaled_30m_bpe")):
        scaled_ckpt = s_dir / f"{subdir}/aix_zero_30m_pretrained.safetensors"
        scaled_tok = s_dir / f"{subdir}/bpe_tokenizer.json"
        if scaled_ckpt.is_file() and scaled_tok.is_file():
            st = load_file(str(scaled_ckpt))
            m_sc = AIXZeroModel(infer_config_from_state_dict(st))
            m_sc.load_state_dict(st, strict=True)
            m_sc.eval()
            tok_bpe = AIXSubwordTokenizer.load(scaled_tok)
            b_sc = AIXLMEvalBackend(scaled_ckpt, raise_on_overlength=False, preloaded_model=m_sc, preloaded_tokenizer=tok_bpe)
            ev_sc = lm_eval.simple_evaluate(model=b_sc, tasks=[task], limit=int(limit), verbosity="WARNING")
            rows.append({
                "model": label,
                "source": "aix_zero_native",
                "physical_parameters": int(m_sc.count_parameters()["total_parameters"]),
                "task": task,
                "limit": int(limit),
                "acc": _extract_acc(ev_sc),
            })

    # 3. Cached external HF peer models
    for peer_id in hf_peers:
        try:
            ev_p = lm_eval.simple_evaluate(
                model="hf",
                model_args=f"pretrained={peer_id},dtype=float32",
                tasks=[task],
                limit=int(limit),
                device="cpu",
                batch_size=1,
                verbosity="WARNING",
            )
            rows.append({
                "model": peer_id,
                "source": "huggingface_lm_eval",
                "physical_parameters": 1_500_000_000,
                "task": task,
                "limit": int(limit),
                "acc": _extract_acc(ev_p),
            })
        except Exception as exc:
            rows.append({
                "model": peer_id,
                "source": "huggingface_lm_eval",
                "task": task,
                "limit": int(limit),
                "acc": None,
                "error": str(exc)[:200],
            })

    rows.sort(key=lambda r: float(r["acc"]) if isinstance(r.get("acc"), (int, float)) else -1.0, reverse=True)
    out = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "harness": f"lm_eval=={getattr(lm_eval, '__version__', 'unknown')}",
        "task": task,
        "limit": int(limit),
        "leaderboard": rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    (s_dir / "public_leaderboard_comparison.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    generate_aix_vs_llms_progression_report(s_dir)
    return out

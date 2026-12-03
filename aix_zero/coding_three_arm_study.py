"""Three-arm coding study: Base Model vs. Untrained AIX Agent vs. Trained AIX Agent (#509).

Separates orchestration benefits (AST/worktree verification) from weight learning on
the frozen 6-task `heldout_eval` SWE suite with strict split isolation.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List

import torch

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.python_corpus_intake import load_permissive_python_train_rows
from aix_zero.swe_three_arm_benchmark import (
    build_extended_swe_benchmark_tasks,
    evaluate_patch_in_disposable_git_worktree,
    repair_or_extract_unified_diff,
    synthesize_ast_bound_patch,
)


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024.0 * 1024.0) if os.uname().sysname == "Darwin" else ru / 1024.0, 2)


def _extract_python_code(raw: str) -> str:
    txt = raw.strip()
    if "```python" in txt:
        txt = txt.split("```python", 1)[1]
    elif "```" in txt:
        txt = txt.split("```", 1)[1]
    if "```" in txt:
        txt = txt.split("```", 1)[0]
    return txt.strip()


def _evaluate_mbpp_neural(
    adapter: AIXZeroBackendAdapter,
    *,
    limit: int = 4,
    max_new_tokens: int = 128,
    retriever=None,
) -> Dict[str, Any]:
    """Evaluate raw neural Python synthesis on disjoint MBPP `test` split (no orchestration)."""
    if int(limit) <= 0:
        return {"available": False, "passed": 0, "ast_valid": 0, "total": 0, "records": []}
    try:
        from datasets import load_dataset
        ds = load_dataset("google-research-datasets/mbpp", "full", split=f"test[:{int(limit)}]")
    except Exception as exc:
        return {"available": False, "error": str(exc), "passed": 0, "ast_valid": 0, "total": 0, "records": []}

    records: List[Dict[str, Any]] = []
    ast_valid = 0
    passed = 0
    for ex in ds:
        prompt = f"Q:PyTrain:{str(ex.get('text', '')).strip()}\n```python\n"
        if retriever is not None:
            try:
                gen = adapter.generate_with_sme_shards(prompt, retriever, top_k=2, max_chars=240, max_new_tokens=int(max_new_tokens))
            except ValueError:
                gen = adapter.generate(prompt, max_new_tokens=int(max_new_tokens))
        else:
            gen = adapter.generate(prompt, max_new_tokens=int(max_new_tokens))
        code = _extract_python_code(str(gen["completion"]))
        syntax_ok = False
        tests_ok = False
        if code:
            try:
                ast.parse(code)
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False
        if syntax_ok:
            ast_valid += 1
            script = code + "\n" + "\n".join(str(t) for t in ex.get("test_list", []))
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
                tests_ok = proc.returncode == 0
            except Exception:
                tests_ok = False
        if tests_ok:
            passed += 1
        records.append({
            "task_id": int(ex.get("task_id", -1)),
            "ast_valid": syntax_ok,
            "tests_passed": tests_ok,
            "preview": code[:120],
        })
    total = len(records)
    return {
        "available": True,
        "passed": passed,
        "ast_valid": ast_valid,
        "total": total,
        "pass_rate": round(passed / max(1, total), 4),
        "records": records,
    }


def run_coding_three_arm_study(
    *,
    checkpoint_path: Path,
    repo_root: Path,
    output_dir: Path,
    train_steps: int = 8,
    lr: float = 1e-3,
    max_new_tokens: int = 128,
    mbpp_test_limit: int = 4,
    use_sme_rag: bool = False,
) -> Dict[str, Any]:
    """Compare Base Model vs. Untrained AIX Agent vs. Trained AIX Agent on frozen 6-task SWE suite (#509)."""
    t0 = time.perf_counter()
    ckpt = Path(checkpoint_path)
    r_root = Path(repo_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_extended_swe_benchmark_tasks()

    # Train Arm 3 adapter strictly on disjoint `train` Python corpus (never `heldout_eval` tasks)
    base_adapter = AIXZeroBackendAdapter(ckpt, max_seq_len=512)
    py_rows = load_permissive_python_train_rows(r_root, mbpp_limit=16, workspace_limit=16)
    train_examples = [
        {"prompt": r["prompt"], "completion": r["completion"]}
        for r in py_rows
        if base_adapter.count_example_tokens(r["prompt"], r["completion"]) <= 512
    ][:12]
    if not train_examples:
        from aix_zero.train_ai_coding import curriculum as build_ai_coding_curriculum
        train_examples = [
            {"prompt": r["prompt"], "completion": r["answer"] + "</ans>"}
            for r in build_ai_coding_curriculum("train")[:12]
        ]
    trained_adapter = AIXZeroBackendAdapter(ckpt, max_seq_len=512)
    tr_res = trained_adapter.train_step(train_examples, lr=float(lr), steps=int(train_steps))
    adapter_pt = out_dir / "trained_coding_adapter.pt"
    torch.save(trained_adapter.model.state_dict(), adapter_pt)
    reloaded_adapter = AIXZeroBackendAdapter(ckpt, state_dict_override_path=adapter_pt, max_seq_len=512)

    def _run_arm(arm_name: str, adapter: AIXZeroBackendAdapter, use_aix_orchestration: bool) -> Dict[str, Any]:
        arm_t0 = time.perf_counter()
        records: List[Dict[str, Any]] = []
        verified_count = 0
        malformed_count = 0
        total_tokens = 0
        for task in tasks:
            rel_file = task["allowed_target_files"][0]
            src = task["initial_files"][rel_file]
            prompt = (
                f"[Task {task['task_id']}] {task['issue_description']}\n"
                f"Target file: {rel_file}\n```python\n{src}```\nEmit unified diff:"
            )
            p_ids = adapter.tokenizer.encode(prompt, add_bos=True, add_eos=False)
            if len(p_ids) < adapter.model.config.max_seq_len:
                gen = adapter.generate(prompt, max_new_tokens=int(max_new_tokens))
                raw_out = str(gen["completion"])
                total_tokens += len(p_ids) + len(adapter.tokenizer.encode(raw_out, add_bos=False, add_eos=False))
            else:
                raw_out = ""
                total_tokens += len(p_ids)

            diff = repair_or_extract_unified_diff(raw_out, rel_file, src)
            origin = "neural_raw"
            if use_aix_orchestration and not diff:
                diff = synthesize_ast_bound_patch(src, task["issue_description"], rel_file)
                origin = "aix_ast_orchestration"

            if not diff.strip():
                malformed_count += 1
                passed = False
                grade_reason = "empty_or_malformed_diff"
            else:
                grade = evaluate_patch_in_disposable_git_worktree(task, diff, timeout_sec=10.0)
                passed = bool(grade.get("verified_pass"))
                grade_reason = str(grade.get("reason") or ("ok" if passed else "failed_tests"))
            if passed:
                verified_count += 1
            records.append({
                "task_id": task["task_id"],
                "origin": origin,
                "verified_pass": passed,
                "reason": grade_reason,
                "raw_completion_preview": raw_out[:120],
            })
        return {
            "arm": arm_name,
            "verified": verified_count,
            "total": len(tasks),
            "pass_rate": round(verified_count / max(1, len(tasks)), 4),
            "malformed_or_empty": malformed_count,
            "tokens_used": total_tokens,
            "elapsed_seconds": round(time.perf_counter() - arm_t0, 3),
            "records": records,
        }

    retriever = None
    if use_sme_rag:
        from aix_zero.sme_shard_retriever import SMEShardRetriever
        retriever = SMEShardRetriever(out_dir / "sme_shards.sqlite3")
        retriever.index_workspace(r_root)

    arm1 = _run_arm("arm_1_base_model", base_adapter, use_aix_orchestration=False)
    arm2 = _run_arm("arm_2_untrained_aix_agent", base_adapter, use_aix_orchestration=True)
    arm3 = _run_arm("arm_3_trained_aix_agent", reloaded_adapter, use_aix_orchestration=True)

    mbpp_base = _evaluate_mbpp_neural(base_adapter, limit=int(mbpp_test_limit), max_new_tokens=int(max_new_tokens), retriever=retriever)
    mbpp_trained = _evaluate_mbpp_neural(reloaded_adapter, limit=int(mbpp_test_limit), max_new_tokens=int(max_new_tokens), retriever=retriever)

    report = {
        "schema_version": "1.2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt),
        "use_sme_rag": bool(use_sme_rag),
        "disjoint_train_examples": len(train_examples),
        "adapter_training": tr_res,
        "arms": {
            "base_model": arm1,
            "untrained_aix_agent": arm2,
            "trained_aix_agent": arm3,
        },
        "neural_only_mbpp_eval": {
            "base_model": mbpp_base,
            "trained_aix_agent": mbpp_trained,
        },
        "peak_rss_mb": _peak_rss_mb(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "coding_three_arm_study_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

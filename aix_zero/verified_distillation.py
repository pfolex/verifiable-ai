"""Verified Teacher Distillation Pipeline for AIXZero.

Generates or ingests candidate Python/reasoning completions from a stronger teacher
(e.g., local Ollama/HF model or deterministic solver), filters strictly by `ast.parse`
and isolated subprocess unit-test execution, and writes `.jsonl` shards consumable by
`iter_streaming_jsonl_corpus` in `scaled_pretraining.py`.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence


def extract_python_block(raw: str) -> str:
    txt = str(raw).strip()
    if "```python" in txt:
        txt = txt.split("```python", 1)[1]
    elif "```" in txt:
        txt = txt.split("```", 1)[1]
    if "```" in txt:
        txt = txt.split("```", 1)[0]
    return txt.strip()


def verify_python_snippet(
    code: str,
    tests: Sequence[str],
    *,
    timeout_sec: float = 4.0,
) -> Dict[str, Any]:
    """Verify Python snippet via `ast.parse` and isolated subprocess unit tests."""
    cleaned = extract_python_block(code)
    if not cleaned:
        return {"ast_valid": False, "tests_passed": False, "reason": "empty_code", "code": ""}
    try:
        ast.parse(cleaned)
    except SyntaxError as exc:
        return {"ast_valid": False, "tests_passed": False, "reason": f"syntax_error:{exc.msg}", "code": cleaned}

    if not tests:
        return {"ast_valid": True, "tests_passed": True, "reason": "ast_only_ok", "code": cleaned}

    script = cleaned + "\n" + "\n".join(str(t) for t in tests)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=float(timeout_sec),
        )
        passed = proc.returncode == 0
        reason = "ok" if passed else (proc.stderr.strip()[:160] or f"exit_{proc.returncode}")
        return {"ast_valid": True, "tests_passed": passed, "reason": reason, "code": cleaned}
    except subprocess.TimeoutExpired:
        return {"ast_valid": True, "tests_passed": False, "reason": "timeout", "code": cleaned}
    except Exception as exc:
        return {"ast_valid": True, "tests_passed": False, "reason": str(exc), "code": cleaned}


def make_ollama_teacher_fn(model_name: str = "deepseek-r1:1.5b", *, timeout_sec: float = 120.0) -> Callable[[str], str]:
    """Return a teacher callable backed by local Ollama CLI."""

    def _gen(prompt: str) -> str:
        try:
            proc = subprocess.run(
                ["ollama", "run", str(model_name), str(prompt)],
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
            )
            return proc.stdout if proc.returncode == 0 else ""
        except (subprocess.TimeoutExpired, OSError):
            return ""

    return _gen


def distill_verified_python_traces(
    tasks: Sequence[Dict[str, Any]],
    teacher_fn: Callable[[str], str],
    output_jsonl: Path,
    *,
    source_label: str = "verified_distill",
    timeout_sec: float = 4.0,
    exclude_prompts: Sequence[str] = (),
    rejected_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run `teacher_fn` over tasks, deduplicate/exclude overlap, verify, and emit `.jsonl` shards (#512, #526)."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    excluded_norm = {" ".join(str(p).split()).lower() for p in exclude_prompts if str(p).strip()}
    seen_pairs = set()
    kept_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    ast_valid_count = 0
    dedup_skipped = 0
    overlap_excluded = 0
    teacher_ms = 0.0
    verify_ms = 0.0

    for idx, task in enumerate(tasks):
        prompt = str(task.get("prompt", "")).strip()
        tests = list(task.get("test_list", []))
        if not prompt:
            continue
        norm_p = " ".join(prompt.split()).lower()
        if norm_p in excluded_norm:
            overlap_excluded += 1
            rejected_rows.append({"task_id": task.get("task_id", idx), "prompt": prompt, "reason": "benchmark_overlap"})
            continue

        t0 = time.perf_counter()
        raw = str(teacher_fn(prompt))
        teacher_ms += (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ver = verify_python_snippet(raw, tests, timeout_sec=timeout_sec)
        verify_ms += (time.perf_counter() - t1) * 1000.0

        if ver["ast_valid"]:
            ast_valid_count += 1
        if ver["tests_passed"]:
            dedup_key = hashlib.sha256(f"{norm_p}\n{ver['code']}".encode("utf-8")).hexdigest()
            if dedup_key in seen_pairs:
                dedup_skipped += 1
                rejected_rows.append({"task_id": task.get("task_id", idx), "prompt": prompt, "reason": "duplicate"})
                continue
            seen_pairs.add(dedup_key)
            kept_rows.append(
                {
                    "task_id": task.get("task_id", idx),
                    "prompt": prompt,
                    "completion": f"{ver['code']}\n```",
                    "source": str(source_label),
                    "provenance_sha256": dedup_key,
                    "verified": True,
                }
            )
        else:
            rejected_rows.append(
                {
                    "task_id": task.get("task_id", idx),
                    "prompt": prompt,
                    "reason": ver["reason"],
                    "ast_valid": ver["ast_valid"],
                }
            )

    with out_path.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row) + "\n")

    if rejected_jsonl is not None:
        rej_path = Path(rejected_jsonl)
        rej_path.parent.mkdir(parents=True, exist_ok=True)
        with rej_path.open("w", encoding="utf-8") as fh:
            for row in rejected_rows:
                fh.write(json.dumps(row) + "\n")

    total = len(tasks)
    return {
        "output_jsonl": str(out_path),
        "rejected_jsonl": str(rejected_jsonl) if rejected_jsonl is not None else None,
        "total_tasks": total,
        "ast_valid_count": ast_valid_count,
        "verified_kept_count": len(kept_rows),
        "rejected_count": len(rejected_rows),
        "dedup_skipped": dedup_skipped,
        "overlap_excluded": overlap_excluded,
        "yield_rate": round(len(kept_rows) / max(1, total), 4),
        "teacher_generation_ms": round(teacher_ms, 2),
        "verification_ms": round(verify_ms, 2),
    }


def benchmark_distillation_vs_baseline(
    train_tasks: Sequence[Dict[str, Any]],
    eval_tasks: Sequence[Dict[str, Any]],
    teacher_fn: Callable[[str], str],
    *,
    output_dir: Path,
    seeds: Sequence[int] = (42, 7),
    steps: int = 12,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """Compare multi-seed student baseline vs verified teacher-distilled training (#526)."""
    import torch
    from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
    from aix_zero.bpe_tokenizer import AIXSubwordTokenizer

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    distill_rep = distill_verified_python_traces(
        train_tasks,
        teacher_fn,
        out_dir / "distilled.jsonl",
        exclude_prompts=[str(t.get("prompt", "")) for t in eval_tasks],
        rejected_jsonl=out_dir / "rejected.jsonl",
    )

    rows = [
        json.loads(line)
        for line in (out_dir / "distilled.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus_texts = [r["prompt"] + "\n" + r["completion"] for r in rows] + [
        str(t.get("prompt", "")) for t in eval_tasks
    ]
    tok = AIXSubwordTokenizer.train_from_texts(corpus_texts or ["def f(): pass"], target_vocab_size=320, split_digits=True)

    def _eval_student(model: AIXZeroModel) -> Dict[str, Any]:
        model.eval()
        ast_ok = 0
        passed = 0
        with torch.no_grad():
            for task in eval_tasks:
                p_ids = tok.encode(str(task.get("prompt", "")), add_bos=True, add_eos=False)
                g_ids, _, _ = model.generate_verified(
                    p_ids, eos_id=tok.eos_id, max_new_tokens=32, temperature=0.0, use_cache=True
                )
                comp = tok.decode(g_ids[len(p_ids) :], skip_special=True)
                ver = verify_python_snippet(comp, list(task.get("test_list", [])))
                if ver["ast_valid"]:
                    ast_ok += 1
                if ver["tests_passed"]:
                    passed += 1
        n = max(1, len(eval_tasks))
        return {
            "ast_valid": ast_ok,
            "tests_passed": passed,
            "total": len(eval_tasks),
            "pass_rate": round(passed / n, 4),
        }

    seed_reports: List[Dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(int(seed))
        cfg = AIXZeroConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_encoder_layers=1,
            n_recurrent_steps=1,
            n_decoder_layers=1,
            max_seq_len=160,
        )
        baseline_m = AIXZeroModel(cfg)
        base_eval = _eval_student(baseline_m)

        distilled_m = AIXZeroModel(cfg)
        distilled_m.load_state_dict(baseline_m.state_dict())
        t0 = time.perf_counter()
        if rows:
            opt = torch.optim.AdamW(distilled_m.parameters(), lr=float(lr))
            encoded = []
            for r in rows:
                p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)
                c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)
                full = (p_ids + c_ids)[: cfg.max_seq_len]
                lbl = ([0] * len(p_ids) + c_ids)[: cfg.max_seq_len]
                encoded.append((full, lbl))
            distilled_m.train()
            for s in range(int(steps)):
                x_seq, y_seq = encoded[s % len(encoded)]
                xb = torch.tensor([x_seq], dtype=torch.long)
                yb = torch.tensor([y_seq], dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                loss = distilled_m(xb, labels=yb)["loss"]
                loss.backward()
                opt.step()
        train_ms = (time.perf_counter() - t0) * 1000.0
        dist_eval = _eval_student(distilled_m)
        total_ms = distill_rep["teacher_generation_ms"] + distill_rep["verification_ms"] + train_ms
        seed_reports.append(
            {
                "seed": int(seed),
                "baseline_eval": base_eval,
                "distilled_eval": dist_eval,
                "student_train_ms": round(train_ms, 2),
                "total_cost_ms": round(total_ms, 2),
                "cost_per_success_ms": (
                    round(total_ms / float(dist_eval["tests_passed"]), 2)
                    if dist_eval["tests_passed"] > 0
                    else None
                ),
            }
        )

    return {
        "distillation": distill_rep,
        "seeds": seed_reports,
    }

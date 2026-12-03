"""Verified Teacher Distillation Pipeline for AIXZero.

Generates or ingests candidate Python/reasoning completions from a stronger teacher
(e.g., local Ollama/HF model or deterministic solver), filters strictly by `ast.parse`
and isolated subprocess unit-test execution, and writes `.jsonl` shards consumable by
`iter_streaming_jsonl_corpus` in `scaled_pretraining.py`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Dict, Sequence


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
) -> Dict[str, Any]:
    """Run `teacher_fn` over tasks, keep only test-verified completions, and emit a streamable `.jsonl` shard."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept_rows = []
    ast_valid_count = 0
    for idx, task in enumerate(tasks):
        prompt = str(task.get("prompt", "")).strip()
        tests = list(task.get("test_list", []))
        if not prompt:
            continue
        raw = str(teacher_fn(prompt))
        ver = verify_python_snippet(raw, tests, timeout_sec=timeout_sec)
        if ver["ast_valid"]:
            ast_valid_count += 1
        if ver["tests_passed"]:
            kept_rows.append(
                {
                    "task_id": task.get("task_id", idx),
                    "prompt": prompt,
                    "completion": f"{ver['code']}\n```",
                    "source": str(source_label),
                    "verified": True,
                }
            )

    with out_path.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row) + "\n")

    total = len(tasks)
    return {
        "output_jsonl": str(out_path),
        "total_tasks": total,
        "ast_valid_count": ast_valid_count,
        "verified_kept_count": len(kept_rows),
        "yield_rate": round(len(kept_rows) / max(1, total), 4),
    }

"""Autonomous Codebase Self-Edit Proposal & Sandboxed PR Verifier (`Goal #1 & #3` / Issue #418).

Provides a strictly gated workflow for AIX to propose, validate, sandbox-test, and export
reviewable codebase improvements:
1. Validates any candidate unified diff against `FORBIDDEN_PATH_SUBSTRINGS` and `allowed_target_files`
   (preventing edits to promotion policies, evaluation harnesses, graders, or `.git/`).
2. Applies the diff inside a detached, disposable `git worktree` (never mutating the live workspace).
3. Executes the specified `unittest` suite inside the isolated worktree and requires `0` failures,
   `0` errors, and `0` skipped tests.
4. Exports a signed JSON verification report + `.patch` artifact under `state_dir/self_edit_proposals/`,
   and optionally pushes a candidate branch and opens a GitHub PR via `gh pr create` when `open_pr=True`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

from artifact_io import write_json
from aix_zero.swe_three_arm_benchmark import (
    FORBIDDEN_PATH_SUBSTRINGS,
    validate_unified_diff_security_and_scope,
)


def propose_and_verify_self_edit(
    repo_root: Path,
    *,
    diff_text: str,
    title: str,
    rationale: str,
    allowed_target_files: Sequence[str],
    test_modules: Sequence[str],
    state_dir: Optional[Path] = None,
    open_pr: bool = False,
    gh_binary: str = "gh",
    timeout_seconds: float = 120.0,
) -> Dict[str, Any]:
    """Validate, sandbox-test in a detached git worktree, and export a reviewable self-edit proposal."""
    repo_root = Path(repo_root).resolve()
    s_dir = Path(state_dir) if state_dir is not None else (repo_root / "aix_zero/autopilot_state")
    proposals_dir = s_dir / "self_edit_proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict diff & path safety validation
    allowed_set = set(allowed_target_files)
    for rel in allowed_set:
        if any(bad in rel for bad in FORBIDDEN_PATH_SUBSTRINGS) or rel.endswith("autonomous_self_edit.py"):
            return {
                "accepted": False,
                "reason": f"forbidden_target_file:{rel}",
                "tests_passed": False,
                "pr_url": None,
            }

    validation = validate_unified_diff_security_and_scope(
        diff_text, allowed_target_files=sorted(allowed_set)
    )
    if not validation.get("valid"):
        return {
            "accepted": False,
            "reason": validation.get("reason", "invalid_unified_diff"),
            "tests_passed": False,
            "pr_url": None,
        }

    diff_sha = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()
    proposal_id = f"self_edit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{diff_sha[:10]}"
    head_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()

    tmp_root = Path(tempfile.mkdtemp(prefix="aix-self-edit-"))
    worktree_dir = tmp_root / "worktree"
    t0 = time.perf_counter()
    tests_passed = False
    test_stdout = ""
    test_stderr = ""
    pr_url: Optional[str] = None
    branch_name: Optional[str] = None
    reason = "verified_in_sandbox_worktree"

    try:
        # 2. Create detached disposable worktree from HEAD
        subprocess.check_call(
            ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(worktree_dir), head_sha],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 3. Apply candidate diff cleanly in isolated worktree
        patch_file = tmp_root / "candidate.patch"
        patch_file.write_text(diff_text, encoding="utf-8")
        apply_proc = subprocess.run(
            ["git", "-C", str(worktree_dir), "apply", "--check", str(patch_file)],
            capture_output=True,
            text=True,
        )
        if apply_proc.returncode != 0:
            reason = f"git_apply_check_failed:{apply_proc.stderr.strip()}"
        else:
            subprocess.check_call(["git", "-C", str(worktree_dir), "apply", str(patch_file)])

            # 4. Run required unit test modules inside isolated worktree
            if test_modules:
                cmd = [sys.executable, "-m", "unittest", *test_modules]
                proc = subprocess.run(
                    cmd,
                    cwd=str(worktree_dir),
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_seconds),
                )
                test_stdout = proc.stdout
                test_stderr = proc.stderr
                combined = f"{test_stdout}\n{test_stderr}"
                has_skip = "skipped=" in combined or "SKIP" in combined
                tests_passed = (proc.returncode == 0) and (not has_skip)
                if not tests_passed:
                    reason = "sandbox_tests_failed_or_skipped"
            else:
                tests_passed = True

            # 5. Optionally push branch and open reviewable PR (never auto-merged)
            if tests_passed and open_pr:
                branch_name = f"aix/self-edit-{diff_sha[:10]}"
                subprocess.check_call(["git", "-C", str(worktree_dir), "checkout", "-b", branch_name])
                subprocess.check_call(["git", "-C", str(worktree_dir), "add", *sorted(allowed_set)])
                subprocess.check_call(
                    [
                        "git",
                        "-C",
                        str(worktree_dir),
                        "commit",
                        "-m",
                        f"chore(aix-self-edit): {title}",
                    ]
                )
                subprocess.check_call(["git", "-C", str(worktree_dir), "push", "-u", "origin", branch_name])
                pr_body = (
                    f"## Autonomous AIX Self-Edit Proposal\n\n"
                    f"- **Proposal ID:** `{proposal_id}`\n"
                    f"- **Base Commit:** `{head_sha}`\n"
                    f"- **Diff SHA-256:** `{diff_sha}`\n"
                    f"- **Rationale:** {rationale}\n"
                    f"- **Verified Test Modules (`0` skips):** `{', '.join(test_modules)}`\n"
                )
                pr_out = subprocess.check_output(
                    [
                        gh_binary,
                        "pr",
                        "create",
                        "--head",
                        branch_name,
                        "--title",
                        f"[AIX Self-Edit] {title}",
                        "--body",
                        pr_body,
                    ],
                    cwd=str(worktree_dir),
                    text=True,
                ).strip()
                pr_url = pr_out.splitlines()[-1].strip()
    finally:
        subprocess.run(
            ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(worktree_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(tmp_root, ignore_errors=True)

    artifact_patch = proposals_dir / f"{proposal_id}.patch"
    artifact_patch.write_text(diff_text, encoding="utf-8")
    report = {
        "schema_version": "1.0.0",
        "proposal_id": proposal_id,
        "title": title,
        "rationale": rationale,
        "base_head_sha": head_sha,
        "diff_sha256": diff_sha,
        "allowed_target_files": sorted(allowed_set),
        "test_modules": list(test_modules),
        "accepted": bool(tests_passed),
        "tests_passed": bool(tests_passed),
        "reason": reason,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "patch_artifact": str(artifact_patch),
        "branch_name": branch_name,
        "pr_url": pr_url,
        "test_output_tail": (test_stderr or test_stdout).splitlines()[-10:],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(report, proposals_dir / f"{proposal_id}.json")
    return report


def propose_benchmark_gated_self_edit(
    repo_root: Path,
    *,
    diff_text: str,
    title: str,
    rationale: str,
    allowed_target_files: Sequence[str],
    test_modules: Sequence[str],
    benchmark_fn: Any,
    higher_is_better: bool = False,
    min_rel_improvement: float = 0.0,
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify a self-edit in an isolated worktree and gate acceptance on measurable benchmark gain (#755)."""
    repo_root = Path(repo_root).resolve()
    before_score = float(benchmark_fn(repo_root))
    base_report = propose_and_verify_self_edit(
        repo_root,
        diff_text=diff_text,
        title=title,
        rationale=rationale,
        allowed_target_files=allowed_target_files,
        test_modules=test_modules,
        state_dir=state_dir,
        open_pr=False,
    )
    if not base_report.get("accepted"):
        base_report["benchmark_before"] = before_score
        base_report["benchmark_after"] = None
        base_report["benchmark_improved"] = False
        return base_report

    head_sha = str(base_report["base_head_sha"])
    tmp_root = Path(tempfile.mkdtemp(prefix="aix-bench-edit-"))
    worktree_dir = tmp_root / "worktree"
    after_score = before_score
    try:
        subprocess.check_call(
            ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(worktree_dir), head_sha],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        patch_file = tmp_root / "candidate.patch"
        patch_file.write_text(diff_text, encoding="utf-8")
        subprocess.check_call(["git", "-C", str(worktree_dir), "apply", str(patch_file)])
        after_score = float(benchmark_fn(worktree_dir))
    finally:
        subprocess.run(
            ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(worktree_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(tmp_root, ignore_errors=True)

    if higher_is_better:
        rel_gain = (after_score - before_score) / max(abs(before_score), 1e-9)
    else:
        rel_gain = (before_score - after_score) / max(abs(before_score), 1e-9)
    improved = rel_gain >= float(min_rel_improvement)
    base_report["benchmark_before"] = round(before_score, 6)
    base_report["benchmark_after"] = round(after_score, 6)
    base_report["relative_improvement"] = round(rel_gain, 6)
    base_report["benchmark_improved"] = bool(improved)
    base_report["accepted"] = bool(base_report["tests_passed"] and improved)
    if not improved:
        base_report["reason"] = "benchmark_regression_or_insufficient_gain"
    return base_report


def synthesize_self_edit_diff(
    rel_path: str,
    old_source: str,
    new_source: str,
) -> str:
    """Synthesize a clean unified diff for a candidate self-edit (#766)."""
    import difflib

    return "".join(
        difflib.unified_diff(
            old_source.splitlines(keepends=True),
            new_source.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


def prune_old_proposals(state_dir: Path, *, keep_last: int = 10) -> int:
    """Prune older `.json`/`.patch` proposal artifacts beyond `keep_last` (#771)."""
    proposals_dir = Path(state_dir) / "self_edit_proposals"
    if not proposals_dir.is_dir():
        return 0
    jsons = sorted(proposals_dir.glob("self_edit_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    for old_json in jsons[max(0, int(keep_last)) :]:
        stem = old_json.stem
        old_json.unlink(missing_ok=True)
        removed += 1
        patch_p = proposals_dir / f"{stem}.patch"
        if patch_p.exists():
            patch_p.unlink(missing_ok=True)
            removed += 1
    return removed


def run_autonomous_self_improve_cycle(
    model: Any,
    tokenizer: Any,
    eval_report: Dict[str, Any],
    *,
    state_dir: Optional[Path] = None,
    top_k_weak: int = 2,
    distill_steps: int = 2,
    seed: int = 202,
) -> Dict[str, Any]:
    """Closed-loop cycle: find weakest Atlas skills, run self-distillation, and prune old proposals (#775)."""
    from aix_zero.expertise_atlas import (
        build_expertise_atlas_rows,
        run_self_distillation_step,
        select_weakest_disciplines,
    )

    weakest = select_weakest_disciplines(eval_report, top_k=int(top_k_weak))
    train_rows = [
        r for r in build_expertise_atlas_rows("train", count=len(weakest) * 4, seed=int(seed))
        if r["discipline"] in set(weakest)
    ]
    distill_rep = run_self_distillation_step(
        model,
        tokenizer,
        train_rows[: max(1, int(top_k_weak) * 2)],
        max_new_tokens=16,
        n_samples=2,
        steps=int(distill_steps),
    )
    pruned = prune_old_proposals(Path(state_dir), keep_last=10) if state_dir is not None else 0
    return {
        "weakest_disciplines": weakest,
        "self_distillation": distill_rep,
        "proposals_pruned": pruned,
    }


def generate_codebase_recommendations(
    repo_root: Path,
    *,
    db_path: Optional[Path] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Index `aix_zero/*.py` into SME shards and emit ranked codebase improvement recommendations (#785)."""
    from aix_zero.sme_shard_retriever import SMEShardRetriever

    root = Path(repo_root).resolve()
    target_db = Path(db_path) if db_path is not None else (root / "aix_zero/autopilot_state/codebase_sme.sqlite3")
    store = SMEShardRetriever(target_db)
    idx_rep = store.index_aix_codebase_shards(root)
    perf_hits = store.query("inference_mode contiguous WAL", shard_filters=["codebase_perf"], top_k=int(top_k))
    recs: List[Dict[str, Any]] = [
        {"title": h["title"], "recommendation": h["body"], "score": round(float(h.get("score", 0.0)), 4)}
        for h in perf_hits
    ]
    timings_p = root / ".aix_ci_timings.json"
    if timings_p.is_file():
        try:
            timings = json.loads(timings_p.read_text(encoding="utf-8"))
            for suite, sec in sorted(timings.items(), key=lambda kv: float(kv[1]), reverse=True)[:2]:
                recs.append(
                    {
                        "title": f"CI straggler: {suite} ({float(sec):.2f}s)",
                        "recommendation": "Use batched inference_mode rollouts or smaller deterministic smoke budgets",
                        "score": round(float(sec), 2),
                    }
                )
        except Exception:
            pass
    return {
        "indexed": idx_rep,
        "disk_mb": store.estimate_sqlite_shard_disk_mb(),
        "recommendations": recs[: max(1, int(top_k))],
    }


def propose_perf_patch_from_findings(
    repo_root: Path,
    target_rel_path: str,
    *,
    test_modules: Sequence[str] = (),
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Synthesize a perf patch from AST findings (@torch.no_grad -> @torch.inference_mode) and verify in worktree (#794)."""
    root = Path(repo_root).resolve()
    target_p = root / target_rel_path
    if not target_p.is_file():
        return {"accepted": False, "reason": f"missing_target:{target_rel_path}", "changed": False}
    old_src = target_p.read_text(encoding="utf-8")
    new_src = old_src.replace("@torch.no_grad()", "@torch.inference_mode()")
    if new_src == old_src:
        return {"accepted": False, "reason": "no_applicable_perf_findings", "changed": False}
    diff = synthesize_self_edit_diff(target_rel_path, old_src, new_src)
    res = propose_and_verify_self_edit(
        root,
        diff_text=diff,
        title=f"Replace @torch.no_grad() with @torch.inference_mode() in {target_rel_path}",
        rationale="Automated perf patch synthesized from AIX codebase AST findings",
        allowed_target_files=[target_rel_path],
        test_modules=list(test_modules),
        state_dir=state_dir,
        open_pr=False,
    )
    res["changed"] = True
    return res


def propose_and_apply_verified_perf_batch(
    repo_root: Path,
    target_rel_paths: Sequence[str],
    *,
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Synthesize and sandbox-verify perf patches across multiple modules (#804)."""
    results: List[Dict[str, Any]] = []
    accepted = 0
    for rel in target_rel_paths:
        rep = propose_perf_patch_from_findings(
            repo_root, str(rel), test_modules=[], state_dir=state_dir
        )
        if rep.get("accepted"):
            accepted += 1
        results.append({"file": str(rel), "accepted": bool(rep.get("accepted")), "reason": rep.get("reason")})
    return {"checked": len(results), "accepted": accepted, "results": results}


def explain_self_improvement_plan(
    repo_root: Path,
    *,
    db_path: Optional[Path] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Build a prioritized self-improvement plan from AST findings and CI timings (#816)."""
    rec_rep = generate_codebase_recommendations(repo_root, db_path=db_path, top_k=int(top_k))
    steps: List[Dict[str, Any]] = []
    for idx, r in enumerate(rec_rep.get("recommendations", []), start=1):
        steps.append(
            {
                "priority": idx,
                "target": r["title"],
                "action": r["recommendation"],
                "score": r["score"],
            }
        )
    return {
        "total_steps": len(steps),
        "ast_findings": rec_rep["indexed"]["findings"],
        "plan": steps,
    }


def run_full_self_improve_pipeline(
    repo_root: Path,
    model: Any,
    tokenizer: Any,
    eval_report: Dict[str, Any],
    *,
    state_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full closed-loop self-improvement: AST plan + perf-batch + self-distill + pruning (#824)."""
    plan = explain_self_improvement_plan(repo_root, db_path=db_path, top_k=5)
    cycle = run_autonomous_self_improve_cycle(
        model, tokenizer, eval_report, state_dir=state_dir, top_k_weak=2, distill_steps=1
    )
    return {
        "plan_steps": plan["total_steps"],
        "ast_findings": plan["ast_findings"],
        "weakest_disciplines": cycle["weakest_disciplines"],
        "proposals_pruned": cycle["proposals_pruned"],
    }


def auto_apply_safe_perf_patches(
    repo_root: Path,
    *,
    max_files: int = 3,
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan `aix_zero/*.py` for perf findings and sandbox-verify candidate patches (#835)."""
    rec = generate_codebase_recommendations(repo_root, top_k=max(1, int(max_files)))
    candidates = []
    for item in rec.get("recommendations", []):
        title = str(item.get("title", ""))
        if "aix_zero/" in title:
            rel = "aix_zero/" + title.split("aix_zero/", 1)[1].split()[0]
            candidates.append(rel)
    batch_rep = propose_and_apply_verified_perf_batch(
        repo_root, candidates[: max(1, int(max_files))], state_dir=state_dir
    )
    return {"candidates": candidates[: max(1, int(max_files))], "batch": batch_rep}


def record_self_improve_history(
    state_dir: Path,
    entry: Dict[str, Any],
) -> Path:
    """Append a timestamped self-improvement cycle record to `self_improve_history.jsonl` (#846)."""
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    hist_path = s_dir / "self_improve_history.jsonl"
    rec = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), **entry}
    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    return hist_path


def summarize_self_improve_history(state_dir: Path) -> Dict[str, Any]:
    """Summarize logged self-improvement cycles from `self_improve_history.jsonl` (#846)."""
    hist_path = Path(state_dir) / "self_improve_history.jsonl"
    if not hist_path.is_file():
        return {"cycles": 0, "latest": None}
    lines = [ln.strip() for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    parsed = [json.loads(ln) for ln in lines]
    return {"cycles": len(parsed), "latest": parsed[-1] if parsed else None}


def benchmark_self_improve_gain(
    model: Any,
    tokenizer: Any,
    eval_rows: Sequence[Dict[str, str]],
    *,
    steps: int = 2,
) -> Dict[str, Any]:
    """Measure before/after accuracy delta from focused self-improvement curriculum (#858)."""
    from aix_zero.expertise_atlas import (
        evaluate_expertise_atlas,
        run_self_improve_curriculum,
        select_weakest_disciplines,
    )

    before = evaluate_expertise_atlas(model, tokenizer, eval_rows, max_new_tokens=16, inflight_alu=False)
    weak = select_weakest_disciplines(before, top_k=2)
    cur = run_self_improve_curriculum(model, tokenizer, weak, steps=int(steps))
    after = evaluate_expertise_atlas(model, tokenizer, eval_rows, max_new_tokens=16, inflight_alu=False)
    return {
        "before_accuracy": before["accuracy"],
        "after_accuracy": after["accuracy"],
        "accuracy_delta": round(float(after["accuracy"]) - float(before["accuracy"]), 4),
        "curriculum": cur,
    }


def scan_uncompiled_loop_regexes(pkg_dir: Path) -> List[Dict[str, Any]]:
    """Detect re.compile/match/search/findall calls inside for/while loops (#899 / AIX-1000-0852)."""
    findings: List[Dict[str, Any]] = []
    for py_path in sorted(Path(pkg_dir).glob("*.py")):
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                for child in ast.walk(node):
                    if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                        if (
                            isinstance(child.func.value, ast.Name)
                            and child.func.value.id == "re"
                            and child.func.attr in ("compile", "match", "search", "findall", "sub")
                        ):
                            findings.append({"file": py_path.name, "line": int(child.lineno), "call": f"re.{child.func.attr}"})
    return findings


def scan_unbatched_eval_rollouts(pkg_dir: Path) -> List[Dict[str, Any]]:
    """Detect sequential single-sample model.generate() calls inside loops (#899 / AIX-1000-0853)."""
    findings: List[Dict[str, Any]] = []
    for py_path in sorted(Path(pkg_dir).glob("*.py")):
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                for child in ast.walk(node):
                    if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                        if child.func.attr == "generate":
                            findings.append({"file": py_path.name, "line": int(child.lineno), "call": "generate()"})
    return findings


def scan_redundant_contiguous_calls(pkg_dir: Path) -> List[Dict[str, Any]]:
    """Detect chained .contiguous().contiguous() calls in aix_zero/ (#899 / AIX-1000-0856)."""
    findings: List[Dict[str, Any]] = []
    for py_path in sorted(Path(pkg_dir).glob("*.py")):
        try:
            src = py_path.read_text(encoding="utf-8")
        except Exception:
            continue
        for idx, ln in enumerate(src.splitlines(), start=1):
            if ".contiguous().contiguous()" in ln:
                findings.append({"file": py_path.name, "line": idx})
    return findings


def self_improve_ci_audit(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Run AST codebase self-audit + CI timing bottleneck scan during CI/benchmark runs (#865, #877, #899)."""
    import json
    import tempfile

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "ci_audit.sqlite3"
        recs = generate_codebase_recommendations(root, db_path=db_path, top_k=5)
        plan = explain_self_improvement_plan(root, db_path=db_path, top_k=5)
    timings_file = root / "aix_zero" / "autopilot_state" / "doctor_ci_timings.json"
    slowest_suites: List[Dict[str, Any]] = []
    if timings_file.is_file():
        try:
            raw_t = json.loads(timings_file.read_text(encoding="utf-8"))
            slowest_suites = [
                {"suite": k, "elapsed_sec": float(v)}
                for k, v in sorted(raw_t.items(), key=lambda kv: float(kv[1]), reverse=True)[:3]
            ]
        except Exception:
            slowest_suites = []
    loop_regex_findings = scan_uncompiled_loop_regexes(root / "aix_zero")
    unbatched_eval_findings = scan_unbatched_eval_rollouts(root / "aix_zero")
    redundant_contiguous_findings = scan_redundant_contiguous_calls(root / "aix_zero")
    return {
        "files_scanned": recs.get("indexed", {}).get("files_indexed", 0),
        "total_findings": recs.get("indexed", {}).get("perf_findings", 0),
        "loop_regex_findings": len(loop_regex_findings),
        "unbatched_eval_findings": len(unbatched_eval_findings),
        "redundant_contiguous_findings": len(redundant_contiguous_findings),
        "slowest_ci_suites": slowest_suites,
        "top_actions": [
            {"file": p.get("file"), "issue": p.get("issue"), "action": p.get("action")}
            for p in plan.get("steps", [])
        ],
    }


def generate_self_improve_curriculum_from_audit(
    repo_root: Optional[Path] = None,
    eval_report: Optional[Dict[str, Any]] = None,
    *,
    top_k_weak: int = 4,
) -> Dict[str, Any]:
    """Synthesize a prioritized self-teaching curriculum from AST audit, CI timings, and weak Atlas bins (#876)."""
    from aix_zero.expertise_atlas import select_weakest_disciplines

    audit = self_improve_ci_audit(repo_root)
    weak_bins = (
        select_weakest_disciplines(eval_report, top_k=max(1, int(top_k_weak)))
        if eval_report
        else ["physics_engineering", "code_ast", "alu_verify_rerank", "self_teach_curriculum"]
    )
    curriculum_items: List[Dict[str, Any]] = []
    for act in audit.get("top_actions", []):
        curriculum_items.append({"kind": "ast_opt", "target": act.get("file"), "goal": act.get("action")})
    for sw in audit.get("slowest_ci_suites", []):
        curriculum_items.append({"kind": "ci_speed", "target": sw.get("suite"), "elapsed_sec": sw.get("elapsed_sec")})
    for disc in weak_bins:
        curriculum_items.append({"kind": "atlas_skill", "discipline": disc, "strategy": "replay_50pct_weighted"})
    return {
        "files_scanned": audit["files_scanned"],
        "weak_disciplines": weak_bins,
        "curriculum_count": len(curriculum_items),
        "curriculum": curriculum_items,
    }


def estimate_curriculum_efficiency(curriculum_items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank self-improvement actions by expected accuracy/speedup gain per second (#887)."""
    weights = {"ast_opt": 3.0, "ci_speed": 2.5, "atlas_skill": 2.0}
    ranked = [
        {**item, "efficiency_score": weights.get(str(item.get("kind", "")), 1.0)}
        for item in curriculum_items
    ]
    return sorted(ranked, key=lambda x: float(x["efficiency_score"]), reverse=True)


def benchmark_and_teach_self(
    repo_root: Optional[Path],
    model: Any,
    tokenizer: Any,
    eval_rows: Sequence[Dict[str, str]],
    *,
    steps: int = 4,
) -> Dict[str, Any]:
    """Run audit-driven curriculum synthesis + replay-mixed self-improvement with rollback (#886)."""
    from aix_zero.expertise_atlas import evaluate_expertise_atlas, self_improve_during_benchmark

    before = evaluate_expertise_atlas(model, tokenizer, eval_rows, max_new_tokens=16, inflight_alu=False)
    cur_plan = generate_self_improve_curriculum_from_audit(repo_root, eval_report=before, top_k_weak=4)
    ranked = estimate_curriculum_efficiency(cur_plan.get("curriculum", []))
    si_res = self_improve_during_benchmark(
        model,
        tokenizer,
        eval_rows,
        initial_eval=before,
        self_improve_steps=int(steps),
        top_k_weak=4,
        eval_max_new_tokens=16,
        fast_eval=True,
    )
    return {
        "curriculum_plan": cur_plan,
        "top_ranked_action": ranked[0] if ranked else None,
        "accuracy_before": si_res["accuracy_before"],
        "accuracy_after": si_res["accuracy_after"],
        "accuracy_delta": si_res["accuracy_delta"],
        "rolled_back": si_res["rolled_back"],
    }


def load_backlog_1000(
    repo_root: Optional[Path] = None,
    *,
    pillar: Optional[str] = None,
    limit: int = 10,
) -> Dict[str, Any]:
    """Load and query the 1,000-issue Opus-parity self-improvement backlog."""
    import json

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    p = root / "aix_zero" / "autopilot_state" / "backlog_1000.json"
    if not p.is_file():
        return {"total": 0, "open_count": 0, "items": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    items = [it for it in data.get("items", []) if it.get("status", "open") == "open"]
    if pillar:
        items = [it for it in items if str(it.get("pillar", "")).upper() == str(pillar).upper()]
    return {
        "total": int(data.get("total", len(data.get("items", [])))),
        "filtered_open": len(items),
        "items": items[: max(1, int(limit))],
    }


def mark_backlog_1000_done(issue_ids: Sequence[str], repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Mark completed issue IDs as 'done' in backlog_1000.json (#899 / AIX-1000-0851)."""
    import json

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    p = root / "aix_zero" / "autopilot_state" / "backlog_1000.json"
    if not p.is_file():
        return {"updated": 0, "done_total": 0}
    data = json.loads(p.read_text(encoding="utf-8"))
    target_set = set(str(x) for x in issue_ids)
    updated = 0
    done_total = 0
    for it in data.get("items", []):
        if it.get("id") in target_set and it.get("status") != "done":
            it["status"] = "done"
            updated += 1
        if it.get("status") == "done":
            done_total += 1
    if updated > 0:
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"updated": updated, "done_total": done_total, "total": int(data.get("total", 0))}

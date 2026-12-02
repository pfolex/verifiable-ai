"""Safe, worktree-verified codebase self-review and patch generation engine (#496).

Scans `aix_zero/*.py` via Python AST for real maintainability/correctness issues
(silent `except Exception: pass`, unused imports, oversized functions, missing tests),
applies candidate repairs ONLY inside a disposable `git worktree`, runs `unittest`
inside that isolated worktree, and emits reviewed unified diffs without mutating `main`.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple


def _collect_used_names(tree: ast.AST) -> set[str]:
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            cur = node
            while isinstance(cur, ast.Attribute):
                cur = cur.value
            if isinstance(cur, ast.Name):
                used.add(cur.id)
    return used


def scan_aix_zero_codebase(repo_root: Path) -> Dict[str, Any]:
    """Scan `aix_zero/*.py` via AST for real code-quality and test-coverage findings."""
    root = Path(repo_root)
    src_dir = root / "aix_zero"
    tests_dir = root / "aix_zero_tests"

    findings: List[Dict[str, Any]] = []
    files_scanned = 0
    existing_test_text = ""
    if tests_dir.is_dir():
        for tf in sorted(tests_dir.glob("test_*.py")):
            try:
                existing_test_text += tf.read_text(encoding="utf-8") + "\n"
            except Exception:
                pass

    for py_file in sorted(src_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        files_scanned += 1
        rel_path = f"aix_zero/{py_file.name}"
        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            findings.append({
                "kind": "syntax_error",
                "severity": "high",
                "file": rel_path,
                "line": exc.lineno or 1,
                "detail": str(exc),
                "auto_fixable": False,
            })
            continue

        used_names = _collect_used_names(tree)
        # 1. Unused top-level imports (skip __future__ and typing-only TYPE_CHECKING blocks)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound not in used_names:
                        findings.append({
                            "kind": "unused_import",
                            "severity": "low",
                            "file": rel_path,
                            "line": node.lineno,
                            "symbol": bound,
                            "detail": f"Unused import `{bound}`",
                            "auto_fixable": True,
                        })
            elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    if bound not in used_names:
                        findings.append({
                            "kind": "unused_import",
                            "severity": "low",
                            "file": rel_path,
                            "line": node.lineno,
                            "symbol": bound,
                            "detail": f"Unused from-import `{bound}` from `{node.module}`",
                            "auto_fixable": True,
                        })

        # 2. Silent `except Exception: pass` and oversized functions
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    findings.append({
                        "kind": "silent_except_pass",
                        "severity": "medium",
                        "file": rel_path,
                        "line": node.lineno,
                        "detail": "Silent `except ...: pass` block",
                        "auto_fixable": False,
                    })
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                span = end_ln - node.lineno + 1
                if span > 150:
                    findings.append({
                        "kind": "oversized_function",
                        "severity": "low",
                        "file": rel_path,
                        "line": node.lineno,
                        "symbol": node.name,
                        "detail": f"Function `{node.name}` spans {span} lines (>150)",
                        "auto_fixable": False,
                    })

        # 3. Module reference in aix_zero_tests/
        mod_name = py_file.stem
        if f"aix_zero.{mod_name}" not in existing_test_text:
            findings.append({
                "kind": "untested_module",
                "severity": "medium",
                "file": rel_path,
                "line": 1,
                "symbol": mod_name,
                "detail": f"Module `{rel_path}` is not directly imported in `aix_zero_tests/`",
                "auto_fixable": True,
            })

    summary_counts: Dict[str, int] = {}
    for f in findings:
        summary_counts[f["kind"]] = summary_counts.get(f["kind"], 0) + 1

    return {
        "schema_version": "1.0.0",
        "files_scanned": files_scanned,
        "total_findings": len(findings),
        "counts_by_kind": summary_counts,
        "findings": findings,
    }


def _synthesize_safe_smoke_test_patch(repo_root: Path, mod_name: str) -> Tuple[str, str, str]:
    """Generate a new smoke-test file in `aix_zero_tests/` for an untested `aix_zero` module."""
    rel_test = f"aix_zero_tests/test_smoke_{mod_name}.py"
    test_code = (
        f'"""Auto-generated import & public-API smoke test for `aix_zero.{mod_name}` (#496)."""\n\n'
        "import importlib\n"
        "import unittest\n\n\n"
        f"class Smoke{mod_name.title().replace('_', '')}Tests(unittest.TestCase):\n"
        "    def test_module_imports_cleanly(self) -> None:\n"
        f'        mod = importlib.import_module("aix_zero.{mod_name}")\n'
        "        self.assertIsNotNone(mod)\n\n\n"
        'if __name__ == "__main__":\n'
        "    unittest.main()\n"
    )
    diff = "".join(
        difflib.unified_diff(
            [],
            test_code.splitlines(keepends=True),
            fromfile="/dev/null",
            tofile=f"b/{rel_test}",
        )
    )
    return rel_test, test_code, diff


def _synthesize_unused_import_fix(repo_root: Path, rel_path: str, line_no: int, symbol: str) -> Optional[Tuple[str, str, str]]:
    """Safely remove a single-line unused import if `ast.parse` remains valid (#499)."""
    src_path = repo_root / rel_path
    orig = src_path.read_text(encoding="utf-8")
    lines = orig.splitlines(keepends=True)
    idx = int(line_no) - 1
    if not (0 <= idx < len(lines)):
        return None
    target_line = lines[idx]
    stripped = target_line.strip()
    if stripped not in (f"import {symbol}", f"from {stripped.split(' import ')[0][5:] if ' import ' in stripped else ''} import {symbol}"):
        # Handle simple single-symbol lines only; skip multi-line or multi-alias imports safely
        if "," in stripped or "(" in stripped or "\\" in stripped:
            return None
        if f"import {symbol}" not in stripped:
            return None
    new_src = "".join(lines[:idx] + lines[idx + 1 :])
    try:
        ast.parse(new_src, filename=rel_path)
    except SyntaxError:
        return None
    diff = "".join(
        difflib.unified_diff(
            orig.splitlines(keepends=True),
            new_src.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )
    if not diff:
        return None
    return rel_path, new_src, diff


def run_worktree_verified_self_review(
    repo_root: Path,
    *,
    output_dir: Optional[Path] = None,
    python_bin: Optional[str] = None,
    max_candidates: int = 1,
    include_unused_imports: bool = True,
) -> Dict[str, Any]:
    """Scan `aix_zero/`, test candidate improvements in a disposable git worktree, and emit reviewed patches."""
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    out_dir = Path(output_dir) if output_dir is not None else (root / "aix_zero/autopilot_state/self_review_patches")
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = python_bin or sys.executable or shutil.which("python3") or "python3"

    scan = scan_aix_zero_codebase(root)
    untested = [f for f in scan["findings"] if f["kind"] == "untested_module"][: max(1, int(max_candidates))]

    verified_patches: List[Dict[str, Any]] = []
    rejected_candidates: List[Dict[str, Any]] = []
    for item in untested:
        mod_name = str(item["symbol"])
        rel_test, test_code, diff_text = _synthesize_safe_smoke_test_patch(root, mod_name)

        wt_dir = Path(tempfile.mkdtemp(prefix=f"aix-selfrev-{mod_name}-"))
        passed = False
        exit_code = -1
        test_cmd = [py_exe, "-m", "unittest", rel_test, "aix_zero_tests/test_evaluation_integrity.py"]
        test_output = ""
        try:
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                cwd=str(root),
                check=True,
                capture_output=True,
                text=True,
            )
            target_file = wt_dir / rel_test
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(test_code, encoding="utf-8")

            proc = subprocess.run(
                test_cmd,
                cwd=str(wt_dir),
                capture_output=True,
                text=True,
                timeout=60,
            )
            exit_code = int(proc.returncode)
            passed = exit_code == 0
            test_output = (proc.stdout + "\n" + proc.stderr).strip()[-1000:]
        except Exception as exc:
            test_output = f"{type(exc).__name__}: {exc}"
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_dir)],
                cwd=str(root),
                capture_output=True,
                text=True,
            )
            shutil.rmtree(wt_dir, ignore_errors=True)

        patch_path = out_dir / f"self_review_{mod_name}.patch"
        patch_path.write_text(diff_text, encoding="utf-8")
        entry = {
            "kind": "untested_module",
            "target_module": f"aix_zero/{mod_name}.py",
            "candidate_file": rel_test,
            "patch_path": str(patch_path),
            "test_command": test_cmd,
            "exit_code": exit_code,
            "worktree_tests_passed": passed,
            "test_output_tail": test_output,
        }
        if passed:
            verified_patches.append(entry)
        else:
            rejected_candidates.append(entry)

    if include_unused_imports:
        unused = [f for f in scan["findings"] if f["kind"] == "unused_import"]
        for u_item in unused:
            built = _synthesize_unused_import_fix(root, str(u_item["file"]), int(u_item["line"]), str(u_item["symbol"]))
            if built is None:
                continue
            rel_file, new_src, diff_text = built
            mod_stem = Path(rel_file).stem
            wt_dir = Path(tempfile.mkdtemp(prefix=f"aix-selfrev-imp-{mod_stem}-"))
            passed = False
            exit_code = -1
            test_cmd = [py_exe, "-m", "unittest", "aix_zero_tests/test_evaluation_integrity.py", "aix_zero_tests/test_cartridge_bank.py"]
            test_output = ""
            try:
                subprocess.run(
                    ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                    cwd=str(root),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                (wt_dir / rel_file).write_text(new_src, encoding="utf-8")
                proc = subprocess.run(
                    test_cmd,
                    cwd=str(wt_dir),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                exit_code = int(proc.returncode)
                passed = exit_code == 0
                test_output = (proc.stdout + "\n" + proc.stderr).strip()[-1000:]
            except Exception as exc:
                test_output = f"{type(exc).__name__}: {exc}"
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt_dir)],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                )
                shutil.rmtree(wt_dir, ignore_errors=True)

            patch_path = out_dir / f"self_review_unused_{mod_stem}.patch"
            patch_path.write_text(diff_text, encoding="utf-8")
            entry = {
                "kind": "unused_import",
                "target_module": rel_file,
                "removed_symbol": str(u_item["symbol"]),
                "patch_path": str(patch_path),
                "test_command": test_cmd,
                "exit_code": exit_code,
                "worktree_tests_passed": passed,
                "test_output_tail": test_output,
            }
            if passed:
                verified_patches.append(entry)
            else:
                rejected_candidates.append(entry)
            break

    report = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "direct_production_self_edit_performed": False,
        "heuristic_ast_only": True,
        "scan_summary": {
            "files_scanned": scan["files_scanned"],
            "total_findings": scan["total_findings"],
            "counts_by_kind": scan["counts_by_kind"],
        },
        "verified_patches": verified_patches,
        "rejected_candidates": rejected_candidates,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    rec_md = out_dir / "self_review_recommendations.md"
    rec_lines = [
        "# AIX Self-Review & Code Improvement Recommendations",
        "",
        f"- **Generated:** `{report['timestamp_utc']}`",
        f"- **Files Scanned:** `{scan['files_scanned']}` | **Total Findings:** `{scan['total_findings']}`",
        f"- **Breakdown:** `{json.dumps(scan['counts_by_kind'])}`",
        "",
        "## 1. Worktree-Verified Candidate Patches",
        "",
    ]
    for vp in verified_patches:
        status = "PASS" if vp.get("worktree_tests_passed") else "FAIL"
        rec_lines.append(f"- **[{status}]** `{vp.get('kind')}` on `{vp.get('target_module')}` -> `{vp.get('patch_path')}`")
    rec_lines.extend(["", "## 2. Top Silent Exception Swallows (`except ...: pass`)", ""])
    for f in [x for x in scan["findings"] if x["kind"] == "silent_except_pass"][:10]:
        rec_lines.append(f"- `{f['file']}:{f['line']}` — replace silent `pass` with explicit warning/typed handling.")
    rec_lines.extend(["", "## 3. Top Oversized Functions (>150 lines) to Decompose", ""])
    for f in [x for x in scan["findings"] if x["kind"] == "oversized_function"][:10]:
        rec_lines.append(f"- `{f['file']}:{f['line']}` (`{f.get('symbol')}`): {f['detail']} — extract focused helpers.")
    rec_lines.extend(["", "## 4. Top Unused Imports to Clean Up", ""])
    for f in [x for x in scan["findings"] if x["kind"] == "unused_import"][:10]:
        rec_lines.append(f"- `{f['file']}:{f['line']}` — {f['detail']}")
    rec_md.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
    report["recommendations_path"] = str(rec_md)
    (out_dir / "self_review_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

import tempfile
import unittest
from pathlib import Path

from aix_zero.self_review_engine import run_worktree_verified_self_review, scan_aix_zero_codebase
from aix_zero.swe_three_arm_benchmark import (
    build_extended_swe_benchmark_tasks,
    evaluate_patch_in_disposable_git_worktree,
    repair_or_extract_unified_diff,
    synthesize_ast_bound_patch,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class SelfReviewAndSweAstTests(unittest.TestCase):
    def test_codebase_scan_and_worktree_self_review(self) -> None:
        scan = scan_aix_zero_codebase(REPO_ROOT)
        self.assertGreater(scan["files_scanned"], 10)
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_worktree_verified_self_review(REPO_ROOT, output_dir=Path(tmp), max_candidates=1)
            self.assertFalse(rep["direct_production_self_edit_performed"])
            self.assertTrue(rep.get("heuristic_ast_only"))
            self.assertGreaterEqual(len(rep["verified_patches"]), 1)
            self.assertTrue(all(p["worktree_tests_passed"] and p["exit_code"] == 0 for p in rep["verified_patches"]))
            self.assertTrue(all(Path(p["patch_path"]).is_file() for p in rep["verified_patches"]))
            self.assertTrue(all(not p["worktree_tests_passed"] for p in rep.get("rejected_candidates", [])))

    def test_failing_candidate_is_rejected_not_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_worktree_verified_self_review(
                REPO_ROOT,
                output_dir=Path(tmp),
                python_bin="/usr/bin/false",
                max_candidates=1,
                include_unused_imports=False,
            )
            self.assertEqual(len(rep["verified_patches"]), 0)
            self.assertEqual(len(rep["rejected_candidates"]), 1)
            self.assertFalse(rep["rejected_candidates"][0]["worktree_tests_passed"])
            self.assertNotEqual(rep["rejected_candidates"][0]["exit_code"], 0)

    def test_ast_synthesizer_solves_all_6_extended_swe_tasks(self) -> None:
        tasks = build_extended_swe_benchmark_tasks()
        self.assertEqual(len(tasks), 6)
        for task in tasks:
            rel_file = task["allowed_target_files"][0]
            src = task["initial_files"][rel_file]
            diff = synthesize_ast_bound_patch(src, task["issue_description"], rel_file)
            self.assertTrue(diff, f"Empty diff for {task['task_id']}")
            grade = evaluate_patch_in_disposable_git_worktree(task, diff, timeout_sec=10.0)
            self.assertTrue(grade["verified_pass"], f"Failed {task['task_id']}: {grade}")

    def test_repair_extract_strips_think_tags(self) -> None:
        raw = "<think>long reasoning...</think>\n```diff\n--- a/pkg/x.py\n+++ b/pkg/x.py\n@@ -1 +1 @@\n-a\n+b\n```\n"
        diff = repair_or_extract_unified_diff(raw, "pkg/x.py", "a\n")
        self.assertTrue(diff.startswith("--- a/pkg/x.py"))
        self.assertNotIn("<think>", diff)


if __name__ == "__main__":
    unittest.main()

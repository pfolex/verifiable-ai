"""Unit tests for the sandboxed autonomous self-edit proposal & PR verifier."""
import difflib
from pathlib import Path
import subprocess
import tempfile
import unittest

from aix_zero.autonomous_self_edit import (
    auto_apply_safe_perf_patches,
    benchmark_and_teach_self,
    benchmark_self_improve_gain,
    estimate_curriculum_efficiency,
    generate_self_improve_curriculum_from_audit,
    load_backlog_1000,
    mark_backlog_1000_done,
    self_improve_ci_audit,
    explain_self_improvement_plan,
    generate_codebase_recommendations,
    propose_and_apply_verified_perf_batch,
    propose_and_verify_self_edit,
    propose_benchmark_gated_self_edit,
    propose_perf_patch_from_findings,
    prune_old_proposals,
    record_self_improve_history,
    run_autonomous_self_improve_cycle,
    run_full_self_improve_pipeline,
    summarize_self_improve_history,
    synthesize_self_edit_diff,
)


class AutonomousSelfEditTests(unittest.TestCase):
    def _init_temp_repo(self, root: Path) -> None:
        subprocess.check_call(["git", "init", str(root)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(root), "config", "user.email", "test@example.com"])
        subprocess.check_call(["git", "-C", str(root), "config", "user.name", "AIX Test"])
        (root / "pkg").mkdir(parents=True, exist_ok=True)
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "pkg" / "calc.py").write_text("def double(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
        (root / "pkg" / "test_calc.py").write_text(
            "import unittest\n"
            "from pkg.calc import double\n\n"
            "class CalcTests(unittest.TestCase):\n"
            "    def test_double(self):\n"
            "        self.assertEqual(double(3), 6)\n",
            encoding="utf-8",
        )
        subprocess.check_call(["git", "-C", str(root), "add", "."])
        subprocess.check_call(["git", "-C", str(root), "commit", "-m", "initial"], stdout=subprocess.DEVNULL)

    def test_rejects_forbidden_policy_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._init_temp_repo(root)
            res = propose_and_verify_self_edit(
                root,
                diff_text="--- a/aix_zero/candidate_policy.py\n+++ b/aix_zero/candidate_policy.py\n@@ -1 +1 @@\n-a\n+b\n",
                title="forbidden edit",
                rationale="should be blocked",
                allowed_target_files=["aix_zero/candidate_policy.py"],
                test_modules=[],
                state_dir=root / "state",
            )
            self.assertFalse(res["accepted"])
            self.assertIn("forbidden_target_file", res["reason"])

    def test_accepts_verified_patch_in_isolated_worktree_without_mutating_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._init_temp_repo(root)
            old_src = "def double(x: int) -> int:\n    return x + 1\n"
            new_src = "def double(x: int) -> int:\n    return x * 2\n"
            diff = "".join(
                difflib.unified_diff(
                    old_src.splitlines(keepends=True),
                    new_src.splitlines(keepends=True),
                    fromfile="a/pkg/calc.py",
                    tofile="b/pkg/calc.py",
                )
            )
            res = propose_and_verify_self_edit(
                root,
                diff_text=diff,
                title="fix double implementation",
                rationale="replace x + 1 with x * 2",
                allowed_target_files=["pkg/calc.py"],
                test_modules=["pkg/test_calc.py"],
                state_dir=root / "state",
            )
            self.assertTrue(res["accepted"])
            self.assertTrue(res["tests_passed"])
            # Live repo remains untouched until PR review
            self.assertEqual((root / "pkg" / "calc.py").read_text(encoding="utf-8"), old_src)
            self.assertTrue(Path(res["patch_artifact"]).exists())

    def test_benchmark_gated_self_edit_enforces_measurable_gain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._init_temp_repo(root)
            old_src = "def double(x: int) -> int:\n    return x + 1\n"
            new_src = "def double(x: int) -> int:\n    return x * 2\n"
            diff = "".join(
                difflib.unified_diff(
                    old_src.splitlines(keepends=True),
                    new_src.splitlines(keepends=True),
                    fromfile="a/pkg/calc.py",
                    tofile="b/pkg/calc.py",
                )
            )
            bench = lambda wt: 10.0 if "* 2" in (wt / "pkg" / "calc.py").read_text(encoding="utf-8") else 20.0
            res_ok = propose_benchmark_gated_self_edit(
                root,
                diff_text=diff,
                title="speed up double",
                rationale="50% lower cost",
                allowed_target_files=["pkg/calc.py"],
                test_modules=["pkg/test_calc.py"],
                benchmark_fn=bench,
                higher_is_better=False,
                min_rel_improvement=0.25,
                state_dir=root / "state",
            )
            self.assertTrue(res_ok["accepted"])
            self.assertTrue(res_ok["benchmark_improved"])
            self.assertEqual(res_ok["relative_improvement"], 0.5)
            diff2 = synthesize_self_edit_diff("pkg/calc.py", old_src, new_src)
            self.assertEqual(diff2, diff)
            self.assertEqual(prune_old_proposals(root / "state", keep_last=10), 0)
            from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
            from aix_zero.expertise_atlas import build_expertise_atlas_rows
            m_si = AIXZeroModel(AIXZeroConfig(vocab_size=160, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=128))
            tok_si = AIXSubwordTokenizer.train_from_texts(["m=2; a=3 <think>2*3=6</think><ans>6</ans>"], target_vocab_size=160)
            cyc = run_autonomous_self_improve_cycle(m_si, tok_si, {"per_discipline": {"physics_engineering": {"accuracy": 0.0, "total": 2}}}, state_dir=root / "state", top_k_weak=1, distill_steps=1)
            self.assertEqual(cyc["weakest_disciplines"], ["physics_engineering"])
            repo_real = Path(__file__).resolve().parents[1]
            rec_rep = generate_codebase_recommendations(repo_real, db_path=Path(tmp) / "rec.sqlite3", top_k=3)
            self.assertGreater(rec_rep["indexed"]["files_indexed"], 10)
            self.assertGreaterEqual(len(rec_rep["recommendations"]), 1)
            (root / "pkg" / "fast.py").write_text("@torch.no_grad()\ndef fn():\n    return 1\n", encoding="utf-8")
            subprocess.check_call(["git", "-C", str(root), "add", "pkg/fast.py"])
            subprocess.check_call(["git", "-C", str(root), "commit", "-m", "add fast"], stdout=subprocess.DEVNULL)
            auto_res = propose_perf_patch_from_findings(root, "pkg/fast.py", state_dir=root / "state")
            self.assertTrue(auto_res["accepted"])
            self.assertTrue(auto_res["changed"])
            batch_res = propose_and_apply_verified_perf_batch(root, ["pkg/fast.py"], state_dir=root / "state")
            self.assertEqual(batch_res["accepted"], 1)
            plan_rep = explain_self_improvement_plan(repo_real, db_path=Path(tmp) / "plan.sqlite3", top_k=3)
            self.assertGreaterEqual(plan_rep["total_steps"], 1)
            full_rep = run_full_self_improve_pipeline(repo_real, m_si, tok_si, {"per_discipline": {"physics_engineering": {"accuracy": 0.0, "total": 2}}}, state_dir=root / "state", db_path=Path(tmp) / "full.sqlite3")
            self.assertGreaterEqual(full_rep["plan_steps"], 1)
            dry_rep = auto_apply_safe_perf_patches(repo_real, max_files=1, state_dir=root / "state")
            self.assertEqual(dry_rep["batch"]["checked"], 1)
            record_self_improve_history(root / "state", {"cycle": 1, "wall_sec": 42.0})
            self.assertEqual(summarize_self_improve_history(root / "state")["cycles"], 1)
            gain_rep = benchmark_self_improve_gain(m_si, tok_si, build_expertise_atlas_rows("heldout_eval", count=2, seed=8888), steps=1)
            self.assertIn("accuracy_delta", gain_rep)
            ci_audit = self_improve_ci_audit(repo_real)
            self.assertGreater(ci_audit["files_scanned"], 10)
            self.assertIn("slowest_ci_suites", ci_audit)
            self.assertIn("loop_regex_findings", ci_audit)
            self.assertIn("unbatched_eval_findings", ci_audit)
            self.assertIn("redundant_contiguous_findings", ci_audit)
            teach_cur = generate_self_improve_curriculum_from_audit(repo_real)
            self.assertGreaterEqual(teach_cur["curriculum_count"], 4)
            ranked_cur = estimate_curriculum_efficiency(teach_cur["curriculum"])
            self.assertGreaterEqual(len(ranked_cur), 4)
            auto_t = benchmark_and_teach_self(repo_real, m_si, tok_si, build_expertise_atlas_rows("heldout_eval", count=2, seed=8888), steps=1)
            self.assertIn("accuracy_delta", auto_t)
            bl = load_backlog_1000(repo_real, limit=5)
            self.assertEqual(bl["total"], 1000)
            self.assertEqual(len(bl["items"]), 5)
            self.assertEqual(mark_backlog_1000_done([], repo_real)["updated"], 0)


if __name__ == "__main__":
    unittest.main()

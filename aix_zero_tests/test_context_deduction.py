"""Unit tests for Context-Grounded Deduction Curriculum & Study (#532)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from aix_zero.context_deduction_curriculum import (
    build_context_deduction_rows,
    run_context_deduction_study,
)


class ContextDeductionTests(unittest.TestCase):
    def test_disjoint_splits_and_context_format(self) -> None:
        tr = build_context_deduction_rows("train", count=16, seed=42)
        ev = build_context_deduction_rows("heldout_eval", count=16, seed=9999)
        self.assertEqual(len(tr), 16)
        self.assertEqual(len(ev), 16)
        self.assertTrue(all("[SME_SHARD_CONTEXT]" in r["prompt"] for r in tr + ev))
        self.assertTrue(set(r["prompt"] for r in tr).isdisjoint(set(r["prompt"] for r in ev)))

    def test_context_deduction_study_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_context_deduction_study(
                output_dir=Path(tmp),
                tier="8m",
                steps=4,
                train_count=16,
                eval_count=4,
            )
            self.assertEqual(rep["steps"], 4)
            self.assertLess(rep["final_loss"], rep["initial_loss"])
            self.assertEqual(rep["eval_after"]["total"], 4)
            self.assertIn("eval_after_alu", rep)
            self.assertTrue(Path(rep["checkpoint_path"]).is_file())

    def test_verified_memory_writeback_534(self) -> None:
        from aix_zero.sme_shard_retriever import SMEShardRetriever

        with tempfile.TemporaryDirectory() as tmp:
            ret = SMEShardRetriever(Path(tmp) / "mem.sqlite3")
            rec_id = ret.record_verified_memory(
                "What is the optimal token ratio for Chinchilla?",
                "C=6*N*D",
                "20 tokens per parameter",
            )
            self.assertTrue(rec_id.startswith("mem:"))
            hits = ret.query("Chinchilla token ratio", top_k=1, shard_filter="VERIFIED_MEMORY")
            self.assertEqual(len(hits), 1)
            self.assertIn("20 tokens per parameter", hits[0]["body"])

    def test_context_deduction_rlvr_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_context_deduction_study(
                output_dir=Path(tmp),
                tier="8m",
                steps=2,
                rlvr_steps=2,
                batch_size=4,
                train_count=12,
                eval_count=4,
                seed=7,
            )
            self.assertEqual(rep["rlvr"]["rlvr_steps"], 2)
            self.assertIn("mean_reward", rep["rlvr"])


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

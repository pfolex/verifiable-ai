"""Unit tests for Compute-Matched Architecture Comparison (`#449`) and Weakness Register (`#450`)."""
from pathlib import Path
import tempfile
import unittest

from aix_zero.architecture_comparison import run_preregistered_architecture_comparison
from aix_zero.weakness_investigations import export_weakness_register


class ResearchStudiesTests(unittest.TestCase):
    def test_preregistered_architecture_comparison_records_compute_and_negative_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_preregistered_architecture_comparison(
                Path(tmp),
                seeds=(11, 22),
                steps=2,
                lr=3e-3,
                d_model=64,
            )
            self.assertIn("preregistration", rep)
            self.assertIn("moe_reasoning", rep["arms"])
            self.assertIn("dense_transformer", rep["arms"])
            for arm in rep["arms"].values():
                self.assertGreater(arm["total_estimated_flops"], 0.0)
                self.assertGreater(arm["peak_rss_mb"], 0.0)
                self.assertEqual(len(arm["seed_runs"]), 2)
                self.assertIn("development_wilson_95_ci", arm)

    def test_weakness_evidence_register_exports_classified_investigations(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "register.json"
            reg = export_weakness_register(out)
            self.assertTrue(out.exists())
            self.assertGreaterEqual(reg["investigation_count"], 2)
            classifications = {row["classification"] for row in reg["investigations"]}
            self.assertIn("architecture_tradeoff", classifications)
            self.assertIn("implementation_defect", classifications)


if __name__ == "__main__":
    unittest.main()

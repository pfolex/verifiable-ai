"""Unit tests for Reproducible Random-Initialized Reasoning Baseline (`#448`)."""
from pathlib import Path
import tempfile
import unittest

from aix_zero.random_init_baseline import run_random_init_baseline


class RandomInitBaselineTests(unittest.TestCase):
    def test_random_init_save_resume_matches_uninterrupted_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            uninterrupted = run_random_init_baseline(
                tdir / "uninterrupted",
                steps=8,
                lr=3e-3,
                seed=1234,
                d_model=64,
                d_ff=128,
                save_resume_at_step=None,
            )
            resumed = run_random_init_baseline(
                tdir / "resumed",
                steps=8,
                lr=3e-3,
                seed=1234,
                d_model=64,
                d_ff=128,
                save_resume_at_step=4,
            )
            self.assertEqual(uninterrupted["initialized_from"], "random_init_zero_pretrained")
            self.assertLess(uninterrupted["final_train_loss"], uninterrupted["initial_train_loss"])
            self.assertAlmostEqual(
                uninterrupted["final_train_loss"],
                resumed["final_train_loss"],
                places=5,
            )
            self.assertEqual(
                uninterrupted["final_model_sha256"],
                resumed["final_model_sha256"],
            )


if __name__ == "__main__":
    unittest.main()

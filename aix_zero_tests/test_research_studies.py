import tempfile
import unittest
from pathlib import Path

from aix_zero.coding_three_arm_study import run_coding_three_arm_study
from aix_zero.learning_reproduction_study import run_preregistered_learning_study
from aix_zero.scaled_pretraining import run_scaled_30m_pretraining


REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"


class ResearchStudiesTests(unittest.TestCase):
    def test_controlled_validation_and_compute_telemetry_510(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_scaled_30m_pretraining(
                Path(tmp),
                steps=2,
                batch_limit=8,
                micro_batch_size=4,
                tier="8m",
                tokenizer_mode="bpe",
                include_subject_packs=False,
                include_hf_train_splits=False,
                resume_if_exists=False,
            )
            self.assertIsNotNone(rep["fixed_val_loss_before"])
            self.assertIsNotNone(rep["fixed_val_loss_after"])
            self.assertGreater(rep["estimated_flops_6nt"], 0)
            self.assertGreater(rep["throughput_tokens_per_sec"], 0)
            self.assertGreater(rep["peak_rss_mb"], 0)

    def test_preregistered_learning_study_508(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_preregistered_learning_study(
                checkpoint_path=CKPT,
                output_dir=Path(tmp),
                seeds=(42, 101, 2026),
                steps=2,
            )
            self.assertEqual(len(rep["seed_runs"]), 3)
            self.assertIn(rep["summary"]["decision"], ("IMPROVED_REPRODUCIBLE", "NO_SIGNIFICANT_GAIN"))
            self.assertTrue((Path(tmp) / "learning_reproduction_report.json").is_file())

    def test_coding_three_arm_study_509(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_coding_three_arm_study(
                checkpoint_path=CKPT,
                repo_root=REPO_ROOT,
                output_dir=Path(tmp),
                train_steps=2,
            )
            self.assertEqual(rep["arms"]["base_model"]["verified"], 0)
            self.assertEqual(rep["arms"]["untrained_aix_agent"]["verified"], 6)
            self.assertEqual(rep["arms"]["trained_aix_agent"]["verified"], 6)
            self.assertTrue((Path(tmp) / "coding_three_arm_study_report.json").is_file())


if __name__ == "__main__":
    unittest.main()

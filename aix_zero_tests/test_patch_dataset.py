import tempfile
import unittest
from pathlib import Path

from aix_zero.patch_dataset import audit_and_export_patch_dataset


class PatchDatasetTests(unittest.TestCase):
    def test_licensed_patch_dataset_splits_and_pass_fail_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = audit_and_export_patch_dataset(Path(tmp), verify_samples=True)
            self.assertEqual(manifest["total_tasks"], 4)
            self.assertEqual(manifest["train_val_count"], 2)
            self.assertEqual(manifest["final_eval_count"], 2)
            self.assertEqual(manifest["semantic_duplicates"], 0)
            self.assertTrue(manifest["sample_verification"]["passing_verified"])
            self.assertFalse(manifest["sample_verification"]["failing_verified"])


if __name__ == "__main__":
    unittest.main()

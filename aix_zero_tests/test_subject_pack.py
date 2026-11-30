import copy
import tempfile
import unittest
from pathlib import Path

from aix_zero.subject_pack import (
    build_python_fundamentals_sample_pack,
    export_subject_pack,
    validate_subject_pack,
)


class SubjectPackTests(unittest.TestCase):
    def test_valid_sample_pack_export_and_no_automatic_sme(self) -> None:
        pack = build_python_fundamentals_sample_pack()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = export_subject_pack(pack, Path(tmp))
            self.assertEqual(manifest["subject_id"], "PYTHON_FUNDAMENTALS_SAMPLE")
            self.assertFalse(manifest["learned_weights_included"])
            self.assertFalse(manifest["grants_automatic_sme_certification"])
            self.assertEqual(manifest["example_counts"], {"train": 1, "development": 1, "reserved_final": 1})
            self.assertTrue((Path(tmp) / "DATASET_CARD.md").is_file())
            self.assertTrue((Path(tmp) / "reserved_final.jsonl").is_file())

    def test_rejects_unknown_provenance_conflicting_answers_and_split_leakage(self) -> None:
        base = build_python_fundamentals_sample_pack()

        bad_prov = copy.deepcopy(base)
        bad_prov["examples"][0]["provenance_source"] = "unknown"
        with self.assertRaises(ValueError):
            validate_subject_pack(bad_prov)

        bad_conflict = copy.deepcopy(base)
        bad_conflict["examples"].append({
            **bad_conflict["examples"][0],
            "example_id": "py_idx_conflict",
            "target": "999",
        })
        with self.assertRaises(ValueError):
            validate_subject_pack(bad_conflict)

        bad_leak = copy.deepcopy(base)
        bad_leak["examples"][2]["task_family"] = "list_indexing"
        with self.assertRaises(ValueError):
            validate_subject_pack(bad_leak)


if __name__ == "__main__":
    unittest.main()

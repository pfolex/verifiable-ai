import tempfile
import unittest
from pathlib import Path

from aix_zero.pack_selector import select_and_execute_with_pack
from aix_zero.reviewed_subject_packs import export_three_reviewed_packs, reproduce_pack_training_run
from aix_zero.skill_registry import CanonicalSkillRegistry


class ReviewedPacksAndSelectorTests(unittest.TestCase):
    def test_three_reviewed_packs_export_reproduction_and_selector_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests = export_three_reviewed_packs(root / "packs")
            self.assertEqual(set(manifests.keys()), {"PYTHON_FUNDAMENTALS", "LINEAR_ALGEBRA", "ML_OPTIMIZATION"})
            for sid, m in manifests.items():
                self.assertEqual(m["example_counts"], {"train": 4, "development": 2, "reserved_final": 2})
                self.assertFalse(m["grants_automatic_sme_certification"])

            ckpt = Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors")
            rep = reproduce_pack_training_run(root / "packs" / "python_fundamentals", ckpt, root / "repro", steps=3, lr=2e-3)
            self.assertEqual(rep["subject_id"], "PYTHON_FUNDAMENTALS")
            self.assertEqual(rep["examples_used"], 4)
            self.assertGreater(rep["tokens_used"], 0)
            self.assertFalse(rep["establishes_general_expertise"])

            reg = CanonicalSkillRegistry()
            for sid in ("PYTHON_FUNDAMENTALS", "LINEAR_ALGEBRA", "ML_OPTIMIZATION"):
                reg.register_skill(
                    skill_id=sid,
                    title=sid,
                    domain="core",
                    definition=sid,
                    task_family="pack",
                    validator_id="deterministic",
                    evaluation_protocol="exact_match",
                )

            ret = select_and_execute_with_pack(
                task_query="How does Python indexing and slicing work?",
                target_skill_id="PYTHON_FUNDAMENTALS",
                pack_dir=root / "packs" / "python_fundamentals",
                mode="retrieval",
                registry=reg,
            )
            self.assertEqual(ret["status"], "RETRIEVAL_CITED")
            self.assertTrue(len(ret["citations"]) >= 1)
            self.assertFalse(ret["grants_expertise"])

            adp = select_and_execute_with_pack(
                task_query="Train on linear algebra",
                target_skill_id="LINEAR_ALGEBRA",
                pack_dir=root / "packs" / "linear_algebra",
                mode="adaptation",
                registry=reg,
            )
            self.assertEqual(adp["status"], "ELIGIBLE_FOR_ISOLATED_ADAPTATION")
            self.assertEqual(adp["eligible_train_count"], 4)
            self.assertTrue(adp["reserved_final_excluded"])

            wrong = select_and_execute_with_pack(
                task_query="Linear algebra",
                target_skill_id="LINEAR_ALGEBRA",
                pack_dir=root / "packs" / "python_fundamentals",
                mode="retrieval",
                registry=reg,
            )
            self.assertEqual(wrong["status"], "REJECTED_WRONG_SUBJECT_PACK")

            # Corrupt train.jsonl and verify SHA-256 rejection
            (root / "packs" / "python_fundamentals" / "train.jsonl").write_text("{corrupt\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                select_and_execute_with_pack(
                    task_query="Python",
                    target_skill_id="PYTHON_FUNDAMENTALS",
                    pack_dir=root / "packs" / "python_fundamentals",
                    mode="retrieval",
                    registry=reg,
                )


if __name__ == "__main__":
    unittest.main()

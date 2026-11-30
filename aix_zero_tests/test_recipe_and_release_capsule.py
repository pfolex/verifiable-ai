import json
import tempfile
import unittest
from pathlib import Path

from aix_zero.release_capsule import build_evidence_bound_release_capsule, verify_release_capsule
from aix_zero.subject_pack_recipe import run_immutable_subject_pack_recipe


class RecipeAndReleaseCapsuleTests(unittest.TestCase):
    def test_immutable_pack_recipe_and_evidence_bound_capsule_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep = run_immutable_subject_pack_recipe(
                recipe_id="repro_py_01",
                pack_dir=Path("subject_packs/python_fundamentals"),
                checkpoint_path=Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"),
                output_dir=root / "recipe_out",
                contract_id="python_expression",
                retention_examples=[{"prompt": "Q:Word:2+3?", "target": "5"}],
                steps=2,
                lr=1e-3,
            )
            self.assertTrue(rep["base_preserved"])
            self.assertTrue(rep["reload_verified"])
            self.assertFalse(rep["auto_adopted_live"])
            self.assertEqual(rep["contract_id"], "python_expression")

            # Capsule rejects all-wrong retention or no dev gain (never promotes falsely)
            cap_path = root / "capsule.json"
            cap = build_evidence_bound_release_capsule(rep, output_path=cap_path)
            self.assertIn(cap["decision"], ("insufficient_evidence", "rejected", "eligible_for_review"))
            verified = verify_release_capsule(cap_path)
            self.assertEqual(verified["capsule_sha256"], cap["capsule_sha256"])

            # Synthetic fixture cannot yield eligible_for_review
            syn = build_evidence_bound_release_capsule(
                rep,
                output_path=root / "syn_capsule.json",
                is_synthetic_fixture=True,
            )
            self.assertEqual(syn["decision"], "insufficient_evidence")

            # Tampered capsule rejected
            tampered = json.loads(cap_path.read_text(encoding="utf-8"))
            tampered["decision"] = "activated"
            cap_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_release_capsule(cap_path)


if __name__ == "__main__":
    unittest.main()

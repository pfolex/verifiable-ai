import tempfile
import unittest
from pathlib import Path

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.release_capsule import build_evidence_bound_release_capsule
from aix_zero.routed_specialist_training import compute_model_state_sha256


class LiveCycleCapsuleIntegrityTests(unittest.TestCase):
    def test_compute_model_state_sha256_accepts_model_and_state_dict_and_detects_weight_change(self) -> None:
        m = AIXZeroModel(AIXZeroConfig(vocab_size=64, d_model=32, n_heads=2, n_kv_heads=1, d_ff=64, max_seq_len=32))
        d_mod = compute_model_state_sha256(m)
        d_sd = compute_model_state_sha256(m.state_dict())
        self.assertEqual(d_mod, d_sd)
        import torch
        with torch.no_grad():
            next(m.parameters()).add_(0.01)
        self.assertNotEqual(compute_model_state_sha256(m), d_mod)
    def _base_report(self) -> dict:
        return {
            "recipe_id": "test_cycle_1",
            "subject_id": "PYTHON_FUNDAMENTALS",
            "contract_id": "rational_exact",
            "scorer_id": "score_rational_exact",
            "pack_manifest_sha256": None,
            "curriculum_sha256": "abc123",
            "base_state_sha256": "base_sha_1",
            "candidate_state_sha256": "cand_sha_2",
            "base_preserved": True,
            "reload_verified": True,
            "paired_baseline_measured": True,
            "assistance_mode": "neural_only",
            "tokens_used": 512,
            "elapsed_seconds": 1.25,
            "baseline_dev": {"correct": 1, "total": 4},
            "candidate_dev": {"correct": 3, "total": 4},
            "baseline_retention": {"correct": 2, "total": 4},
            "candidate_retention": {"correct": 2, "total": 4},
        }

    def test_rejects_fabricated_zero_baseline_identical_state_missing_reload_and_all_wrong_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Valid paired evidence -> eligible_for_review
            ok_cap = build_evidence_bound_release_capsule(self._base_report(), output_path=root / "ok.json")
            self.assertEqual(ok_cap["decision"], "eligible_for_review")
            self.assertEqual(ok_cap["identities"]["curriculum_sha256"], "abc123")
            self.assertIsNone(ok_cap["identities"]["pack_manifest_sha256"])

            # 2. Unmeasured paired baseline -> insufficient_evidence
            no_base = self._base_report()
            no_base["paired_baseline_measured"] = False
            self.assertEqual(
                build_evidence_bound_release_capsule(no_base, output_path=root / "nobase.json")["decision"],
                "insufficient_evidence",
            )

            # 3. Identical base & candidate state claiming gain -> insufficient_evidence
            same_state = self._base_report()
            same_state["candidate_state_sha256"] = same_state["base_state_sha256"]
            self.assertEqual(
                build_evidence_bound_release_capsule(same_state, output_path=root / "same.json")["decision"],
                "insufficient_evidence",
            )

            # 4. Missing reload -> failed
            no_reload = self._base_report()
            no_reload["reload_verified"] = False
            self.assertEqual(
                build_evidence_bound_release_capsule(no_reload, output_path=root / "noreload.json")["decision"],
                "failed",
            )

            # 5. All-wrong retention -> insufficient_evidence
            zero_ret = self._base_report()
            zero_ret["baseline_retention"] = {"correct": 0, "total": 4}
            zero_ret["candidate_retention"] = {"correct": 0, "total": 4}
            self.assertEqual(
                build_evidence_bound_release_capsule(zero_ret, output_path=root / "zeroret.json")["decision"],
                "insufficient_evidence",
            )


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from aix_zero.meta_ai_autopilot import AutonomousSelfImprovementController
from aix_zero.release_capsule import build_evidence_bound_release_capsule, verify_release_capsule
from aix_zero.subject_pack_recipe import run_immutable_subject_pack_recipe


class LiveAcceptanceCycleTests(unittest.TestCase):
    def test_bounded_pack_recipe_capsule_and_kill_switch_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Verify stop/kill-switch prevents partial cycle from overwriting champion
            ctrl = AutonomousSelfImprovementController(root / "state")
            ctrl.request_stop(reason="TEST_MID_CYCLE_STOP")
            halted = ctrl.run_single_self_improvement_cycle()
            self.assertFalse(halted["executed"])
            self.assertTrue(halted["halted_by_kill_switch"])
            self.assertEqual(halted["daemon_state"], "STOPPED")

            # 2. Clear stop sentinel -> controller recovers cleanly
            ctrl.clear_stop_sentinel()
            self.assertFalse(ctrl.should_stop())

            # 3. Run bounded immutable subject-pack recipe + evidence-bound release capsule
            rep = run_immutable_subject_pack_recipe(
                recipe_id="live_accept_py_01",
                pack_dir=Path("subject_packs/python_fundamentals"),
                checkpoint_path=Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"),
                output_dir=root / "accept_out",
                contract_id="python_expression",
                retention_examples=[{"prompt": "Q:Word:2+3?", "target": "5"}],
                steps=2,
                lr=1e-3,
            )
            self.assertTrue(rep["base_preserved"])
            self.assertTrue(rep["reload_verified"])
            self.assertFalse(rep["auto_adopted_live"])

            cap = build_evidence_bound_release_capsule(rep, output_path=root / "accept_out" / "capsule.json")
            verified = verify_release_capsule(root / "accept_out" / "capsule.json")
            self.assertEqual(verified["capsule_sha256"], cap["capsule_sha256"])
            self.assertIn(cap["decision"], ("insufficient_evidence", "rejected", "eligible_for_review"))


if __name__ == "__main__":
    unittest.main()

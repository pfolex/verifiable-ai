"""Unit tests for Cross-Domain Task Contracts, Abstention & Verified Deliverables (`#455`)."""
from pathlib import Path
import tempfile
import unittest

from aix_zero.cross_domain_deliverables import route_and_deliver_user_task
from aix_zero.skill_registry import CanonicalSkillRegistry


class CrossDomainDeliverablesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = CanonicalSkillRegistry()

    def test_unsupported_task_and_low_confidence_abstain(self):
        with tempfile.TemporaryDirectory() as tmp:
            unsup = route_and_deliver_user_task(
                task_type="medical_diagnosis",
                user_input="diagnose rash",
                registry=self.reg,
                output_dir=Path(tmp),
            )
            self.assertEqual(unsup["status"], "ESCALATE_UNSUPPORTED_TASK")
            self.assertFalse(unsup["deliverable_verified"])

            low_c = route_and_deliver_user_task(
                task_type="quantitative_analysis",
                user_input="Q:MetaScale:C=144;N=4->D_opt?",
                registry=self.reg,
                output_dir=Path(tmp),
                declared_confidence=0.2,
                confidence_threshold=0.6,
            )
            self.assertEqual(low_c["status"], "ABSTAIN_LOW_CONFIDENCE")
            self.assertFalse(low_c["deliverable_verified"])

    def test_broken_tool_bad_calc_bad_citation_and_verified_deliverables(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. Broken tool fails closed
            broken = route_and_deliver_user_task(
                task_type="quantitative_analysis",
                user_input="Q:MetaScale:C=144;N=4->D_opt?",
                registry=self.reg,
                output_dir=tdir,
                tool_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("tool crashed")),
            )
            self.assertEqual(broken["status"], "FAILED_TOOL_OR_VERIFIER_ERROR")
            self.assertFalse(broken["deliverable_verified"])

            # 2. Wrong calculation rejected by verifier
            bad_calc = route_and_deliver_user_task(
                task_type="quantitative_analysis",
                user_input="Q:MetaScale:C=144;N=4->D_opt?",
                registry=self.reg,
                output_dir=tdir,
                tool_fn=lambda _p: "<think>wrong</think><ans>999</ans>",
            )
            self.assertEqual(bad_calc["status"], "REJECTED_VERIFICATION_FAILED")
            self.assertFalse(bad_calc["deliverable_verified"])

            # 3. Fabricated citation rejected
            bad_cite = route_and_deliver_user_task(
                task_type="source_grounded_research",
                user_input="summarize",
                registry=self.reg,
                output_dir=tdir,
                sources=[{"source_id": "SRC_1", "excerpt": "Verified fact."}],
                tool_fn=lambda _p: "[FAKE_SRC] Hallucinated claim.",
            )
            self.assertEqual(bad_cite["status"], "REJECTED_VERIFICATION_FAILED")
            self.assertFalse(bad_cite["deliverable_verified"])

            # 4. Verified quantitative & source-grounded deliverables succeed
            ok_quant = route_and_deliver_user_task(
                task_type="quantitative_analysis",
                user_input="Q:MetaScale:C=144;N=4->D_opt?",
                registry=self.reg,
                output_dir=tdir,
            )
            self.assertEqual(ok_quant["status"], "DELIVERED_VERIFIED")
            self.assertTrue(ok_quant["deliverable_verified"])
            self.assertTrue(Path(ok_quant["deliverable_path"]).exists())

            ok_res = route_and_deliver_user_task(
                task_type="source_grounded_research",
                user_input="summarize",
                registry=self.reg,
                output_dir=tdir,
                sources=[{"source_id": "SRC_1", "excerpt": "Verified fact."}],
            )
            self.assertEqual(ok_res["status"], "DELIVERED_VERIFIED")
            self.assertTrue(ok_res["deliverable_verified"])


if __name__ == "__main__":
    unittest.main()

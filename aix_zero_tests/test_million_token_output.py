import tempfile
import unittest
from pathlib import Path

from aix_zero.million_token_output import MillionTokenArtifactGenerator


class MillionTokenOutputTests(unittest.TestCase):
    def test_resumable_generation_duplicate_xref_budget_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gen = MillionTokenArtifactGenerator(root / "art", per_call_native_output_cap=256, native_model_context_tokens=112)
            plan = [
                {"section_id": "sec_1", "requires": []},
                {"section_id": "sec_2", "requires": ["sec_1"]},
                {"section_id": "sec_3", "requires": ["sec_2"]},
            ]
            # Pause after 1 section, then resume cleanly
            st1 = gen.run(plan, lambda s: f"Verified content for {s['section_id']}.", cancel_after_sections=1)
            self.assertEqual(st1["status"], "PAUSED_RESUMABLE")
            self.assertEqual(st1["completed_sections"], ["sec_1"])

            st2 = gen.run(plan, lambda s: f"Verified content for {s['section_id']}.")
            self.assertEqual(st2["status"], "COMPLETED_VERIFIED")
            self.assertEqual(st2["completed_sections"], ["sec_1", "sec_2", "sec_3"])
            self.assertGreater(st2["final_artifact_tokens"], st2["cumulative_generated_tokens"])

            # Duplicate section rejected
            dup_gen = MillionTokenArtifactGenerator(root / "dup")
            with self.assertRaises(ValueError):
                dup_gen.run(plan, lambda _s: "Exact same repeated paragraph.")

            # Broken cross-reference rejected
            xref_gen = MillionTokenArtifactGenerator(root / "xref")
            with self.assertRaises(ValueError):
                xref_gen.run([{"section_id": "s1", "requires": ["missing_sec"]}], lambda s: s["section_id"])

            # Budget exhaustion stops cleanly
            bud_gen = MillionTokenArtifactGenerator(root / "budget")
            st_b = bud_gen.run(plan, lambda s: f"{s['section_id']} " + "word " * 20, max_total_tokens=25)
            self.assertEqual(st_b["status"], "STOPPED_BUDGET_EXHAUSTED")

            # No overwrite of un-tracked user file
            user_dir = root / "user_existing"
            user_dir.mkdir()
            (user_dir / "artifact.md").write_text("User hand-edited content", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                MillionTokenArtifactGenerator(user_dir).run(plan, lambda s: s["section_id"])


if __name__ == "__main__":
    unittest.main()

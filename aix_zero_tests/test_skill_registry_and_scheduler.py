"""Unit tests for Canonical Skill Registry (`#453`) and Mixed-Skill Scheduler (`#454`)."""
from pathlib import Path
import time
import unittest

from aix_zero.meta_ai_autopilot import DEFAULT_STATE_DIR
from aix_zero.mixed_skill_scheduler import MixedSkillCurriculumScheduler
from aix_zero.skill_registry import (
    CanonicalSkillRegistry,
    migrate_discovered_registry_to_canonical,
)


class SkillRegistryAndSchedulerTests(unittest.TestCase):
    def test_rejects_prerequisite_cycles_duplicate_ids_and_separates_proficiency(self):
        reg = CanonicalSkillRegistry(min_proficiency_samples=8, min_proficiency_accuracy=0.75)
        reg.register_skill(
            skill_id="SKILL_A",
            title="Skill A",
            domain="math",
            definition="Base arithmetic",
            task_family="arith",
            validator_id="v1",
            evaluation_protocol="heldout",
            aliases=["SKILL_A_V2"],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate skill_id"):
            reg.register_skill(
                skill_id="SKILL_A",
                title="Dup",
                domain="math",
                definition="Dup",
                task_family="arith",
                validator_id="v1",
                evaluation_protocol="heldout",
            )
        reg.register_skill(
            skill_id="SKILL_B",
            title="Skill B",
            domain="math",
            definition="Derived",
            task_family="alg",
            validator_id="v1",
            evaluation_protocol="heldout",
            prerequisites=["SKILL_A"],
        )
        # Adding cycle A -> B -> A must fail
        reg.skills["SKILL_A"]["prerequisites"].append("SKILL_B")
        with self.assertRaisesRegex(ValueError, "Prerequisite cycle"):
            reg._validate_prerequisite_dag()
        reg.skills["SKILL_A"]["prerequisites"].clear()

        # Synthetic fixture evidence never qualifies as proficiency
        reg.record_evidence(
            skill_or_alias="SKILL_A_V2",
            model_sha256="m1",
            tokenizer_sha256="t1",
            cartridge_sha256="c1",
            execution_mode="neural_only",
            dataset_revision="rev1",
            sample_count=10,
            correct_count=10,
            is_synthetic_fixture=True,
        )
        self.assertEqual(reg.summary()["proficiency_qualified_count"], 0)

        # Genuine neural_only evaluation with >=8 samples and >=0.75 accuracy qualifies
        reg.record_evidence(
            skill_or_alias="SKILL_A",
            model_sha256="m1",
            tokenizer_sha256="t1",
            cartridge_sha256="c1",
            execution_mode="neural_only",
            dataset_revision="rev2",
            sample_count=8,
            correct_count=7,
            is_synthetic_fixture=False,
        )
        self.assertEqual(reg.summary()["proficiency_qualified_count"], 1)

    def test_1000_skill_registry_and_mixed_scheduler_scalability_and_alias_dedup(self):
        t0 = time.perf_counter()
        reg = CanonicalSkillRegistry()
        examples_by_skill = {}
        for i in range(1000):
            sid = f"SYNTH_SKILL_{i:04d}"
            reg.register_skill(
                skill_id=sid,
                title=f"Synthetic Skill {i}",
                domain="scalability_test",
                definition="Scalability probe",
                task_family=f"fam_{i % 20}",
                validator_id="exact",
                evaluation_protocol="synthetic_scalability",
                aliases=[f"{sid}_V2"],
            )
            examples_by_skill[sid] = [
                {"prompt": f"Q:{sid}:x={i}", "completion": "<ans>1</ans>", "token_count": 20}
            ]
        # Add an alias entry with duplicate prompt to ensure deduplication & normalization
        examples_by_skill["SYNTH_SKILL_0000_V2"] = [
            {"prompt": "Q:SYNTH_SKILL_0000:x=0", "completion": "<ans>1</ans>", "token_count": 20}
        ]
        sched = MixedSkillCurriculumScheduler(reg, seed=7)
        plan = sched.schedule_batch(examples_by_skill, max_examples=50, max_tokens=1000)
        self.assertEqual(reg.summary()["registered_canonical_skill_count"], 1000)
        self.assertEqual(plan["eligible_examples"], 1000)
        self.assertEqual(plan["selected_examples_count"], 50)
        self.assertLessEqual(plan["used_tokens"], 1000)
        self.assertLess(time.perf_counter() - t0, 10.0)

    def test_non_destructive_migration_of_discovered_subjects_registry(self):
        disc_path = DEFAULT_STATE_DIR / "discovered_subjects_registry.json"
        if disc_path.exists():
            summary = migrate_discovered_registry_to_canonical(disc_path)
            self.assertGreater(summary["normalized_alias_count"], 0)
            self.assertLess(summary["registered_canonical_skill_count"], 40)
            self.assertEqual(summary["proficiency_qualified_count"], 0)


if __name__ == "__main__":
    unittest.main()

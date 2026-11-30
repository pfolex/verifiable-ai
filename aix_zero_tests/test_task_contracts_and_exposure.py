import tempfile
import unittest
from pathlib import Path

from aix_zero.evaluation_exposure import (
    EvaluationExposureLedger,
    assert_worker_can_access_split,
    redact_private_confirmation_rows,
)
from aix_zero.task_contracts import score_task_completion, validate_task_contract


class TaskContractsAndExposureTests(unittest.TestCase):
    def test_task_contracts_and_mismatch_rejection(self) -> None:
        with self.assertRaises(ValueError):
            validate_task_contract("unsupported_magic_task")

        # Equivalent rational accepted, wrong numeric rejected
        self.assertTrue(score_task_completion(contract_id="rational_exact", completion="<ans>4/6</ans>", gold="2/3")["correct"])
        self.assertFalse(score_task_completion(contract_id="rational_exact", completion="<ans>1/2</ans>", gold="2/3")["correct"])

        # Multiple choice invalid option rejected
        mc_bad = score_task_completion(contract_id="multiple_choice", completion="<ans>Z</ans>", gold="A")
        self.assertFalse(mc_bad["correct"])
        self.assertIn("invalid_option", mc_bad["error"])

        # Reject applying numeric scorer to python_expression
        with self.assertRaises(ValueError):
            score_task_completion(
                contract_id="python_expression",
                completion="<ans>30</ans>",
                gold="30",
                scorer_override="score_rational_exact",
            )

        # Shared numeric answers across distinct tasks are NOT wrongly banned
        self.assertTrue(score_task_completion(contract_id="python_expression", completion="<ans>2</ans>", gold="2")["correct"])

    def test_exposure_ledger_redaction_and_worker_isolation(self) -> None:
        red = redact_private_confirmation_rows([{"example_id": "e1", "prompt": "p", "target": "secret42"}])
        self.assertNotIn("target", red[0])
        self.assertTrue(red[0]["target_redacted"])

        for w in ("candidate", "planner", "teacher", "training"):
            with self.assertRaises(PermissionError):
                assert_worker_can_access_split(w, "independent_confirmation")

        with tempfile.TemporaryDirectory() as tmp:
            ledger = EvaluationExposureLedger(Path(tmp) / "exposure.json")
            ledger.record_exposure(
                model_sha256="m1",
                task_id="t1",
                task_family="fam_a",
                split_role="development_tuning",
                source="pack",
            )
            elig = ledger.check_independent_eligibility(model_sha256="m1", task_id="t2", task_family="fam_a")
            self.assertFalse(elig["eligible_as_independent"])
            self.assertEqual(elig["reason"], "exposed_in_development_tuning")


if __name__ == "__main__":
    unittest.main()

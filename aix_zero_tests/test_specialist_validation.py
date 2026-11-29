import unittest
from unittest.mock import Mock
from aix_zero.specialist_validation import train_with_disjoint_validation


class SpecialistValidationTests(unittest.TestCase):
    def rows(self):
        return [dict(prompt=f"Q:sample {i}", gold=str(i), completion=str(i)) for i in range(100)]

    def run_split(self, rows, domain="demo"):
        trainer = Mock(return_value={"updated": True})
        report = train_with_disjoint_validation(trainer, None, None, None,
                                                train_items=rows, domain=domain, steps=2)
        return trainer, report

    def test_disjoint_and_stable_across_cycles_domains_and_order(self):
        rows = self.rows()
        a, ra = self.run_split(rows)
        b, rb = self.run_split(list(reversed(rows)), "other")
        ka, kb = a.call_args.kwargs, b.call_args.kwargs
        train = {r["prompt"] for r in ka["train_items"]}
        val = {r["prompt"] for r in ka["val_items"]}
        self.assertFalse(train & val)
        self.assertEqual(train | val, {r["prompt"] for r in rows})
        self.assertEqual(ka["train_items"], kb["train_items"])
        self.assertEqual(ka["val_items"], kb["val_items"])
        self.assertEqual(ra["split_sha256"], rb["split_sha256"])
        self.assertFalse(ra["independent_final_test"])
        self.assertEqual(ka["steps"], 2)

    def test_insufficient_data_never_calls_trainer(self):
        trainer, report = self.run_split(self.rows()[:1])
        trainer.assert_not_called()
        self.assertEqual(report["status"], "SKIPPED_INSUFFICIENT_SPLIT")

    def test_duplicate_prompt_cannot_cross_split(self):
        trainer, report = self.run_split(self.rows()*2)
        self.assertEqual(report["duplicates_removed"], 100)
        self.assertEqual(report["training_count"]+report["validation_count"], 100)

    def test_conflicting_duplicate_labels_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.run_split(rows+[dict(rows[0], gold="wrong")])

    def test_trainer_errors_propagate(self):
        trainer = Mock(side_effect=RuntimeError("failed"))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            train_with_disjoint_validation(trainer, None, None, None,
                                          train_items=self.rows(), domain="demo")

    def test_manual_validation_cannot_bypass_split(self):
        with self.assertRaises(ValueError):
            train_with_disjoint_validation(Mock(), None, None, None,
                                          train_items=self.rows(), val_items=self.rows())


if __name__ == "__main__":
    unittest.main()

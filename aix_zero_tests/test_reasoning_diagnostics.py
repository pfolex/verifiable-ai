"""Unit tests for reasoning diagnostics, char_identifiers BPE, and type-aware self-consistency (#590, #591)."""

from __future__ import annotations

import unittest

from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.context_deduction_curriculum import build_context_deduction_rows
from aix_zero.reasoning_budget import _infer_expected_answer_type, _matches_expected_type
from aix_zero.reasoning_diagnostics import (
    classify_deduction_failure,
    diagnose_deduction_report,
)


class ReasoningDiagnosticsTests(unittest.TestCase):
    def test_classify_all_failure_modes(self) -> None:
        row_lookup = {"prompt": "Q:Lookup: Value of zeta?", "gold": "34", "kind": "kind_0"}
        self.assertEqual(
            classify_deduction_failure(row_lookup, "34", "<think>zeta=34</think><ans>34</ans>"),
            "correct",
        )
        self.assertEqual(
            classify_deduction_failure(row_lookup, "35", "35"),
            "format_error",
        )
        self.assertEqual(
            classify_deduction_failure(row_lookup, "CONFLICT", "<think>x!=y</think><ans>CONFLICT</ans>"),
            "false_conflict",
        )
        self.assertEqual(
            classify_deduction_failure(
                row_lookup,
                "INSUFFICIENT_EVIDENCE",
                "<think>not_in_context</think><ans>INSUFFICIENT_EVIDENCE</ans>",
            ),
            "false_abstain",
        )
        row_arith = {"prompt": "Q:Deduce: Compute total?", "gold": "41", "kind": "kind_1"}
        self.assertEqual(
            classify_deduction_failure(row_arith, "99", "<think>14+13=99</think><ans>99</ans>"),
            "alu_arithmetic_mismatch",
        )
        self.assertEqual(
            classify_deduction_failure(row_arith, "27", "<think>14+13=27</think><ans>27</ans>"),
            "operand_or_key_copy_error",
        )
        row_policy = {"prompt": "Q:Route: Decision for zeta?", "gold": "SCALE_UP", "kind": "kind_2"}
        self.assertEqual(
            classify_deduction_failure(row_policy, "73", "<think>73>53</think><ans>73</ans>"),
            "policy_label_mismatch",
        )

    def test_diagnose_deduction_report_recommendations(self) -> None:
        rows = [
            {"prompt": "Q:Lookup: Value of zeta?", "gold": "34", "kind": "kind_0"},
            {"prompt": "Q:Lookup: Value of theta?", "gold": "CONFLICT", "kind": "kind_8"},
            {"prompt": "Q:Apply: FMT(zeta,12)=?", "gold": "[rho:zeta=12]", "kind": "kind_6"},
        ]
        comps = [
            "<think>zeta=34</think><ans>34</ans>",
            "<think>theta=10</think><ans>10</ans>",
            "<think>FMT(zeta,12)=[rho:zeat=12]</think><ans>[rho:zeat=12]</ans>",
        ]
        rep = diagnose_deduction_report(rows, comps)
        self.assertEqual(rep["total"], 3)
        self.assertEqual(rep["correct"], 1)
        self.assertEqual(rep["failure_counts"]["missed_conflict"], 1)
        self.assertEqual(rep["failure_counts"]["operand_or_key_copy_error"], 1)
        self.assertTrue(any("stratified RLVR" in r for r in rep["recommendations"]))
        self.assertTrue(any("char_identifiers" in r for r in rep["recommendations"]))

    def test_char_identifiers_keeps_unseen_keys_character_atomic(self) -> None:
        train_rows = build_context_deduction_rows("train", count=100, seed=42)
        tok = AIXSubwordTokenizer.train_from_texts(
            [r["prompt"] + " " + r["completion"] for r in train_rows],
            target_vocab_size=300,
            split_digits=True,
            char_identifiers=True,
        )
        # Held-out identifier tokens should remain 1 char per token, while structural tags stay merged
        zeta_ids = tok.encode("zeta", add_bos=False, add_eos=False)
        self.assertEqual([tok.id_to_token[i] for i in zeta_ids], ["z", "e", "t", "a"])
        self.assertIn("<think>", tok.token_to_id)
        self.assertIn("<ans>", tok.token_to_id)

    def test_answer_type_inference(self) -> None:
        self.assertEqual(_infer_expected_answer_type("Q:Route: Decision for zeta?"), "policy_label")
        self.assertTrue(_matches_expected_type("SCALE_UP", "policy_label"))
        self.assertFalse(_matches_expected_type("73", "policy_label"))
        self.assertEqual(_infer_expected_answer_type("Q:PyEval: f(10)=?"), "numeric")
        self.assertTrue(_matches_expected_type("24", "numeric"))
        self.assertFalse(_matches_expected_type("OK", "numeric"))


if __name__ == "__main__":
    unittest.main()

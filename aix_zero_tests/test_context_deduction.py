"""Unit tests for Context-Grounded Deduction Curriculum & Study (#532)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from aix_zero.context_deduction_curriculum import (
    build_context_deduction_rows,
    run_context_deduction_study,
)


class ContextDeductionTests(unittest.TestCase):
    def test_disjoint_splits_and_context_format(self) -> None:
        tr = build_context_deduction_rows("train", count=16, seed=42)
        ev = build_context_deduction_rows("heldout_eval", count=16, seed=9999)
        self.assertEqual(len(tr), 16)
        self.assertEqual(len(ev), 16)
        self.assertTrue(all("[SME_SHARD_CONTEXT]" in r["prompt"] for r in tr + ev))
        self.assertTrue(set(r["prompt"] for r in tr).isdisjoint(set(r["prompt"] for r in ev)))

    def test_context_deduction_study_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_context_deduction_study(
                output_dir=Path(tmp),
                tier="tiny",
                steps=3,
                train_count=8,
                eval_count=4,
                max_seq_len=256,
                skip_eval_before=True,
            )
            self.assertEqual(rep["steps"], 3)
            self.assertLess(rep["final_loss"], rep["initial_loss"])
            self.assertEqual(rep["eval_after"]["total"], 4)
            self.assertIn("eval_after_alu", rep)
            self.assertTrue(Path(rep["checkpoint_path"]).is_file())

    def test_verified_memory_writeback_534(self) -> None:
        from aix_zero.sme_shard_retriever import SMEShardRetriever

        with tempfile.TemporaryDirectory() as tmp:
            ret = SMEShardRetriever(Path(tmp) / "mem.sqlite3")
            rec_id = ret.record_verified_memory(
                "What is the optimal token ratio for Chinchilla?",
                "C=6*N*D",
                "20 tokens per parameter",
                verification_method="unit_test",
                source_shards=["SHARD_CHINCHILLA"],
            )
            self.assertTrue(rec_id.startswith("mem:"))
            # Deduplication: recording identical (query, answer) returns same ID without duplicating row
            dup_id = ret.record_verified_memory(
                "What is the optimal token ratio for Chinchilla?",
                "C=6*N*D",
                "20 tokens per parameter",
            )
            self.assertEqual(dup_id, rec_id)
            # Conflict superseding: recording a new verified answer supersedes old entry
            new_id = ret.record_verified_memory(
                "What is the optimal token ratio for Chinchilla?",
                "C=6*N*D (updated)",
                "20.0 tokens per param",
            )
            self.assertNotEqual(new_id, rec_id)
            hits = ret.query("Chinchilla token ratio", top_k=5, shard_filter="VERIFIED_MEMORY")
            self.assertEqual(len(hits), 1)
            self.assertIn("20.0 tokens per param", hits[0]["body"])
            self.assertIn("Provenance:", hits[0]["body"])

    def test_multihop_and_abstain_curriculum_536(self) -> None:
        import ast

        rows = build_context_deduction_rows("heldout_eval", count=20, seed=9999)
        kinds = {r["kind"] for r in rows}
        self.assertEqual(kinds, {f"kind_{i}" for i in range(10)})
        abstain_rows = [r for r in rows if r["kind"] == "kind_5"]
        self.assertTrue(all(r["gold"] == "INSUFFICIENT_EVIDENCE" for r in abstain_rows))
        hop2_rows = [r for r in rows if r["kind"] == "kind_4"]
        self.assertTrue(all("->" in r["completion"] for r in hop2_rows))
        rule_rows = [r for r in rows if r["kind"] == "kind_6"]
        self.assertTrue(all("FMT(" in r["prompt"] and r["gold"].startswith("[") for r in rule_rows))
        policy_rows = [r for r in rows if r["kind"] == "kind_7"]
        self.assertTrue(all(r["gold"] in ("ALERT", "OK") for r in policy_rows))
        conflict_rows = [r for r in rows if r["kind"] == "kind_8"]
        self.assertTrue(all(r["gold"] == "CONFLICT" for r in conflict_rows))
        pysynth_rows = [r for r in rows if r["kind"] == "kind_9"]
        self.assertTrue(all(ast.parse(r["gold"], mode="eval") is not None for r in pysynth_rows))

    def test_inflight_alu_boolean_threshold_563(self) -> None:
        from aix_zero.architecture import evaluate_inflight_subexpr

        p1 = "[SME_SHARD_CONTEXT]\n- (POLICY): if x>limit then SCALE_UP else OK\n[/SME_SHARD_CONTEXT]\n<think>72>55</think>"
        r1 = evaluate_inflight_subexpr(p1)
        self.assertIsNotNone(r1)
        self.assertEqual(r1[1], "SCALE_UP")
        self.assertTrue(r1[2])

        p2 = "[SME_SHARD_CONTEXT]\n- (POLICY): if a>lim1 and b<=lim2 then ALERT else OK\n[/SME_SHARD_CONTEXT]\n<think>35>20&12<=25</think>"
        r2 = evaluate_inflight_subexpr(p2)
        self.assertIsNotNone(r2)
        self.assertEqual(r2[1], "ALERT")
        self.assertTrue(r2[2])

    def test_context_deduction_rlvr_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = run_context_deduction_study(
                output_dir=Path(tmp),
                tier="tiny",
                steps=2,
                rlvr_steps=2,
                batch_size=4,
                train_count=8,
                eval_count=2,
                max_seq_len=256,
                seed=7,
                skip_eval_before=True,
            )
            self.assertEqual(rep["rlvr"]["rlvr_steps"], 2)
            self.assertIn("mean_reward", rep["rlvr"])
            self.assertIn("run_manifest", rep)
            self.assertIn("per_kind", rep["eval_after"])
            self.assertTrue(Path(rep["best_eval_checkpoint_path"]).exists())

            resumed = run_context_deduction_study(
                output_dir=Path(tmp),
                tier="tiny",
                steps=1,
                batch_size=4,
                grad_accum_steps=2,
                train_count=8,
                eval_count=2,
                max_seq_len=256,
                seed=7,
                resume=True,
                curriculum_schedule=True,
                use_int4_lora=True,
                activation_checkpointing=True,
                skip_eval_before=True,
            )
            self.assertEqual(resumed["resumed_from"], rep["checkpoint_path"])
            self.assertTrue(resumed["curriculum_schedule"]["enabled"])
            self.assertTrue(resumed["activation_checkpointing"])
            self.assertEqual(resumed["grad_accum_steps"], 2)
            self.assertIsNotNone(resumed["int4_lora"])

            # Verify merged int4-LoRA checkpoint is directly reloadable via resume=True (#568)
            resumed2 = run_context_deduction_study(
                output_dir=Path(tmp),
                tier="tiny",
                steps=1,
                batch_size=4,
                train_count=8,
                eval_count=2,
                max_seq_len=256,
                seed=7,
                resume=True,
                skip_eval_before=True,
            )
            self.assertEqual(resumed2["resumed_from"], resumed["checkpoint_path"])

    def test_multiseed_deduction_eval_and_max_seq_len_574_576(self) -> None:
        from aix_zero.context_deduction_curriculum import run_multiseed_deduction_eval

        with tempfile.TemporaryDirectory() as tmp:
            rep = run_multiseed_deduction_eval(
                output_dir=Path(tmp),
                seeds=(42, 7),
                tier="tiny",
                steps=1,
                batch_size=4,
                train_count=8,
                eval_count=2,
            )
            self.assertEqual(len(rep["runs"]), 2)
            self.assertIn("mean_accuracy", rep)
            self.assertIn("mean_accuracy_alu", rep)

        noisy = build_context_deduction_rows("heldout_eval", count=4, seed=9999, distractor_shards=10)
        self.assertTrue(all("NOISE_9" in r["prompt"] for r in noisy))


if __name__ == "__main__":
    unittest.main()

"""End-to-end CLI and multi-step convergence tests for reasoning & speed flags (#589-#592)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.context_deduction_curriculum import (
    build_context_deduction_rows,
    run_context_deduction_study,
)
from aix_zero.data_parallel_trainer import DataParallelCPUTrainer


class AixCtlReasoningTests(unittest.TestCase):
    def test_two_worker_dp_multi_step_loss_decreases(self) -> None:
        torch.manual_seed(11)
        cfg = AIXZeroConfig(
            vocab_size=48,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_encoder_layers=1,
            n_recurrent_steps=2,
            n_decoder_layers=1,
            max_seq_len=32,
            use_moe=True,
            n_experts=4,
            moe_top_k=2,
            use_vocab_copy_head=True,
        )
        m = AIXZeroModel(cfg)
        m.set_expert_dispatch("sparse")
        x = torch.randint(1, 48, (8, 12))
        w = torch.ones((8, 12), dtype=torch.float32)

        losses = []
        with DataParallelCPUTrainer(
            m, cfg, dispatch_mode="sparse", num_workers=2, threads_per_worker=1, lr=5e-3
        ) as dp:
            for step_i in range(5):
                rec = 1 if step_i < 2 else 2
                losses.append(dp.step([(x, x, w)], active_recurrent_steps=rec))
        self.assertLess(losses[-1], losses[0])

    def test_deduction_study_fast_flags_and_diagnose_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "study"
            rep = run_context_deduction_study(
                output_dir=out_dir,
                tier="8m",
                steps=2,
                rlvr_steps=2,
                lr=1e-3,
                batch_size=4,
                train_count=20,
                eval_count=5,
                curriculum_schedule=True,
                hard_oversample=True,
                payload_weight=2.5,
                ans_weight=3.5,
                use_vocab_copy_head=True,
                char_identifiers=True,
                dispatch_mode="sparse",
                recurrent_warmup=True,
            )
            self.assertEqual(rep["steps"], 2)
            ckpt = Path(rep["checkpoint_path"])
            tok_path = out_dir / "bpe_tokenizer.json"
            self.assertTrue(ckpt.exists())
            self.assertTrue(tok_path.exists())

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "diagnose-reasoning",
                    "--checkpoint",
                    str(ckpt),
                    "--tokenizer",
                    str(tok_path),
                    "--tier",
                    "8m",
                    "--eval-count",
                    "5",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            diag = json.loads(proc.stdout)
            self.assertEqual(diag["total"], 5)
            self.assertIn("failure_counts", diag)
            self.assertIn("recommendations", diag)

            # #595 + #596: Pretrained backbone adaptation with int4-LoRA + device='auto'
            adapt_dir = Path(tmp) / "adapt_int4"
            adapt_rep = run_context_deduction_study(
                output_dir=adapt_dir,
                tier="8m",
                steps=2,
                batch_size=4,
                train_count=12,
                eval_count=5,
                use_int4_lora=True,
                use_vocab_copy_head=True,
                pretrained_checkpoint=ckpt,
                pretrained_tokenizer=tok_path,
                device="auto",
            )
            self.assertEqual(adapt_rep["resumed_from"], str(ckpt))
            self.assertIsNotNone(adapt_rep["int4_lora"])

            # #598: Surgical RLVR CLI from diagnostics
            srl_dir = Path(tmp) / "surgical"
            proc_srl = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "surgical-rlvr",
                    "--checkpoint",
                    str(ckpt),
                    "--tokenizer",
                    str(tok_path),
                    "--output-dir",
                    str(srl_dir),
                    "--tier",
                    "8m",
                    "--eval-count",
                    "5",
                    "--train-count",
                    "20",
                    "--rlvr-steps",
                    "2",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_srl.returncode, 0, msg=proc_srl.stderr)
            srl = json.loads(proc_srl.stdout)
            self.assertIn("weak_kinds_targeted", srl)
            self.assertTrue(Path(srl["checkpoint_path"]).exists())

    def test_char_identifiers_preserves_eval_keys_across_splits(self) -> None:
        train_rows = build_context_deduction_rows("train", count=40, seed=42)
        tok = AIXSubwordTokenizer.train_from_texts(
            [r["prompt"] + " " + r["completion"] for r in train_rows],
            target_vocab_size=260,
            split_digits=True,
            char_identifiers=True,
        )
        for key in ("zeta", "theta", "sigma", "lambda", "tau", "rho"):
            pieces = [tok.id_to_token[i] for i in tok.encode(key, add_bos=False, add_eos=False)]
            self.assertEqual(pieces, list(key))


if __name__ == "__main__":
    unittest.main()

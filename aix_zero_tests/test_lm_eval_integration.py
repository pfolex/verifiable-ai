import tempfile
import unittest
from pathlib import Path

from aix_zero.lm_eval_integration import (
    AIXLMEvalBackend,
    PINNED_LM_EVAL_HARNESS_REV,
    get_installed_lm_eval_version,
    run_paired_lm_eval_comparison,
    run_real_lm_eval_harness,
)


class LMEvalIntegrationTests(unittest.TestCase):
    def test_adapter_semantics_boundary_tokens_stops_and_unsupported_modes(self) -> None:
        ckpt = Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors")
        with self.assertRaises(NotImplementedError):
            AIXLMEvalBackend(ckpt, assistance_mode="alu")

        backend = AIXLMEvalBackend(ckpt, assistance_mode="neural_only")
        # Empty continuation returns (0.0, True)
        self.assertEqual(backend.loglikelihood([{"context": "Q:Word:2+3?", "continuation": ""}]), [(0.0, True)])

        # Overlength context+continuation rejected rather than silently truncated
        with self.assertRaises(ValueError):
            backend.loglikelihood([{"context": "1 " * 120, "continuation": "2"}])

        # Stop sequence honored in generate_until
        gens = backend.generate_until([{"prompt": "Q:Word:2+3?", "until": ["<"], "max_gen_toks": 12}])
        self.assertEqual(len(gens), 1)
        self.assertNotIn("<", gens[0])

        # Rolling log-likelihood returns finite float
        rolls = backend.loglikelihood_rolling([{"context": "Q:Word:2+3?"}])
        self.assertEqual(len(rolls), 1)
        self.assertIsInstance(rolls[0], float)

        with tempfile.TemporaryDirectory() as tmp:
            rep = run_paired_lm_eval_comparison(
                baseline_ckpt=ckpt,
                candidate_ckpt=ckpt,
                benchmark_jsonl=Path("aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"),
                output_dir=Path(tmp),
                max_new_tokens=16,
                limit=2,
            )
            self.assertEqual(rep["lm_eval_harness_pinned_revision"], PINNED_LM_EVAL_HARNESS_REV)
            self.assertEqual(rep["report_origin"], "aix_pinned_external_jsonl_evaluator")
            self.assertEqual(rep["baseline"]["total"], 2)

    @unittest.skipUnless(get_installed_lm_eval_version() is not None, "requires lm-eval installed")
    def test_real_lm_eval_simple_evaluate_with_aix_and_hf_open_model(self) -> None:
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
        from aix_zero_tests.test_hf_integration import _create_tiny_hf_qwen2_dir

        ckpt = Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create a tiny synthetic YAML task clearly labeled synthetic for offline lm_eval.simple_evaluate
            task_dir = root / "tasks"
            task_dir.mkdir()
            (task_dir / "aix_synthetic_tiny_arith.yaml").write_text(
                "\n".join(
                    [
                        "task: aix_synthetic_tiny_arith",
                        "dataset_path: json",
                        f"dataset_kwargs:\n  data_files:\n    test: {root / 'tiny_eval.jsonl'}",
                        "test_split: test",
                        "output_type: generate_until",
                        "doc_to_text: '{{prompt}}'",
                        "doc_to_target: '{{target}}'",
                        "metric_list:",
                        "  - metric: exact_match",
                        "    aggregation: mean",
                        "    higher_is_better: true",
                        "generation_kwargs:",
                        "  max_gen_toks: 8",
                        "  do_sample: false",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "tiny_eval.jsonl").write_text(
                '{"prompt": "Q:Word:2+3?", "target": "5"}\n'
                '{"prompt": "Q:Word:4+1?", "target": "5"}\n',
                encoding="utf-8",
            )

            tm = TaskManager(include_path=str(task_dir))
            aix_lm = AIXLMEvalBackend(ckpt, assistance_mode="neural_only")
            aix_sum = run_real_lm_eval_harness(
                lm_model=aix_lm,
                tasks=["aix_synthetic_tiny_arith"],
                output_dir=root / "aix_out",
                limit=2,
                task_manager=tm,
            )
            self.assertEqual(aix_sum["report_origin"], "eleutherai_lm_eval_harness_actual")
            self.assertEqual(aix_sum["installed_lm_eval_version"], "0.4.5")
            self.assertTrue((root / "aix_out" / "lm_eval_native_results.json").is_file())

            # Compare against tiny open-model HF baseline under identical lm_eval task
            hf_dir = _create_tiny_hf_qwen2_dir(root / "tiny_qwen2")
            hf_lm = HFLM(pretrained=str(hf_dir), device="cpu", batch_size=1)
            hf_sum = run_real_lm_eval_harness(
                lm_model=hf_lm,
                tasks=["aix_synthetic_tiny_arith"],
                output_dir=root / "hf_out",
                limit=2,
                task_manager=tm,
            )
            self.assertIn("aix_synthetic_tiny_arith", hf_sum["results"])


if __name__ == "__main__":
    unittest.main()

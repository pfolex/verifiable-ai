import json
import tempfile
import unittest
from pathlib import Path

from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.real_corpus_pipeline import (
    _normalize_to_aix_row,
    decontaminate_rows,
    populate_real_sme_shards,
    upgrade_bpe_tokenizer_8k,
)


class RealCorpusPipelineTests(unittest.TestCase):
    def test_normalization_decontamination_and_16k_bpe_sme(self) -> None:
        r1 = _normalize_to_aix_row("What is 12 + 15?", "We compute 12 + 15 = 27. #### 27", "", "openai/gsm8k", "real_gsm8k_worked")
        r2 = _normalize_to_aix_row("Find g(10).", "Solving gives \\boxed{\\frac{40}{3}}.", "", "HuggingFaceTB/smoltalk", "real_smoltalk_sft")
        r3 = _normalize_to_aix_row(
            "Reason step by step.",
            "<|begin_of_thought|>Step 1: add 2+3=5.<|end_of_thought|><|begin_of_solution|>Answer is \\boxed{5}.<|end_of_solution|>",
            "",
            "open-thoughts/OpenThoughts-114k",
            "real_openthoughts",
        )
        r4 = _normalize_to_aix_row(
            "Write add(a, b).",
            "Here is code:\n```python\ndef add(a, b):\n    return a + b\n```\n",
            "",
            "nvidia/OpenCodeReasoning",
            "real_opencode_python",
        )
        r_bad_code = _normalize_to_aix_row(
            "Write bad code.",
            "```python\ndef broken(:\n```\n",
            "",
            "nvidia/OpenCodeReasoning",
            "real_opencode_python",
        )
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        self.assertIsNotNone(r3)
        self.assertIsNotNone(r4)
        self.assertIsNone(r_bad_code)
        assert r1 and r2 and r3 and r4
        self.assertEqual(r1["gold"], "27")
        self.assertEqual(r2["gold"], "40/3")
        self.assertEqual(r3["gold"], "5")
        self.assertIn(r1["difficulty_bucket"], ("short", "medium", "long"))
        self.assertNotIn("<|end_of_solution|>", r3["completion"])
        self.assertIn("def add(a, b):", r4["gold"])
        self.assertNotEqual(r4["gold"], "```")

        # Near-duplicate 5-gram Jaccard filtering
        r_near = _normalize_to_aix_row("Reason step by step on this math problem.", "Step 1: 2+3=5. #### 5", "", "open-thoughts/OpenThoughts3-1.2M", "real_openthoughts3")
        assert r_near is not None
        kept, removed = decontaminate_rows([r1, r2, r2, r3, r4], [{"prompt": "What is 12 + 15?", "gold": "27"}])
        self.assertEqual(removed, 2)  # 1 eval overlap + 1 duplicate r2
        self.assertEqual(len(kept), 3)

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            corpus.write_text("\n".join(json.dumps(r) for r in kept * 5) + "\n", encoding="utf-8")
            tok_rep = upgrade_bpe_tokenizer_8k(corpus, Path(tmp) / "tok.json", target_vocab_size=512)
            self.assertGreaterEqual(tok_rep["vocab_size"], 100)
            tok = AIXSubwordTokenizer.load(Path(tmp) / "tok.json")
            self.assertEqual(len(tok.encode("12345", add_bos=False, add_eos=False)), 5)
            sme_rep = populate_real_sme_shards(corpus, Path(tmp) / "sme.sqlite3", max_records=10)
            self.assertGreaterEqual(sme_rep["inserted"], 3)
            from aix_zero.real_corpus_pipeline import _InMemorySMEIndex, _compress_cot_lines, _pack_encoded_sequences, _resolve_train_device
            self.assertIn(_resolve_train_device("auto"), ("cpu", "mps", "cuda"))
            idx_mem = _InMemorySMEIndex(Path(tmp) / "sme.sqlite3")
            self.assertIsNotNone(idx_mem.query_top1("Find g(10)"))
            packed = _pack_encoded_sequences([([1, 2], [0, 2], [0.0, 1.0]), ([3, 4], [0, 4], [0.0, 1.0])], max_len=6)
            self.assertEqual(len(packed), 1)
            self.assertIn("x = 4", _compress_cot_lines("Hmm let me think.\n" * 40 + "\nx = 4\nTherefore 4.", max_chars=80))
            from aix_zero.real_corpus_pipeline import DEFAULT_DOMAIN_WEIGHTS, TOP_PUBLIC_DATASETS, ingest_real_hf_corpus, train_and_eval_real_corpus
            import inspect
            self.assertGreaterEqual(len(TOP_PUBLIC_DATASETS), 10)
            self.assertGreater(DEFAULT_DOMAIN_WEIGHTS["real_kodcode_verified"], 1.0)
            ingest_src = inspect.getsource(ingest_real_hf_corpus)
            for ds in TOP_PUBLIC_DATASETS:
                self.assertIn(ds["slug"], ingest_src)
            self.assertIn("z_loss_weight", inspect.signature(train_and_eval_real_corpus).parameters)
            self.assertEqual(inspect.signature(train_and_eval_real_corpus).parameters["eval_max_new_tokens"].default, 128)
            from aix_zero.real_corpus_pipeline import verify_training_outcome
            v_fmt_only = verify_training_outcome("1+1?", "<think>1+1=3</think><ans>3</ans>", discipline="math", gold="2")
            self.assertTrue(v_fmt_only["format_valid"])
            self.assertFalse(v_fmt_only["correct"])
            v_math_ok = verify_training_outcome("40/3?", "<think>done</think><ans>\\frac{40}{3}</ans>", discipline="math", gold="40/3")
            self.assertTrue(v_math_ok["format_valid"] and v_math_ok["correct"])
            v_code_ok = verify_training_outcome("add", "<think>code</think><ans>def add(a, b):\n    return a + b</ans>", discipline="python", test_list=["assert add(2, 3) == 5"])
            self.assertTrue(v_code_ok["format_valid"] and v_code_ok["correct"])
            v_tool_ok = verify_training_outcome("calc", '<think>call</think><ans>{"tool": "calc", "args": {"x": 1}}</ans>', discipline="tool")
            self.assertTrue(v_tool_ok["format_valid"] and v_tool_ok["correct"])
            from aix_zero.real_corpus_pipeline import _select_math_arc_best_of_n, _select_code_best_of_n
            _, sel_m = _select_math_arc_best_of_n([
                "<think>a</think><ans>5</ans>",
                "<think>b</think><ans>\\frac{40}{3}</ans>",
                "<think>c</think><ans>40/3</ans>",
                "noise",
            ])
            self.assertEqual(sel_m, "\\frac{40}{3}")
            _, sel_c = _select_code_best_of_n(
                "def add(a, b):\nassert add(1, 2) == 3",
                ["def broken(:", "<think>ok</think><ans>def add(a, b):\n    return a + b</ans>"],
            )
            self.assertIn("return a + b", sel_c)
            import torch
            from aix_zero.muon_optimizer import MuonHybridOptimizer, zeropower_via_newtonschulz5
            g_orth = zeropower_via_newtonschulz5(torch.randn(8, 8))
            self.assertEqual(tuple(g_orth.shape), (8, 8))
            from aix_zero.real_corpus_pipeline import run_real_corpus_rlvr, run_annealing_swa_phase, evaluate_public_benchmarks
            self.assertIn("kl_beta", inspect.signature(run_real_corpus_rlvr).parameters)
            self.assertIn("mtp_weight", inspect.signature(train_and_eval_real_corpus).parameters)
            self.assertIn("budget_force", inspect.signature(evaluate_public_benchmarks).parameters)
            self.assertTrue(callable(run_annealing_swa_phase))
            from aix_zero.real_corpus_pipeline import run_simpo_preference_stage, run_gkd_on_policy_stage, encode_multiturn_assistant_only, run_curriculum_length_ramp
            self.assertIn("gamma", inspect.signature(run_simpo_preference_stage).parameters)
            self.assertIn("nll_weight", inspect.signature(run_simpo_preference_stage).parameters)
            self.assertIn("reverse_kl_weight", inspect.signature(run_gkd_on_policy_stage).parameters)
            self.assertIn("use_int8_kv", inspect.signature(evaluate_public_benchmarks).parameters)
            self.assertIn("max_seq_len", inspect.signature(train_and_eval_real_corpus).parameters)
            self.assertTrue(callable(run_curriculum_length_ramp))
            from aix_zero.real_corpus_pipeline import _sme_relevance_score, run_ollama_gkd_stage
            self.assertEqual(_sme_relevance_score("completely unrelated weather query", "python sorting algorithm quicksort"), 0.0)
            self.assertGreater(_sme_relevance_score("python sorting algorithm", "python sorting algorithm quicksort"), 0.5)
            self.assertIsNone(idx_mem.query_top1("completely unrelated weather query", min_score=0.2))
            self.assertTrue(callable(run_ollama_gkd_stage))
            from aix_zero.int4_quantization import apply_fp32_lora, merge_fp32_lora
            from aix_zero.architecture import AIXZeroModel
            from aix_zero.scaled_pretraining import build_scaled_8m_cpu_config
            cfg_t = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=128)
            m_t = AIXZeroModel(cfg_t)
            m_t.eval()
            x_t = torch.randint(1, tok.vocab_size, (1, 12))
            apply_fp32_lora(m_t, rank=2, alpha=4.0)
            out_pre = m_t(x_t)["logits"].detach()
            n_merged = merge_fp32_lora(m_t)
            self.assertGreater(n_merged, 0)
            out_post = m_t(x_t)["logits"].detach()
            self.assertLess(float((out_pre - out_post).abs().max().item()), 1e-4)
            g_std = m_t.generate_batch_greedy([[1, 2, 3, 2, 3]], eos_id=tok.eos_id, max_new_tokens=10)[0]
            g_spec, sp_stats = m_t.generate_speculative_greedy([1, 2, 3, 2, 3], eos_id=tok.eos_id, max_new_tokens=10, gamma=2)
            self.assertEqual(g_std, g_spec)
            self.assertGreaterEqual(sp_stats["forward_calls"], 1)
            from aix_zero.architecture import AIXZeroConfig, compile_aix_model
            cfg_mla = AIXZeroConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=64, use_mla=True, mla_kv_lora_rank=16, use_mtp_head=True)
            m_mla = AIXZeroModel(cfg_mla)
            out_mla = m_mla(torch.randint(1, tok.vocab_size, (1, 10)), labels=torch.randint(1, tok.vocab_size, (1, 10)))
            self.assertIn("mtp_logits", out_mla)
            self.assertIn("mtp_loss", out_mla)
            self.assertIsNotNone(compile_aix_model(m_mla))
            from aix_zero.sme_shard_retriever import hybrid_rerank_hits
            hr = hybrid_rerank_hits("python quicksort algorithm", [{"title": "quicksort", "body": "def quicksort(a): return a"}, {"title": "weather", "body": "sunny day"}], min_hybrid_score=0.1)
            self.assertTrue(hr and hr[0]["title"] == "quicksort")
            from aix_zero.backend_interface import AIXZeroBackendAdapter
            self.assertEqual(AIXZeroBackendAdapter._execute_sandboxed_tool('{"tool":"calculator","args":{"expr":"18*7"}}'), "126")
            self.assertEqual(AIXZeroBackendAdapter._execute_sandboxed_tool('{"tool":"python","args":{"code":"print(2+3)"}}'), "5")
            from aix_zero.real_corpus_pipeline import PackedCorpusDataset, wrap_ddp_if_distributed, merge_checkpoints_ties_dare
            dl = torch.utils.data.DataLoader(PackedCorpusDataset([([1, 2], [0, 2], [0.0, 1.0])]), batch_size=1, collate_fn=PackedCorpusDataset.collate_fn)
            xb_dl, yb_dl, wb_dl = next(iter(dl))
            self.assertEqual(xb_dl.shape, (1, 2))
            self.assertIs(wrap_ddp_if_distributed(m_mla), m_mla)
            from safetensors.torch import save_file
            c_base, c_s1, c_s2, c_out = Path(tmp) / "b.safetensors", Path(tmp) / "s1.safetensors", Path(tmp) / "s2.safetensors", Path(tmp) / "m.safetensors"
            st_b = {k: v.detach().cpu().contiguous() for k, v in m_t.state_dict().items()}
            save_file(st_b, str(c_base))
            save_file(st_b, str(c_s1))
            save_file(st_b, str(c_s2))
            m_rep = merge_checkpoints_ties_dare(c_base, [c_s1, c_s2], c_out, density=0.5)
            self.assertTrue(c_out.is_file() and m_rep["tensors"] > 0)
            x_mt, y_mt, w_mt = encode_multiturn_assistant_only(
                [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}],
                tok,
                enable_thinking=False,
            )
            self.assertEqual(len(x_mt), len(y_mt))
            self.assertEqual(y_mt[0], 0)
            self.assertEqual(w_mt[0], 0.0)
            self.assertTrue(any(yi != 0 and wi > 0.0 for yi, wi in zip(y_mt, w_mt)))


if __name__ == "__main__":
    unittest.main()

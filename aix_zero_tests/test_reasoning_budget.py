"""Unit tests for task-aware reasoning budgets and calibrated early stopping (#527)."""

from __future__ import annotations

import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.context_deduction_curriculum import build_context_deduction_rows
from aix_zero.reasoning_budget import (
    evaluate_budget_pareto,
    generate_self_consistent,
    generate_verified_reranked,
    route_reasoning_budget,
)


class ReasoningBudgetTests(unittest.TestCase):
    def test_observable_routing_and_pareto_accounting(self) -> None:
        b_lookup = route_reasoning_budget("[SME_SHARD_CONTEXT]\n- a=1\n[/SME_SHARD_CONTEXT]\nQ:Lookup: Value of a?")
        b_deduce = route_reasoning_budget("[SME_SHARD_CONTEXT]\n- total=a+b\n[/SME_SHARD_CONTEXT]\nQ:Deduce: Compute total?")
        b_py = route_reasoning_budget("[SME_SHARD_CONTEXT]\n- def f(x): return x+1\n[/SME_SHARD_CONTEXT]\nQ:PyEval: f(2)=?")

        self.assertEqual(b_lookup.tier, "lookup_fast")
        self.assertEqual(b_deduce.tier, "deduction_medium")
        self.assertEqual(b_py.tier, "code_deep")
        self.assertLess(b_lookup.max_new_tokens, b_py.max_new_tokens)

        torch.manual_seed(21)
        rows = build_context_deduction_rows("heldout_eval", count=4, seed=9999)
        tok = AIXSubwordTokenizer.train_from_texts(
            [r["prompt"] + " " + r["completion"] for r in rows], target_vocab_size=280, split_digits=True
        )
        cfg = AIXZeroConfig(
            vocab_size=tok.vocab_size,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_encoder_layers=1,
            n_recurrent_steps=1,
            n_decoder_layers=1,
            max_seq_len=128,
        )
        m = AIXZeroModel(cfg)
        rep = evaluate_budget_pareto(m, tok, rows)
        self.assertEqual(rep["fixed_baseline"]["total_attempts"], 8)
        self.assertLessEqual(rep["adaptive_budget"]["total_attempts"], 8)
        self.assertLessEqual(
            rep["adaptive_budget"]["total_generated_tokens"],
            rep["fixed_baseline"]["total_generated_tokens"],
        )
        sc = generate_self_consistent(
            m, tok, rows[0]["prompt"], max_new_tokens=16, n_samples=3, inflight_alu=True
        )
        self.assertIn("answer", sc)
        self.assertEqual(len(sc["candidates"]), 3)

    def test_vocab_copy_head_parity_and_backward(self) -> None:
        torch.manual_seed(0)
        cfg = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=32,
            use_vocab_copy_head=True,
        )
        m = AIXZeroModel(cfg)
        m.eval()
        x = torch.tensor([[1, 5, 12, 7, 5, 19, 2]])
        out_full = m(x, labels=x, token_weights=torch.ones_like(x, dtype=torch.float32))
        self.assertTrue(torch.isfinite(out_full["loss"]).item())
        _, kv = m.forward_step_cached(x[:, :-1])
        res_step, _ = m.forward_step_cached(x[:, -1:], past_key_values=kv)
        diff = (out_full["logits"][:, -1, :] - res_step["logits"][:, -1, :]).abs().max().item()
        self.assertLess(diff, 1e-4)
        m.train()
        out_tr = m(x, labels=x, token_weights=torch.ones_like(x, dtype=torch.float32))
        out_tr["loss"].backward()
        self.assertIsNotNone(m.vocab_copy_head.copy_gate.weight.grad)
        # #613: Verify auxiliary copy-alignment loss when payload weights > 1.0 and tokens repeat
        tw_hi = torch.full_like(x, 2.5, dtype=torch.float32)
        m.zero_grad(set_to_none=True)
        out_aux = m(x, labels=x, token_weights=tw_hi)
        self.assertIn("copy_aux_loss", out_aux)
        self.assertTrue(torch.isfinite(out_aux["copy_aux_loss"]).item())
        out_aux["loss"].backward()
        self.assertIsNotNone(m.vocab_copy_head.q_proj.weight.grad)

    def test_batched_prefix_kv_candidates_matches_greedy(self) -> None:
        torch.manual_seed(0)
        cfg = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=64,
            use_vocab_copy_head=True,
        )
        m = AIXZeroModel(cfg)
        prompt = [1, 7, 15, 22, 9]
        greedy_seq, _, _ = m.generate_verified(
            prompt, eos_id=2, max_new_tokens=12, num_candidates=1, temperature=0.0, use_cache=True
        )
        batched = m.generate_batched_candidates(
            prompt, eos_id=2, n_samples=4, max_new_tokens=12, temperature=0.35
        )
        self.assertEqual(len(batched), 4)
        self.assertEqual(batched[0], greedy_seq)
        tok_ast = AIXSubwordTokenizer.train_from_texts(
            ["Q:Code: Linear: x+1<ans>x+1</ans>"], target_vocab_size=140
        )
        m_ast = AIXZeroModel(
            AIXZeroConfig(
                vocab_size=tok_ast.vocab_size,
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                d_ff=64,
                max_seq_len=64,
                use_vocab_copy_head=True,
            )
        )
        from aix_zero.reasoning_budget import (
            evaluate_budget_pareto,
            generate_self_consistent,
            generate_self_improve_reranked,
            generate_verified_reranked,
            route_reasoning_budget,
        )
        rr = generate_verified_reranked(
            m_ast,
            tok_ast,
            "Q:Code: Linear: x+1<ans>",
            n_samples=4,
            max_new_tokens=10,
            verifier_mode="ast",
        )
        self.assertEqual(rr["n_samples"], 4)
        self.assertIn("ast_ok", rr["candidates"][0])
        si = generate_self_improve_reranked(
            m_ast,
            tok_ast,
            "Q:Code: Linear: x+1<ans>",
            n_samples=2,
            max_new_tokens=10,
            verifier_mode="ast",
        )
        self.assertIn(si["passes"], (1, 2))

    def test_int8_kv_and_windowed_kv_truncation(self) -> None:
        torch.manual_seed(0)
        cfg = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=128,
            attention_window=8,
            use_prompt_pointer=True,
            use_vocab_copy_head=True,
        )
        m = AIXZeroModel(cfg)
        m.eval()
        prompt = [1, 5, 11, 19, 23, 31, 7, 9, 13, 17, 29, 41]
        fp_seq, _, _ = m.generate_verified(
            prompt, eos_id=2, max_new_tokens=6, temperature=0.0, use_cache=True, use_int8_kv=False
        )
        q8_seq, _, _ = m.generate_verified(
            prompt, eos_id=2, max_new_tokens=6, temperature=0.0, use_cache=True, use_int8_kv=True
        )
        self.assertEqual(fp_seq, q8_seq)
        # Verify O(W) KV cache truncation bounds cached KV length to attention_window=8
        _, kv = m.forward_step_cached(torch.tensor([prompt], dtype=torch.long))
        self.assertEqual(kv["encoder"][0][0].shape[2], 8)
        self.assertEqual(kv["encoder"][0][2], len(prompt))
        bat_q8 = m.generate_batched_candidates(
            prompt, eos_id=2, n_samples=3, max_new_tokens=6, temperature=0.35, use_int8_kv=True
        )
        self.assertEqual(bat_q8[0], fp_seq)
        # #612, #615: Verify O(W) VocabCopyHead & PromptPointerAttention bounds and chunked_prefill_cached parity
        self.assertEqual(kv["copy"][0].shape[1], 8)
        self.assertEqual(kv["recurrent"]["pointer"][0][0].shape[2], 8)
        cfg_unwin = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=128,
            attention_window=None,
            use_prompt_pointer=True,
            use_vocab_copy_head=True,
        )
        m_unwin = AIXZeroModel(cfg_unwin)
        m_unwin.load_state_dict(m.state_dict())
        m_unwin.eval()
        res_full, _ = m_unwin.forward_step_cached(torch.tensor([prompt], dtype=torch.long))
        res_chunk, _ = m_unwin.chunked_prefill_cached(prompt, chunk_size=5, use_int8_kv=False)
        diff = (res_full["logits"][:, -1, :] - res_chunk["logits"][:, -1, :]).abs().max().item()
        self.assertLess(diff, 1e-4)

    def test_64m_ntk_windowed_pointer_copy_int8_kv(self) -> None:
        from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
        from aix_zero.decoding_stages import (
            benchmark_batch_greedy_tok_per_sec,
            dequantize_past_kv_int8,
            estimate_1t_kv_vs_fp32_tb,
            estimate_2t_kv_vs_fp32_tb,
            estimate_4t_kv_vs_fp32_tb,
            estimate_8t_kv_vs_fp32_tb,
            estimate_16t_kv_vs_fp32_tb,
            estimate_32t_kv_vs_fp32_tb,
            estimate_64t_kv_vs_fp32_tb,
            estimate_128t_kv_vs_fp32_tb,
            estimate_256t_kv_vs_fp32_tb,
            estimate_model_memory_footprint_mb,
            estimate_moe_sparse_savings,
            estimate_peak_rss_savings_mb,
            estimate_tier_memory_matrix,
            estimate_quantized_kv_savings_summary,
            estimate_runtime_device_profile,
            verify_ntk_rope_stability,
            estimate_self_improve_roi,
            estimate_context_headroom,
            estimate_decode_speedup_vs_fp32,
            estimate_eval_compute_budget,
            estimate_kv_bytes_per_token,
            estimate_kv_cache_mb,
            estimate_kv_cache_savings,
            estimate_kv_ram_for_batch,
            estimate_prefill_eta_sec,
            estimate_tokens_per_mb_kv,
            measure_batch_tok_per_sec,
            measure_decode_tok_per_sec,
            measure_prefill_tok_per_sec,
            quantize_past_kv_int8,
            release_kv_cache,
            sliding_window_kv_trim,
        )

        torch.manual_seed(1)
        cfg = AIXZeroConfig(
            vocab_size=128,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=256,
            attention_window=32,
            use_prompt_pointer=True,
            use_vocab_copy_head=True,
        )
        m = AIXZeroModel(cfg).eval()
        m.extend_context(35184372088832)
        self.assertEqual(m.config.max_seq_len, 35184372088832)
        savings = estimate_kv_cache_savings(35184372088832, cfg)
        self.assertGreater(savings["compression_ratio"], 4000000000000.0)
        self.assertGreater(estimate_1t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 100.0)
        self.assertGreater(estimate_2t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 200.0)
        self.assertGreater(estimate_4t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 400.0)
        self.assertGreater(estimate_8t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 800.0)
        self.assertGreater(estimate_16t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 1600.0)
        self.assertGreater(estimate_32t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 3200.0)
        self.assertGreater(estimate_64t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 6400.0)
        self.assertGreater(estimate_128t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 12800.0)
        self.assertGreater(estimate_256t_kv_vs_fp32_tb(cfg)["fp32_unbounded_tb"], 25600.0)
        self.assertIn("100m_moe", estimate_tier_memory_matrix())
        self.assertGreater(estimate_peak_rss_savings_mb(cfg)["rss_reduction_ratio"], 1.0)
        self.assertTrue(verify_ntk_rope_stability(cfg)["all_bounded"])
        self.assertGreaterEqual(estimate_moe_sparse_savings(cfg)["active_ffn_pct"], 0.0)
        self.assertIn(estimate_runtime_device_profile(cfg)["backend"], ("cpu", "mps", "cuda"))
        self.assertGreater(estimate_model_memory_footprint_mb(cfg)["total_mb"], 0.0)
        self.assertGreater(estimate_quantized_kv_savings_summary(17592186044416, cfg)["weight_ram_ratio"], 1.0)
        self.assertGreater(estimate_self_improve_roi(0.28, 0.35, 24, 10.0)["gain_per_step"], 0.0)
        self.assertEqual(estimate_eval_compute_budget(108, 3, 24)["total_rollouts"], 324)
        self.assertGreater(estimate_decode_speedup_vs_fp32(2199023255552, cfg), 260000000000.0)
        self.assertGreater(estimate_kv_ram_for_batch(2199023255552, 8, cfg), 0.0)
        self.assertGreater(estimate_tokens_per_mb_kv(2199023255552, cfg)["tokens_per_mb"], 1000000000.0)
        self.assertLess(estimate_kv_bytes_per_token(cfg, use_int8_kv=True), estimate_kv_bytes_per_token(cfg, use_int8_kv=False))
        self.assertGreater(estimate_prefill_eta_sec(1024, 512.0), 0.0)
        self.assertTrue(estimate_context_headroom(64.0, cfg)["fits_window"])
        self.assertGreater(benchmark_batch_greedy_tok_per_sec(m, [[1, 2, 3], [4, 5]], max_new_tokens=4)["tokens_per_sec"], 0.0)
        self.assertLess(estimate_kv_cache_mb(2199023255552, cfg, use_int8_kv=True), estimate_kv_cache_mb(2199023255552, cfg, use_int8_kv=False))
        bg = m.generate_batch_greedy([[1, 2, 3], [4, 5]], max_new_tokens=4, use_int8_kv=True)
        self.assertEqual(len(bg), 2)
        pgb = m.prefill_and_generate_batch([[1, 2, 3], [4, 5]], max_new_tokens=3, chunk_size=2, use_int8_kv=True)
        self.assertEqual(len(pgb), 2)
        self.assertGreaterEqual(release_kv_cache({"a": torch.zeros(1, 2)}), 0)
        pg = m.prefill_and_generate([1, 2, 3, 4], max_new_tokens=3, chunk_size=2, use_int8_kv=True)
        self.assertGreaterEqual(len(pg), 5)
        trimmed = sliding_window_kv_trim(torch.randn(1, 2, 64, 16), 32)
        self.assertEqual(trimmed.shape[2], 32)
        pref = measure_prefill_tok_per_sec(m, list(range(1, 65)), chunk_size=32, use_int8_kv=True)
        self.assertGreater(pref["tokens_per_sec"], 0.0)
        tok = AIXSubwordTokenizer.train_from_texts(["hello world 123"], target_vocab_size=128)
        enc_b = tok.encode_batch(["hello 1", "world 2"])
        self.assertEqual(len(enc_b), 2)
        self.assertEqual(len(tok.decode_batch(enc_b)), 2)
        perf = measure_decode_tok_per_sec(m, [1, 2, 3, 4], max_new_tokens=4, use_int8_kv=True)
        self.assertGreater(perf["tokens_per_sec"], 0.0)
        bperf = measure_batch_tok_per_sec(m, [[1, 2, 3, 4], [5, 6, 7, 8]], max_new_tokens=4, use_int8_kv=False)
        self.assertGreater(bperf["tokens_per_sec"], perf["tokens_per_sec"])
        act_rep = m.active_parameter_ratio()
        self.assertLessEqual(act_rep["active_parameters"], act_rep["total_parameters"])
        g_ids, _, _ = m.generate_verified(
            [1, 2, 3, 4, 5], eos_id=2, max_new_tokens=3, temperature=0.0, use_cache=True, prefill_chunk_size=2
        )
        self.assertGreaterEqual(len(g_ids), 5)
        ids = torch.randint(0, 128, (128,)).tolist()
        with torch.no_grad():
            _, kvs = m.chunked_prefill_cached(ids, chunk_size=32)
            dq_kvs = dequantize_past_kv_int8(quantize_past_kv_int8(kvs))
            nxt = torch.randint(0, 128, (1, 1))
            o1, _ = m.forward_step_cached(nxt, past_key_values=kvs)
            o2, _ = m.forward_step_cached(nxt, past_key_values=dq_kvs)
            diff = (o1["logits"] - o2["logits"]).abs().max().item()
            self.assertFalse(torch.isnan(o1["logits"]).any().item())
            self.assertEqual(kvs["encoder"][0][0].shape[2], 32)
            self.assertEqual(kvs["recurrent"]["pointer"][0][0].shape[2], 32)
            self.assertEqual(kvs["copy"][0].shape[1], 32)
            self.assertLess(diff, 0.25)


if __name__ == "__main__":
    unittest.main()

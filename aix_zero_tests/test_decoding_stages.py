"""Unit tests for staged decoding evaluation (#530)."""

from __future__ import annotations

import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.decoding_stages import (
    BoundedPrefixCache,
    benchmark_context_limits,
    benchmark_int8_kv_long_context,
    generate_with_prefix_cache,
    speculative_greedy_decode,
    try_compile_model,
    validate_int8_kv_cache_equivalence,
    validate_kv_cache_equivalence,
)


def _tiny_cfg(*, use_moe: bool = True) -> AIXZeroConfig:
    return AIXZeroConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_encoder_layers=1,
        n_recurrent_steps=2,
        n_decoder_layers=1,
        max_seq_len=48,
        use_moe=use_moe,
        use_shared_expert=True,
        n_experts=2,
        moe_top_k=1,
    )


class DecodingStagesTests(unittest.TestCase):
    def test_kv_cache_equivalence_and_prefix_cache(self) -> None:
        torch.manual_seed(7)
        m = AIXZeroModel(_tiny_cfg(use_moe=True))
        prefix = [1, 10, 11, 12, 13]
        suffix = [14, 15]
        prompt = prefix + suffix

        kv_rep = validate_kv_cache_equivalence(m, prompt, eos_id=2, max_new_tokens=8)
        self.assertTrue(kv_rep["exact_match"])

        baseline, _, _ = m.generate_verified(prompt, eos_id=2, max_new_tokens=8, temperature=0.0, use_cache=False)

        cache = BoundedPrefixCache(max_entries=1)
        cold = generate_with_prefix_cache(m, prefix, suffix, cache=cache, model_id="m1", eos_id=2, max_new_tokens=8)
        warm = generate_with_prefix_cache(m, prefix, suffix, cache=cache, model_id="m1", eos_id=2, max_new_tokens=8)
        self.assertFalse(cold["cache_hit"])
        self.assertTrue(warm["cache_hit"])
        self.assertEqual(cold["tokens"], baseline)
        self.assertEqual(warm["tokens"], baseline)

        # LRU eviction + invalidation
        generate_with_prefix_cache(m, [1, 20, 21], suffix, cache=cache, model_id="m1", eos_id=2, max_new_tokens=4)
        self.assertEqual(cache.stats()["evictions"], 1)
        self.assertEqual(cache.invalidate("m1"), 1)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_compile_fallback_and_speculative_decoding(self) -> None:
        torch.manual_seed(11)
        target = AIXZeroModel(_tiny_cfg(use_moe=False))
        draft_diff = AIXZeroModel(
            AIXZeroConfig(
                vocab_size=64,
                d_model=16,
                n_heads=2,
                n_kv_heads=1,
                d_ff=32,
                n_encoder_layers=1,
                n_recurrent_steps=1,
                n_decoder_layers=1,
                max_seq_len=48,
            )
        )
        comp = try_compile_model(target)
        self.assertIn("compiled", comp)

        prompt = [1, 5, 6, 7]
        same_rep = speculative_greedy_decode(target, target, prompt, eos_id=2, max_new_tokens=8, gamma=3)
        self.assertTrue(same_rep["exact_match_baseline"])
        self.assertEqual(same_rep["acceptance_ratio"], 1.0)

        diff_rep = speculative_greedy_decode(target, draft_diff, prompt, eos_id=2, max_new_tokens=8, gamma=3)
        self.assertTrue(diff_rep["exact_match_baseline"])
        self.assertGreater(diff_rep["draft_tokens"], 0)

    def test_int8_kv_cache_compression_538(self) -> None:
        torch.manual_seed(13)
        m = AIXZeroModel(_tiny_cfg(use_moe=True))
        rep = validate_int8_kv_cache_equivalence(m, [1, 5, 6, 7, 8, 9], next_id=10)
        self.assertGreater(rep["kv_compression_ratio"], 2.0)
        self.assertGreater(rep["next_token_logit_cosine"], 0.99)
        self.assertTrue(rep["top1_token_match"])

        lc = benchmark_int8_kv_long_context(m, seq_lengths=(16, 32))
        self.assertEqual(len(lc["results"]), 2)
        self.assertTrue(all(r["top1_token_match"] for r in lc["results"]))

        cl = benchmark_context_limits(m, seq_lengths=(32, 96), base_trained_seq_len=48)
        self.assertEqual(len(cl["results"]), 2)
        self.assertTrue(all(r["finite"] for r in cl["results"]))

        cl_w = benchmark_context_limits(m, seq_lengths=(32, 96), base_trained_seq_len=48, attention_window=16)
        self.assertEqual(cl_w["attention_window"], 16)
        self.assertTrue(all(r["finite"] for r in cl_w["results"]))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for resource profiling and verified evaluation cache (#523)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.resource_profiler import (
    VerifiedEvalCache,
    compute_eval_cache_key,
    hash_jsonable,
    hash_model_weights,
    profile_stage,
)


class ResourceProfilerTests(unittest.TestCase):
    def test_profile_stage_and_hash_invalidation(self) -> None:
        torch.manual_seed(3)
        cfg = AIXZeroConfig(
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            n_encoder_layers=1,
            n_recurrent_steps=1,
            n_decoder_layers=1,
            max_seq_len=32,
        )
        m = AIXZeroModel(cfg)
        h1 = hash_model_weights(m)

        # Mutate one parameter -> model hash MUST change
        with torch.no_grad():
            next(m.parameters()).add_(0.01)
        h2 = hash_model_weights(m)
        self.assertNotEqual(h1, h2)

        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        prof = profile_stage(
            "inference",
            lambda: m(x),
            num_items=4,
            success_extractor=lambda _r: 1,
        )
        self.assertGreater(prof["latency_ms"], 0.0)
        self.assertGreater(prof["peak_rss_mb"], 0.0)
        self.assertEqual(prof["ms_per_success"], prof["latency_ms"])

    def test_eval_cache_hit_invalidation_and_independent_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = VerifiedEvalCache(Path(tmp) / "eval_cache.json")
            calls = {"n": 0}

            def _eval() -> dict:
                calls["n"] += 1
                return {"accuracy": 0.75, "calls": calls["n"]}

            k1 = compute_eval_cache_key(
                model_hash="m1",
                data_hash=hash_jsonable(["a", "b"]),
                scorer_hash="s1",
                settings={"temperature": 0.0},
            )
            k2 = compute_eval_cache_key(
                model_hash="m1",
                data_hash=hash_jsonable(["a", "b"]),
                scorer_hash="s1",
                settings={"temperature": 0.2},
            )
            self.assertNotEqual(k1, k2)

            cold = cache.get_or_evaluate(k1, _eval)
            warm = cache.get_or_evaluate(k1, _eval)
            indep = cache.get_or_evaluate(k1, _eval, force_independent=True)

            self.assertFalse(cold["cache_hit"])
            self.assertTrue(warm["cache_hit"])
            self.assertEqual(warm["evaluation"]["accuracy"], cold["evaluation"]["accuracy"])
            self.assertTrue(indep["cache_bypassed_independent"])
            self.assertEqual(calls["n"], 2)  # cold + independent; warm hit did not re-run


if __name__ == "__main__":
    unittest.main()

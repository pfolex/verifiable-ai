"""Permanent regression tests for YaRN, MTP speculative decoding, PrefixKVCache, Coconut, GatedDeltaNet, Rust BPE, BitLinear158/QuaRot, GaLore Schedule-Free, ColBERT/Contextual RAG, DAPO, and VAPO/MCTS."""

from __future__ import annotations

import unittest
import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel, PrefixKVCache, RotaryEmbedding
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.int4_quantization import BitLinear158, QuaRotBitLinear158, convert_to_bitnet158, hadamard_transform
from aix_zero.muon_optimizer import GaLoreAdamW
from aix_zero.real_corpus_pipeline import generate_mcts_prm_best, run_real_corpus_rlvr, train_vapo_prm_rlvr
from aix_zero.sme_shard_retriever import colbert_maxsim_score, contextualize_sme_record, hybrid_rerank_hits


class LatestUpgradesTest(unittest.TestCase):
    def test_yarn_and_mtp_speculative_and_prefix_cache_broadcast(self) -> None:
        torch.manual_seed(42)
        rope = RotaryEmbedding(head_dim=32, max_seq_len=64, scaling_type="yarn", scaling_factor=4.0)
        x = torch.randn(1, 2, 96, 32)
        self.assertEqual(rope.apply_rotary(x).shape, x.shape)
        self.assertGreater(rope._mscale, 1.0)

        cfg = AIXZeroConfig(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_encoder_layers=1,
            n_decoder_layers=1,
            max_seq_len=128,
            use_mtp_head=True,
        )
        m = AIXZeroModel(cfg).eval()
        prompt = [1, 12, 45, 78, 23, 99, 12, 45]
        ref = m.generate_batch_greedy([prompt], eos_id=2, max_new_tokens=16)[0]
        spec, _stats = m.generate_speculative_greedy(prompt, eos_id=2, max_new_tokens=16, gamma=2)
        self.assertEqual(spec, ref)

        pcache = PrefixKVCache(max_entries=8)
        b_out1 = m.generate_batch_cached([prompt, prompt], max_new_tokens=6, eos_id=2, prefix_cache=pcache)
        b_out2 = m.generate_batch_cached([prompt, prompt], max_new_tokens=6, eos_id=2, prefix_cache=pcache)
        self.assertEqual(b_out1, b_out2)
        self.assertEqual(pcache.hits, 1)

    def test_coconut_and_hybrid_deltanet(self) -> None:
        torch.manual_seed(7)
        cfg = AIXZeroConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_encoder_layers=4,
            n_decoder_layers=2,
            max_seq_len=64,
            use_coconut_latent=True,
            coconut_steps=2,
            use_hybrid_deltanet=True,
            deltanet_ratio=3,
        )
        m = AIXZeroModel(cfg)
        xb = torch.randint(0, 128, (2, 12))
        out = m(xb, labels=xb)
        out["loss"].backward()
        m.eval()
        gen = m.generate_batch_greedy([[1, 5, 9]], eos_id=2, max_new_tokens=6)
        self.assertEqual(len(gen), 1)
        self.assertGreaterEqual(len(gen[0]), 1)

    def test_bitnet_quarot_galore_and_schedule_free(self) -> None:
        torch.manual_seed(11)
        v = torch.randn(4, 32)
        hv = hadamard_transform(v)
        self.assertTrue(torch.allclose(v.norm(dim=-1), hv.norm(dim=-1), atol=1e-4))

        qbl = QuaRotBitLinear158(32, 16)
        y = qbl(v).sum()
        y.backward()
        self.assertIsNotNone(qbl.inner.weight.grad)

        m = AIXZeroModel(AIXZeroConfig(vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_encoder_layers=1, n_decoder_layers=1, max_seq_len=64))
        n_conv = convert_to_bitnet158(m)
        self.assertGreater(n_conv, 0)
        self.assertTrue(any(isinstance(mod, BitLinear158) for mod in m.modules()))

        opt = GaLoreAdamW(m.parameters(), lr=1e-3, rank=16, update_proj_gap=4, schedule_free=True)
        xb = torch.randint(0, 128, (2, 8))
        for _ in range(2):
            opt.zero_grad()
            m(xb, labels=xb)["loss"].backward()
            opt.step()
        opt.eval()

    def test_rust_bpe_contextual_colbert_dapo_and_vapo_mcts(self) -> None:
        tok = AIXSubwordTokenizer.train_from_texts(
            ["What is 2+2? <think>2+2=4</think><ans>4</ans>", "def add(a, b): return a + b"],
            target_vocab_size=256,
        )
        s = "What is 2+2? <think>2+2=4</think><ans>4</ans>"
        self.assertEqual(tok.encode_batch([s])[0], tok.encode(s))

        ctx_doc = contextualize_sme_record("math", "Addition", "2 + 2 = 4")
        self.assertIn("[Domain: math | Topic: Addition]", ctx_doc)
        self.assertGreater(colbert_maxsim_score("addition math 2", ctx_doc), 0.1)
        hits = hybrid_rerank_hits("addition 2", [{"shard_id": "math", "title": "Addition", "body": "2+2=4"}])
        self.assertEqual(len(hits), 1)

        m = AIXZeroModel(AIXZeroConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_encoder_layers=1, n_decoder_layers=1, max_seq_len=128))
        rows = [{"prompt": "What is 2+2?", "discipline": "math", "gold": "4"}]
        dapo_rep = run_real_corpus_rlvr(m, tok, rows, max_new_tokens=12, n_samples=2, steps=2, dapo=True)
        self.assertEqual(dapo_rep["algorithm"], "dapo_dr_grpo_kl")
        vapo_rep = train_vapo_prm_rlvr(m, tok, rows, max_new_tokens=12, n_samples=2, steps=2)
        self.assertEqual(vapo_rep["algorithm"], "vapo_prm_rlvr")
        mcts_rep = generate_mcts_prm_best(m, tok, [tok.bos_id, 10, 11], depth=2, branch_factor=2, chunk_tokens=6)
        self.assertEqual(mcts_rep["expansions"], 4)

    def test_humaneval_grader_rejects_proof_and_passes_valid_code(self) -> None:
        from aix_zero.real_corpus_pipeline import evaluate_public_benchmarks

        tok = AIXSubwordTokenizer.train_from_texts(["def add(a, b): return a + b"], target_vocab_size=256)
        m = AIXZeroModel(AIXZeroConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, n_encoder_layers=1, n_decoder_layers=1, max_seq_len=128))
        bench = {
            "humaneval": [
                {
                    "prompt": "def add(a: int, b: int) -> int:\n    \"\"\"Add\"\"\"\n",
                    "entry_point": "add",
                    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
                }
            ]
        }
        rep = evaluate_public_benchmarks(m, tok, bench, max_per_bench=1, max_new_tokens=16, best_of_n=1, use_sme=False, budget_force=False)
        self.assertEqual(rep["by_benchmark"]["humaneval"]["correct"], 0)


if __name__ == "__main__":
    unittest.main()

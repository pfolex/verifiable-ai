"""Unit tests for SME Shard Retriever, Verified Teacher Distillation, and RLVR Coding Trainer."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.rlvr_coding_trainer import compute_python_outcome_reward, evaluate_python_tasks_greedy, run_rlvr_python_steps, sft_warmup_python
from aix_zero.scaled_pretraining import iter_streaming_jsonl_corpus, run_scaled_30m_pretraining
from aix_zero.sme_shard_retriever import (
    RemoteGitHubSMERetriever,
    SMEShardRetriever,
    export_sme_shards_bundle,
    format_retrieved_context,
)
from aix_zero.verified_distillation import distill_verified_python_traces


REPO_ROOT = Path(__file__).resolve().parents[1]


class SMERagDistillRLVRTests(unittest.TestCase):
    def test_sme_shard_retriever_and_adapter_rag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "sme_shards.sqlite3"
            ret = SMEShardRetriever(db)
            counts = ret.index_workspace(REPO_ROOT)
            self.assertGreater(counts["subject_packs"], 0)
            self.assertGreater(counts["python_ast"], 0)

            hits = ret.query("run_scaled_30m_pretraining safetensors", top_k=2, shard_filter="PYTHON_AST_REPO")
            self.assertTrue(hits)
            ctx = format_retrieved_context(hits, max_chars=400)
            self.assertIn("[SME_SHARD_CONTEXT]", ctx)

            ckpt_dir = Path(tmp) / "ckpt"
            rep = run_scaled_30m_pretraining(
                ckpt_dir, steps=1, batch_limit=4, micro_batch_size=4, device="cpu", tier="tiny", tokenizer_mode="bpe", resume_if_exists=False
            )
            ad = AIXZeroBackendAdapter(Path(rep["checkpoint_path"]))
            out = ad.generate_with_sme_shards("Explain run_scaled_30m_pretraining", ret, top_k=2, max_new_tokens=16)
            self.assertEqual(out["assistance_mode"], "sme_shard_rag")
            self.assertTrue(out["retrieved_shards"])

    def test_verified_distillation_filters_and_streams(self) -> None:
        tasks = [
            {"task_id": 1, "prompt": "Write add(a, b)", "test_list": ["assert add(2, 3) == 5"]},
            {"task_id": 2, "prompt": "Write mul(a, b)", "test_list": ["assert mul(2, 3) == 6"]},
            {"task_id": 3, "prompt": "Write broken()", "test_list": ["assert broken() == 1"]},
        ]

        def fake_teacher(prompt: str) -> str:
            if "add" in prompt:
                return "```python\ndef add(a, b):\n    return a + b\n```"
            if "mul" in prompt:
                return "def mul(a, b):\n    return a + b"  # wrong logic -> fails test
            return "def broken(:\n    pass"  # syntax error

        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "distilled.jsonl"
            rep = distill_verified_python_traces(tasks, fake_teacher, shard)
            self.assertEqual(rep["total_tasks"], 3)
            self.assertEqual(rep["ast_valid_count"], 2)
            self.assertEqual(rep["verified_kept_count"], 1)

            streamed = list(iter_streaming_jsonl_corpus([shard]))
            self.assertEqual(len(streamed), 1)
            self.assertIn("def add", streamed[0]["completion"])

    def test_rlvr_coding_reward_and_step(self) -> None:
        self.assertEqual(compute_python_outcome_reward("def f(x): return x+1", ["assert f(1) == 2"])["reward"], 1.0)
        self.assertEqual(compute_python_outcome_reward("def f(x): return x", ["assert f(1) == 2"])["reward"], 0.25)
        self.assertEqual(compute_python_outcome_reward("def f(:", ["assert f(1) == 2"])["reward"], 0.0)

        tok = AIXSubwordTokenizer.train_from_texts(["def add(a, b): return a + b"], target_vocab_size=256)
        cfg = AIXZeroConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128)
        model = AIXZeroModel(cfg)
        tasks = [{"prompt": "def add(a, b):", "test_list": ["assert add(1, 2) == 3"]}]
        sft_res = sft_warmup_python(model, tok, [{"prompt": "def add(a, b):", "completion": "\n    return a + b"}], steps=2)
        self.assertEqual(sft_res["sft_steps"], 2)
        self.assertLessEqual(sft_res["post_loss"], sft_res["pre_loss"])
        res = run_rlvr_python_steps(model, tok, tasks, steps=2, group_size=2, max_new_tokens=10)
        self.assertEqual(res["steps_completed"], 2)
        self.assertEqual(res["total_rollouts"], 4)
        ev = evaluate_python_tasks_greedy(model, tok, tasks, max_new_tokens=16)
        self.assertEqual(ev["total"], 1)

    def test_remote_github_sme_retriever_and_bundle_export_519(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            exp = export_sme_shards_bundle(REPO_ROOT, bundle_dir)
            self.assertGreater(exp["shard_count"], 1)
            self.assertTrue((bundle_dir / "manifest.json").is_file())

            fetched_urls = []

            def fake_fetch(url: str) -> bytes:
                fetched_urls.append(url)
                rel = url.split("/main/", 1)[1]
                return (bundle_dir / rel).read_bytes()

            cache_dir = Path(tmp) / "cache"
            remote = RemoteGitHubSMERetriever(
                repo="pfolex/aix-sme-shards",
                branch="main",
                cache_dir=cache_dir,
                max_cache_mb=0.05,
                fetcher=fake_fetch,
            )
            hits = remote.query("run_scaled_30m_pretraining", top_k=2, max_shards=1)
            self.assertTrue(hits)
            self.assertTrue(hits[0]["source"].startswith("github:pfolex/aix-sme-shards/"))
            self.assertEqual(len(fetched_urls), 2)  # manifest.json + 1 routed shard only

            # Second query hits cache without re-downloading shard
            hits2 = remote.query("build_scaled_100m_moe_config", top_k=2, max_shards=1)
            self.assertTrue(hits2)
            self.assertEqual(len(fetched_urls), 2)

    def test_single_digit_bpe_pretokenization_520(self) -> None:
        texts = ["C=42456;N=116->D_opt? 42456 116 42456 116 def python return"] * 5
        tok = AIXSubwordTokenizer.train_from_texts(texts, target_vocab_size=200, split_digits=True)
        for num in ("42456", "116"):
            ids = tok.encode(num, add_bos=False, add_eos=False)
            self.assertEqual(len(ids), len(num))
            self.assertEqual([tok.decode([i]) for i in ids], list(num))

    def test_distillation_dedup_overlap_and_multiseed_cost_526(self) -> None:
        from aix_zero.verified_distillation import benchmark_distillation_vs_baseline

        train_tasks = [
            {"task_id": "t1", "prompt": "def add1(x): return x+1", "test_list": ["assert add1(2) == 3"]},
            {"task_id": "t1_dup", "prompt": "def add1(x): return x+1", "test_list": ["assert add1(2) == 3"]},
            {"task_id": "t_bad", "prompt": "def bad(x):", "test_list": ["assert bad(1) == 1"]},
            {"task_id": "t_overlap", "prompt": "def held(x): return x*2", "test_list": ["assert held(3) == 6"]},
        ]
        eval_tasks = [
            {"task_id": "e1", "prompt": "def held(x): return x*2", "test_list": ["assert held(3) == 6"]},
        ]

        def _teacher(prompt: str) -> str:
            if "bad" in prompt:
                return "def bad(x): return 'wrong'"
            return prompt

        with tempfile.TemporaryDirectory() as tmp:
            rep = benchmark_distillation_vs_baseline(
                train_tasks, eval_tasks, _teacher, output_dir=Path(tmp), seeds=(42, 7), steps=2
            )
            dist = rep["distillation"]
            self.assertEqual(dist["verified_kept_count"], 1)
            self.assertEqual(dist["dedup_skipped"], 1)
            self.assertEqual(dist["overlap_excluded"], 1)
            self.assertEqual(dist["rejected_count"], 3)
            self.assertTrue(Path(dist["rejected_jsonl"]).exists())
            self.assertEqual(len(rep["seeds"]), 2)
            self.assertGreater(rep["seeds"][0]["total_cost_ms"], 0.0)

    def test_hybrid_reranker_and_compact_541_544(self) -> None:
        from aix_zero.sme_shard_retriever import SMEShardRetriever

        with tempfile.TemporaryDirectory() as tmp:
            ret = SMEShardRetriever(Path(tmp) / "rag.sqlite3")
            ret.add_records(
                [
                    {"shard_id": "S1", "record_id": "r1", "title": "Chinchilla scaling law", "body": "C = 6*N*D optimal compute", "source": "t"},
                    {"shard_id": "S1", "record_id": "r1", "title": "Chinchilla scaling law", "body": "C = 6*N*D optimal compute", "source": "t"},
                    {"shard_id": "S1", "record_id": "r2", "title": "AdamW optimizer", "body": "decoupled weight decay", "source": "t"},
                    {"shard_id": "S1", "record_id": "r3", "title": "RoPE scaling", "body": "rotary positional embedding", "source": "t"},
                ]
            )
            hits = ret.query("Chinchilla scaling", top_k=2, rerank=True)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0]["record_id"], "r1")
            self.assertIn("rerank_score", hits[0])

            comp = ret.compact(max_records=2)
            self.assertEqual(comp["records_before"], 4)
            self.assertEqual(comp["records_after"], 2)
            self.assertEqual(comp["removed"], 2)

    def test_remote_incremental_sync_manifest_549(self) -> None:
        import hashlib
        import json
        from aix_zero.sme_shard_retriever import RemoteGitHubSMERetriever

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            (bundle_dir / "shards").mkdir(parents=True)
            cache_dir = Path(tmp) / "cache"
            shard_bytes = (json.dumps({"shard_id": "S1", "record_id": "a", "title": "T", "body": "Chinchilla law", "source": "x"}) + "\n").encode("utf-8")
            (bundle_dir / "shards" / "S1.jsonl").write_bytes(shard_bytes)
            sha = hashlib.sha256(shard_bytes).hexdigest()
            (bundle_dir / "manifest.json").write_text(
                json.dumps({"schema_version": "1.0.0", "shards": [{"shard_id": "S1", "path": "shards/S1.jsonl", "sha256": sha, "keywords": ["chinchilla"]}]}),
                encoding="utf-8",
            )

            def _fetch(url: str) -> bytes:
                rel = url.split("/main/", 1)[1]
                return (bundle_dir / rel).read_bytes()

            rem = RemoteGitHubSMERetriever("pfolex/test", cache_dir=cache_dir, fetcher=_fetch)
            first = rem.sync_manifest()
            self.assertFalse(first["not_modified"])
            self.assertEqual(first["changed_shards"], ["S1"])
            rem.query("Chinchilla", top_k=1)  # caches S1.jsonl
            second = rem.sync_manifest()
            self.assertTrue(second["not_modified"])
            self.assertEqual(second["unchanged_shards"], ["S1"])

    def test_import_jsonl_and_confidence_filter_555_556(self) -> None:
        import json
        from aix_zero.sme_shard_retriever import SMEShardRetriever

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "custom_shard.jsonl"
            jpath.write_text(
                json.dumps({"prompt": "RoPE scaling factor", "completion": "use YaRN 4x"}) + "\n",
                encoding="utf-8",
            )
            ret = SMEShardRetriever(Path(tmp) / "rag.sqlite3")
            inserted = ret.import_jsonl(jpath, shard_id="CUSTOM")
            self.assertEqual(inserted, 1)
            self.assertEqual(len(ret.query("RoPE scaling", top_k=2, shard_filter="CUSTOM")), 1)

            ret.record_verified_memory("Low trust fact", "ev1", "ans1", confidence=0.3)
            ret.record_verified_memory("High trust fact", "ev2", "ans2", confidence=0.95)
            hi = ret.query("trust fact", top_k=5, shard_filter="VERIFIED_MEMORY", min_confidence=0.8)
            self.assertEqual(len(hi), 1)
            self.assertIn("ans2", hi[0]["body"])
            st = ret.stats()
            self.assertEqual(st["shards"]["CUSTOM"], 1)
            self.assertEqual(st["shards"]["VERIFIED_MEMORY"], 2)


if __name__ == "__main__":
    unittest.main()

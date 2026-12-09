"""Unit and CLI tests for the 80-skill Multi-Domain Expertise Atlas (#605, #606)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aix_zero.expertise_atlas import (
    ALL_ATLAS_SKILLS,
    DISCIPLINES,
    build_expertise_atlas_rows,
    seed_expertise_atlas_shards,
)
from aix_zero.sme_shard_retriever import SMEShardRetriever, route_query_to_bins


class ExpertiseAtlasTests(unittest.TestCase):
    def test_two_forty_skills_and_disjoint_splits(self) -> None:
        self.assertEqual(len(DISCIPLINES), 24)
        self.assertEqual(len(ALL_ATLAS_SKILLS), 240)
        train_rows = build_expertise_atlas_rows("train", count=480, seed=202)
        eval_rows = build_expertise_atlas_rows("heldout_eval", count=240, seed=8888)
        self.assertEqual({(r["discipline"], r["skill"]) for r in eval_rows}, set(ALL_ATLAS_SKILLS))
        train_text = " ".join(r["prompt"] + " " + r["completion"] for r in train_rows)
        for tag in ("alpha", "omega", "delta", "kappa", "sigma", "gamma", "zeta", "theta", "lambda", "tau"):
            self.assertNotIn(f"={tag}", train_text)
            self.assertNotIn(f'"{tag}"', train_text)

    def test_seed_two_forty_atlas_shards_and_memory_tools(self) -> None:
        from aix_zero.sme_shard_retriever import compress_prompt_history, pack_context_shards
        from aix_zero.bpe_tokenizer import AIXSubwordTokenizer

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "atlas.sqlite3"
            inserted = seed_expertise_atlas_shards(db_path)
            self.assertEqual(inserted, 240)
            store = SMEShardRetriever(db_path)
            hits = store.query("physics_engineering newton_force", top_k=3)
            self.assertGreaterEqual(len(hits), 1)
            # #607, #623, #633, #650, #660: Bin-scoped routing isolates domain shards across all 24 disciplines
            self.assertEqual(route_query_to_bins("Fix python AST operator bug", store.list_shards()), ["atlas_code_ast"])
            self.assertEqual(route_query_to_bins("Compute calculus derivative df/dx", store.list_shards()), ["atlas_math_calculus"])
            self.assertEqual(route_query_to_bins("Check http tls rtt latency", store.list_shards()), ["atlas_networking_http"])
            self.assertEqual(route_query_to_bins("Compute matrix dot_product", store.list_shards()), ["atlas_linear_algebra"])
            self.assertEqual(route_query_to_bins("Compute raft consensus partition", store.list_shards()), ["atlas_distributed_systems"])
            self.assertEqual(route_query_to_bins("Check tlb syscall page_offset", store.list_shards()), ["atlas_operating_systems"])
            self.assertEqual(route_query_to_bins("Compute rsa hmac modular", store.list_shards()), ["atlas_cryptography_math"])
            self.assertEqual(route_query_to_bins("Compute sgd epoch warmup", store.list_shards()), ["atlas_machine_learning"])
            self.assertEqual(route_query_to_bins("Analyze codon kmer bioinformatics", store.list_shards()), ["atlas_bioinformatics"])
            # #661: Synonym expansion maps "latency" -> "rtt"
            syn_hits = store.query("latency", shard_filters=["atlas_networking_http"], top_k=2)
            self.assertGreaterEqual(len(syn_hits), 1)
            routed_res = store.query_routed("Compute physics force from mass", top_k=3, max_per_shard=2)
            self.assertEqual(routed_res["routed_bins"], ["atlas_physics_engineering"])
            self.assertLessEqual(len(routed_res["hits"]), 2)
            self.assertTrue(all(h["shard_id"] == "atlas_physics_engineering" for h in routed_res["hits"]))

            # #634: Phrase-boosted rerank favors exact bigram match
            store.add_records([
                {"shard_id": "custom", "record_id": "bg1", "title": "other", "body": "raft consensus quorum rule"},
                {"shard_id": "custom", "record_id": "bg2", "title": "other", "body": "quorum raft split"},
            ])
            bg_hits = store.query("raft consensus", shard_filters=["custom"], top_k=2, rerank=True)
            self.assertEqual(bg_hits[0]["record_id"], "bg1")

            # #622: Priority shard packing respects token budget and deduplicates
            tok = AIXSubwordTokenizer.train_from_texts(["physics force mass derivative net"])
            packed_ctx, packed_lines = pack_context_shards(
                [
                    {"shard_id": "s1", "body": "low conf rule\nProvenance: {\"confidence\": 0.4}", "score": 1.0},
                    {"shard_id": "s2", "body": "high conf rule\nProvenance: {\"confidence\": 0.95}", "score": 1.0},
                    {"shard_id": "s2_dup", "body": "high conf rule\nProvenance: {\"confidence\": 0.95}", "score": 0.9},
                ],
                tok,
                max_prompt_tokens=256,
                query_text="Q?",
            )
            self.assertTrue(packed_ctx.startswith("[SME_SHARD_CONTEXT]"))
            self.assertEqual(len(packed_lines), 2)
            self.assertIn("high conf rule", packed_lines[0])

            # #649: compress_prompt_history keeps recent turns within token budget
            kept = compress_prompt_history(
                ["old turn one with extra words", "old turn two", "recent turn A", "recent turn B"],
                tok,
                max_tokens=90,
                keep_recent=2,
            )
            self.assertGreaterEqual(len(kept), 1)
            self.assertEqual(kept[-1], "recent turn B")

            # #624: Confidence-weighted dedup & prune_stale_memory
            store.record_verified_memory("q_stale", "ev", "ans1", confidence=0.3)
            store.record_verified_memory("q_good", "ev", "ans2", confidence=0.9)
            store.record_verified_memory("q_good", "ev", "ans2", confidence=0.95)
            pruned = store.prune_stale_memory(min_confidence=0.5)
            self.assertGreaterEqual(pruned, 1)
            mem_hits = store.query("q_good", shard_filters=["VERIFIED_MEMORY"], top_k=5)
            self.assertEqual(len(mem_hits), 1)

            # #614: Verify --routed-bins + --lora-bin-dir hot-swaps matching bin adapter in chat CLI
            from aix_zero.benchmark_baseline import load_v11
            from aix_zero.int4_quantization import BinLoRAAdapterBank, apply_int4_lora, extract_int4_lora_state
            base_m, _ = load_v11(Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"))
            apply_int4_lora(base_m, group_size=32, rank=8, alpha=16.0)
            bank = BinLoRAAdapterBank()
            bank.register_bin("atlas_physics_engineering", extract_int4_lora_state(base_m))
            bin_dir = Path(tmp) / "lora_bins"
            bank.save_bin("atlas_physics_engineering", bin_dir / "atlas_physics_engineering.safetensors")
            proc_chat = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "chat",
                    "--prompt",
                    "Q:Physics: Compute force from mass?",
                    "--int4",
                    "--routed-bins",
                    "--lora-bin-dir",
                    str(bin_dir),
                    "--rag-db",
                    str(db_path),
                    "--max-new-tokens",
                    "12",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_chat.returncode, 0, msg=proc_chat.stderr)
            chat_out = json.loads(proc_chat.stdout)
            self.assertEqual(chat_out["routed_bins"], ["atlas_physics_engineering"])
            self.assertEqual(chat_out["active_lora_bin"], "atlas_physics_engineering")

    def test_expertise_atlas_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "atlas"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aix_zero.aix_ctl",
                    "expertise-atlas",
                    "--tier",
                    "tiny",
                    "--steps",
                    "2",
                    "--batch-size",
                    "4",
                    "--train-count",
                    "240",
                    "--eval-count",
                    "24",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=150,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["skills_count"], 240)
            self.assertEqual(set(rep["eval_after_alu"]["per_discipline"].keys()), set(DISCIPLINES))
            self.assertTrue(Path(rep["checkpoint_path"]).exists())


if __name__ == "__main__":
    unittest.main()

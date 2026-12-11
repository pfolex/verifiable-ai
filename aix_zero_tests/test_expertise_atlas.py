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
    def test_one_thousand_three_hundred_twenty_skills_and_disjoint_splits(self) -> None:
        self.assertEqual(len(DISCIPLINES), 132)
        self.assertEqual(len(ALL_ATLAS_SKILLS), 1320)
        train_rows = build_expertise_atlas_rows("train", count=2640, seed=202)
        eval_rows = build_expertise_atlas_rows("heldout_eval", count=1320, seed=8888)
        self.assertEqual({(r["discipline"], r["skill"]) for r in eval_rows}, set(ALL_ATLAS_SKILLS))
        # Stratified eval_count=132 covers all 132 disciplines evenly
        eval_132 = build_expertise_atlas_rows("heldout_eval", count=132, seed=8888)
        self.assertEqual(len({r["discipline"] for r in eval_132}), 132)
        from aix_zero.expertise_atlas import verify_atlas_candidate
        self.assertGreater(
            verify_atlas_candidate("m=6; a=4", "<think>6*4=24</think><ans>24</ans>", "physics_engineering"),
            verify_atlas_candidate("m=6; a=4", "<think>99*99=9801</think><ans>9801</ans>", "physics_engineering"),
        )
        self.assertGreater(
            verify_atlas_candidate("m=18; a=6", "<think>18*6=108</think><ans>108</ans>", "physics_engineering"),
            verify_atlas_candidate("m=18; a=6", "<think>18*6=108;108=180</think><ans>180</ans>", "physics_engineering"),
        )
        self.assertGreater(
            verify_atlas_candidate("p=17; q=12; c=68", "<think>fin:17*12=204;204-68=136</think><ans>136</ans>", "finance_ops"),
            verify_atlas_candidate("p=17; q=12; c=68", "<think>fin:17*12=204;204-68=136;136-2=134</think><ans>134</ans>", "finance_ops"),
        )
        self.assertGreater(
            verify_atlas_candidate("state=READY", "<think>READY</think><ans>READY</ans>", "systems_dag"),
            verify_atlas_candidate("state=READY", "<think>NOPE</think><ans>NOPE</ans>", "systems_dag"),
        )
        self.assertGreater(
            verify_atlas_candidate("def f():", "<think>ast</think><ans>x = 1</ans>", "opus_coding_parity"),
            verify_atlas_candidate("def f():", "<think>ast</think><ans>def (:</ans>", "opus_coding_parity"),
        )
        from aix_zero.expertise_atlas import verify_python_code_execution
        self.assertTrue(verify_python_code_execution("def add(a, b):\n    return a + b", ["assert add(2, 3) == 5"]))
        self.assertFalse(verify_python_code_execution("def add(a, b):\n    return a - b", ["assert add(2, 3) == 5"]))
        from aix_zero.expertise_atlas import verify_aime_integer_answer, verify_unified_diff_patch
        self.assertTrue(verify_aime_integer_answer("042"))
        self.assertFalse(verify_aime_integer_answer("1000"))
        self.assertTrue(verify_unified_diff_patch("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"))
        train_text = " ".join(r["prompt"] + " " + r["completion"] for r in train_rows)
        for tag in ("alpha", "omega", "delta", "kappa", "sigma", "gamma", "zeta", "theta", "lambda", "tau"):
            self.assertNotIn(f"={tag}", train_text)
            self.assertNotIn(f'"{tag}"', train_text)

    def test_seed_one_thousand_three_hundred_twenty_atlas_shards_and_memory_tools(self) -> None:
        from aix_zero.sme_shard_retriever import compress_prompt_history, pack_context_shards
        from aix_zero.bpe_tokenizer import AIXSubwordTokenizer

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "atlas.sqlite3"
            inserted = seed_expertise_atlas_shards(db_path)
            self.assertEqual(inserted, 1320)
            store = SMEShardRetriever(db_path)
            counts = store.list_shard_counts()
            self.assertEqual(len(counts), 132)
            self.assertEqual(sum(counts.values()), 1320)
            self.assertEqual(len(store.list_disciplines()), 132)
            self.assertEqual(store.deduplicate_all_shards(), 0)
            batch_res = store.batch_query_routed(["Compute nash payoff", "Check seismic strata"], top_k=2)
            self.assertEqual(batch_res[0]["routed_bins"], ["atlas_game_theory"])
            self.assertEqual(batch_res[1]["routed_bins"], ["atlas_geology_earth"])
            exp_n = store.export_jsonl(Path(tmp) / "export.jsonl", shard_id="atlas_aerospace_orbital")
            self.assertEqual(exp_n, 10)
            self.assertFalse(store.vacuum_if_needed(max_freelist_ratio=0.15))
            disc_hits = store.search_by_discipline("thermodynamics", "carnot", top_k=2)
            self.assertGreaterEqual(len(disc_hits), 1)
            self.assertEqual(disc_hits[0]["shard_id"], "atlas_thermodynamics")
            hits = store.query("physics_engineering newton_force", top_k=3)
            self.assertGreaterEqual(len(hits), 1)
            # #607-#670: Bin-scoped routing isolates domain shards across all 28 disciplines
            self.assertIn("atlas_code_ast", route_query_to_bins("Fix python AST operator bug", store.list_shards()))
            self.assertEqual(route_query_to_bins("Compute calculus derivative df/dx", store.list_shards()), ["atlas_math_calculus"])
            self.assertEqual(route_query_to_bins("Check http tls rtt latency", store.list_shards()), ["atlas_networking_http"])
            self.assertEqual(route_query_to_bins("Compute matrix dot_product", store.list_shards()), ["atlas_linear_algebra"])
            self.assertEqual(route_query_to_bins("Compute raft gossip partition", store.list_shards()), ["atlas_distributed_systems"])
            self.assertEqual(route_query_to_bins("Check tlb syscall page_offset", store.list_shards()), ["atlas_operating_systems"])
            self.assertEqual(route_query_to_bins("Compute rsa hmac modular", store.list_shards()), ["atlas_cryptography_math"])
            self.assertEqual(route_query_to_bins("Compute sgd epoch warmup", store.list_shards()), ["atlas_machine_learning"])
            self.assertEqual(route_query_to_bins("Analyze codon kmer bioinformatics", store.list_shards()), ["atlas_bioinformatics"])
            self.assertEqual(route_query_to_bins("Apply hadamard qubit cnot", store.list_shards()), ["atlas_quantum_computing"])
            self.assertEqual(route_query_to_bins("Compute shannon huffman mutual_info", store.list_shards()), ["atlas_information_theory"])
            # #661: Synonym expansion maps "latency" -> "rtt"
            syn_hits = store.query("latency", shard_filters=["atlas_networking_http"], top_k=2)
            self.assertGreaterEqual(len(syn_hits), 1)
            self.assertEqual(store.prune_old_records(max_per_shard=8), 132 * 2)
            self.assertEqual(store.compact_all_shards(), {"deduplicated": 0, "vacuumed": 1})
            self.assertGreater(store.estimate_sqlite_shard_disk_mb()["total_disk_mb"], 0.0)
            self.assertGreater(store.estimate_shard_compression_ratio()["raw_to_disk_ratio"], 0.0)
            from aix_zero.expertise_atlas import estimate_atlas_shard_footprint
            self.assertEqual(estimate_atlas_shard_footprint(db_path)["skills"], 1320)
            self.assertEqual(route_query_to_bins("Compute aix_self_optimize diff_scope_ok", store.list_shards()), ["atlas_aix_self_optimize"])
            self.assertEqual(route_query_to_bins("Compute kv_memory_math kv_1b_saved", store.list_shards()), ["atlas_kv_memory_math"])
            self.assertEqual(route_query_to_bins("Compute quantization_systems pack_nibble", store.list_shards()), ["atlas_quantization_systems"])
            self.assertEqual(route_query_to_bins("Compute parallel_ci_scheduling lpt_straggler", store.list_shards()), ["atlas_parallel_ci_scheduling"])
            self.assertEqual(route_query_to_bins("Compute self_distillation pass2_gain", store.list_shards()), ["atlas_self_distillation"])
            self.assertEqual(route_query_to_bins("Compute speculative_decoding kv_rollback", store.list_shards()), ["atlas_speculative_decoding"])
            self.assertEqual(route_query_to_bins("Compute moe_routing_opt topk_flops", store.list_shards()), ["atlas_moe_routing_opt"])
            self.assertEqual(route_query_to_bins("Compute hunk_delta worktree_iso", store.list_shards()), ["atlas_ast_patch_synthesis"])
            self.assertEqual(route_query_to_bins("Compute kv_q8_err kv_ratio_8b", store.list_shards()), ["atlas_kv_compression_opt"])
            self.assertEqual(route_query_to_bins("Compute early_stop_ok tier_deduce", store.list_shards()), ["atlas_reasoning_budget_opt"])
            self.assertEqual(route_query_to_bins("Compute alu_steps ground_ratio", store.list_shards()), ["atlas_symbolic_verification"])
            self.assertEqual(route_query_to_bins("Compute simd_tile blas_gflops", store.list_shards()), ["atlas_hardware_aware_kernels"])
            self.assertEqual(route_query_to_bins("Compute enc_layers dec_layers", store.list_shards()), ["atlas_aix_codebase_arch"])
            self.assertEqual(route_query_to_bins("Compute infer_mode gil_avoid", store.list_shards()), ["atlas_python_perf_opt"])
            self.assertEqual(route_query_to_bins("Compute fn_lines cyclo_comp", store.list_shards()), ["atlas_ast_refactoring"])
            self.assertEqual(route_query_to_bins("Compute straggler_pct lpt_order", store.list_shards()), ["atlas_ci_bottleneck_diagnosis"])
            self.assertEqual(route_query_to_bins("Compute worktree_ms pr_gated", store.list_shards()), ["atlas_auto_patch_verification"])
            self.assertEqual(route_query_to_bins("Compute round_delta replay_mix", store.list_shards()), ["atlas_iterative_distill_opt"])
            self.assertEqual(route_query_to_bins("Compute ctx_32b headroom_tok", store.list_shards()), ["atlas_kv_streaming_32b"])
            self.assertEqual(route_query_to_bins("Compute nibble_pack arena_reuse", store.list_shards()), ["atlas_tensor_memory_layout"])
            self.assertEqual(route_query_to_bins("Compute brier_score ece_bins", store.list_shards()), ["atlas_self_eval_calibration"])
            self.assertEqual(route_query_to_bins("Compute subgoal_cnt crit_path", store.list_shards()), ["atlas_multi_step_planning"])
            self.assertEqual(route_query_to_bins("Compute ctx_64b stream_tok_s", store.list_shards()), ["atlas_kv_streaming_64b"])
            self.assertEqual(route_query_to_bins("Compute forbid_chk hunk_scope", store.list_shards()), ["atlas_code_patch_safety"])
            self.assertEqual(route_query_to_bins("Compute ddp_allreduce pipe_bubble", store.list_shards()), ["atlas_distributed_training"])
            self.assertEqual(route_query_to_bins("Compute gqa_ratio sdpa_mem", store.list_shards()), ["atlas_attention_mechanisms"])
            self.assertEqual(route_query_to_bins("Compute ctx_128b tok_s_128b", store.list_shards()), ["atlas_kv_streaming_128b"])
            self.assertEqual(route_query_to_bins("Compute simd_width fma_ops", store.list_shards()), ["atlas_compiler_vectorization"])
            self.assertEqual(route_query_to_bins("Compute ctx_256b tok_s_256b", store.list_shards()), ["atlas_kv_streaming_256b"])
            self.assertEqual(route_query_to_bins("Compute pruned_toks keep_ratio", store.list_shards()), ["atlas_prompt_compression"])
            self.assertEqual(route_query_to_bins("Compute k_cands tie_break", store.list_shards()), ["atlas_verifier_reranking"])
            self.assertEqual(route_query_to_bins("Compute safetensor_b lazy_map", store.list_shards()), ["atlas_checkpoint_sharding"])
            self.assertEqual(route_query_to_bins("Compute ctx_512b tok_s_512b", store.list_shards()), ["atlas_kv_streaming_512b"])
            self.assertEqual(route_query_to_bins("Compute arg_bind fallback_id", store.list_shards()), ["atlas_tool_use_planning"])
            self.assertEqual(route_query_to_bins("Compute stmt_cnt lint_clean", store.list_shards()), ["atlas_code_synthesis_ast"])
            self.assertEqual(route_query_to_bins("Compute fermat_phi legendre_sym", store.list_shards()), ["atlas_math_olympiad_nt"])
            self.assertEqual(route_query_to_bins("Compute err_loc alu_fix", store.list_shards()), ["atlas_self_critique_loop"])
            self.assertIn("atlas_memory_arena_opt", route_query_to_bins("Compute slab_cnt frag_pct", store.list_shards()))
            self.assertEqual(route_query_to_bins("Compute moe_top2 hot_bin", store.list_shards()), ["atlas_sparse_moe_routing"])
            self.assertEqual(route_query_to_bins("Compute jobs_n omp_pin", store.list_shards()), ["atlas_ci_parallel_scaling"])
            self.assertEqual(route_query_to_bins("Compute ctx_1t tb_saved_1t", store.list_shards()), ["atlas_kv_streaming_1t"])
            self.assertEqual(route_query_to_bins("Compute humaneval_ok gpqa_acc", store.list_shards()), ["atlas_opus_benchmark_eval"])
            self.assertEqual(route_query_to_bins("Compute merge_w fp16_bin", store.list_shards()), ["atlas_lora_adapter_fusion"])
            self.assertEqual(route_query_to_bins("Compute delta_ci_s pass_streak", store.list_shards()), ["atlas_self_history_tracking"])
            self.assertEqual(route_query_to_bins("Compute ctx_2t tb_saved_2t", store.list_shards()), ["atlas_kv_streaming_2t"])
            self.assertEqual(route_query_to_bins("Compute strip_tag alu_hit_pct", store.list_shards()), ["atlas_alu_prefix_repair"])
            self.assertIn("atlas_best_of_k_rerank", route_query_to_bins("Compute tie_break_k rerank_gain", store.list_shards()))
            self.assertEqual(route_query_to_bins("Compute acc_before gain_delta", store.list_shards()), ["atlas_self_eval_metrics"])
            self.assertEqual(route_query_to_bins("Compute bench_before pass_flip", store.list_shards()), ["atlas_closed_loop_bench"])
            self.assertIn("atlas_ast_hotpath_opt", route_query_to_bins("Compute infer_mode_n wall_saved_s", store.list_shards()))
            self.assertEqual(route_query_to_bins("Compute ctx_4t fp32_tb_4t", store.list_shards()), ["atlas_kv_streaming_4t"])
            self.assertEqual(route_query_to_bins("Compute opus_gap parity_pct", store.list_shards()), ["atlas_opus_reasoning_eval"])
            self.assertEqual(route_query_to_bins("Compute lhs_ok reject_bogus", store.list_shards()), ["atlas_alu_verify_rerank"])
            self.assertEqual(route_query_to_bins("Compute ctx_8t fp32_tb_8t", store.list_shards()), ["atlas_kv_streaming_8t"])
            self.assertEqual(route_query_to_bins("Compute audit_find_n teach_score", store.list_shards()), ["atlas_self_teach_curriculum"])
            self.assertEqual(route_query_to_bins("Compute swe_fix_pct parity_gap", store.list_shards()), ["atlas_opus_coding_parity"])
            self.assertEqual(route_query_to_bins("Compute ctx_op_ok bogus_id_rej", store.list_shards()), ["atlas_step_provenance_check"])
            self.assertEqual(route_query_to_bins("Compute ctx_16t fp32_tb_16t", store.list_shards()), ["atlas_kv_streaming_16t"])
            self.assertEqual(route_query_to_bins("Compute audit_src_n rollback_guard", store.list_shards()), ["atlas_auto_teach_loop"])
            self.assertEqual(route_query_to_bins("Compute step2_acc gsm_hard_ok", store.list_shards()), ["atlas_opus_multistep_bench"])
            self.assertIn("atlas_symbolic_algebra", route_query_to_bins("Compute poly_eval vieta_sum", store.list_shards()))
            self.assertIn("atlas_number_theory_olympiad", route_query_to_bins("Compute mod_pow totient_phi", store.list_shards()))
            self.assertIn("atlas_differential_equations", route_query_to_bins("Compute euler_step ode_slope", store.list_shards()))
            self.assertIn("atlas_convex_analysis", route_query_to_bins("Compute grad_step hessian_pos", store.list_shards()))
            self.assertIn("atlas_bayesian_inference", route_query_to_bins("Compute bayes_post mcmc_acc", store.list_shards()))
            self.assertIn("atlas_stochastic_processes", route_query_to_bins("Compute markov_p martingale_e", store.list_shards()))
            self.assertIn("atlas_python_stdlib_mastery", route_query_to_bins("Compute itertools_n heapq_topk", store.list_shards()))
            self.assertIn("atlas_python_async_concurrency", route_query_to_bins("Compute asyncio_gather backpressure", store.list_shards()))
            self.assertIn("atlas_python_typing_generics", route_query_to_bins("Compute typevar_t typed_dict", store.list_shards()))
            self.assertIn("atlas_rust_ownership_borrow", route_query_to_bins("Compute borrow_ref arc_sync", store.list_shards()))
            self.assertIn("atlas_query_plan_opt", route_query_to_bins("Compute seq_scan pred_push", store.list_shards()))
            self.assertIn("atlas_raft_paxos_quorum", route_query_to_bins("Compute quorum_n raft_term", store.list_shards()))
            self.assertEqual(route_query_to_bins("Compute automata_formal myhill_nerode", store.list_shards()), ["atlas_automata_formal"])
            self.assertIn("atlas_numerical_analysis", route_query_to_bins("Compute numerical_analysis horner_eval", store.list_shards()))
            self.assertIn("atlas_cryptography", route_query_to_bins("Compute caesar_shift xor_pad", store.list_shards()))
            self.assertEqual(route_query_to_bins("Compute const_fold reg_color_k", store.list_shards()), ["atlas_compiler_theory"])
            tok_q = AIXSubwordTokenizer.train_from_texts(["dijkstra kruskal max_flow"], target_vocab_size=128)
            qp = store.query_with_context_pack("kruskal", tok_q, max_prompt_tokens=256, top_k=2)
            self.assertEqual(qp["routed_bins"], ["atlas_graph_algorithms"])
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

            # #614, #664: Verify BinLoRAAdapterBank + query_routed hot-swaps matching bin adapter in-process (fast CI)
            from aix_zero.architecture import AIXZeroModel
            from aix_zero.int4_quantization import BinLoRAAdapterBank, apply_int4_lora, extract_int4_lora_state, quantize_aix_model_int4
            from aix_zero.scaled_pretraining import build_tiny_ci_config
            base_m = AIXZeroModel(build_tiny_ci_config(vocab_size=128, max_seq_len=128))
            quantize_aix_model_int4(base_m, group_size=32)
            apply_int4_lora(base_m, group_size=32, rank=4, alpha=8.0)
            bank = BinLoRAAdapterBank()
            bank.register_bin("atlas_physics_engineering", extract_int4_lora_state(base_m))
            bin_dir = Path(tmp) / "lora_bins"
            bank.save_bin("atlas_physics_engineering", bin_dir / "atlas_physics_engineering.safetensors")
            bank2 = BinLoRAAdapterBank()
            bank2.load_bin("atlas_physics_engineering", bin_dir / "atlas_physics_engineering.safetensors", lazy=True)
            rr = store.query_routed("Q:Physics: Compute force from mass?", top_k=2)
            target_bin = next((b for b in rr["routed_bins"] if b in bank2.list_bins()), None)
            act = bank2.activate_bin(base_m, target_bin)
            self.assertEqual(rr["routed_bins"], ["atlas_physics_engineering"])
            self.assertEqual(act["active_bin"], "atlas_physics_engineering")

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
                    "32",
                    "--eval-count",
                    "132",
                    "--eval-max-tokens",
                    "16",
                    "--fast-eval",
                    "--skip-eval-before",
                    "--self-improve",
                    "--self-improve-steps",
                    "1",
                    "--self-improve-top-k",
                    "2",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=150,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["skills_count"], 1320)
            self.assertIn("self_improve_report", rep)
            self.assertIn("eval_after_self_improve", rep)
            from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
            from aix_zero.expertise_atlas import evaluate_expertise_atlas, run_iterative_self_improvement, run_self_distillation_step, run_self_improve_curriculum, select_weakest_disciplines, train_self_distilled_bin_loras
            m_tiny = AIXZeroModel(AIXZeroConfig(vocab_size=160, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=128))
            tok_tiny = AIXSubwordTokenizer.train_from_texts(["m=2; a=3 <think>2*3=6</think><ans>6</ans>"], target_vocab_size=160)
            sd_res = run_self_distillation_step(m_tiny, tok_tiny, build_expertise_atlas_rows("train", count=2, seed=1), max_new_tokens=8, n_samples=1, steps=1)
            self.assertIn("verified_traces", sd_res)
            bat_eval = evaluate_expertise_atlas(m_tiny, tok_tiny, build_expertise_atlas_rows("heldout_eval", count=4, seed=2), max_new_tokens=6, inflight_alu=False, batch_size=2)
            self.assertEqual(bat_eval["total"], 4)
            weak = select_weakest_disciplines(rep["eval_after_alu"], top_k=3)
            self.assertEqual(len(weak), 3)
            it_res = run_iterative_self_improvement(m_tiny, tok_tiny, build_expertise_atlas_rows("heldout_eval", count=2, seed=3), rounds=1, top_k_weak=1, distill_steps=1)
            self.assertEqual(len(it_res["rounds"]), 1)
            cur_res = run_self_improve_curriculum(m_tiny, tok_tiny, weak[:1], steps=2)
            self.assertEqual(cur_res["steps"], 2)
            sd_lora = train_self_distilled_bin_loras(m_tiny, tok_tiny, ["physics_engineering"], steps_per_bin=1, distill_steps=1)
            self.assertIn("atlas_physics_engineering", sd_lora["bins"])
            self.assertTrue(rep["eval_before"].get("skipped"))
            self.assertEqual(set(rep["eval_after_alu"]["per_discipline"].keys()), set(DISCIPLINES))
            self.assertTrue(Path(rep["checkpoint_path"]).exists())


if __name__ == "__main__":
    unittest.main()

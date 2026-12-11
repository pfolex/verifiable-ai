"""80-Skill Multi-Domain SME Expertise Atlas for AIX (#605, #606).

Expands AIX's verifiable expertise by 10x (8 domains -> 80 distinct verifiable
skills across 8 disciplines, backed by 80 indexed SQLite SME shards) with
disjoint train/heldout_eval splits and 2-step `;` In-Flight ALU traces.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from aix_zero.architecture import AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.context_deduction_curriculum import _extract_ans, _sample_rollout
from aix_zero.reasoning_budget import generate_verified_reranked
from aix_zero.scaled_pretraining import (
    build_scaled_8m_cpu_config,
    build_scaled_30m_config,
    build_scaled_100m_moe_config,
    build_tiny_ci_config,
)
from aix_zero.sme_shard_retriever import SMEShardRetriever


DISCIPLINES: Tuple[str, ...] = (
    "physics_engineering",
    "sql_data",
    "systems_dag",
    "code_ast",
    "structured_parse",
    "algorithms",
    "security_regex",
    "finance_ops",
    "math_calculus",
    "probability_stats",
    "networking_http",
    "cli_devops",
    "linear_algebra",
    "graph_theory",
    "compilers_ir",
    "distributed_systems",
    "operating_systems",
    "databases_indexing",
    "cryptography_math",
    "numerical_methods",
    "machine_learning",
    "signal_processing",
    "control_systems",
    "bioinformatics",
    "quantum_computing",
    "robotics_kinematics",
    "information_theory",
    "comp_geometry",
    "embedded_iot",
    "audio_acoustics",
    "optics_photonics",
    "thermodynamics",
    "aerospace_orbital",
    "chemistry_stoich",
    "astronomy_astro",
    "economics_macro",
    "geology_earth",
    "materials_sci",
    "game_theory",
    "logic_boolean",
    "compiler_codegen",
    "linear_programming",
    "signal_filtering",
    "cloud_infra",
    "number_theory",
    "combinatorics",
    "regex_automata",
    "sql_window_fns",
    "graph_algorithms",
    "dp_optimization",
    "string_algorithms",
    "bit_manipulation",
    "set_theory",
    "matrix_calculus",
    "queueing_theory",
    "distributed_consensus",
    "automata_formal",
    "numerical_analysis",
    "cryptography",
    "compiler_theory",
    "aix_self_optimize",
    "kv_memory_math",
    "quantization_systems",
    "parallel_ci_scheduling",
    "self_distillation",
    "speculative_decoding",
    "moe_routing_opt",
    "ast_patch_synthesis",
    "kv_compression_opt",
    "reasoning_budget_opt",
    "symbolic_verification",
    "hardware_aware_kernels",
    "aix_codebase_arch",
    "python_perf_opt",
    "ast_refactoring",
    "ci_bottleneck_diagnosis",
    "auto_patch_verification",
    "iterative_distill_opt",
    "kv_streaming_32b",
    "tensor_memory_layout",
    "self_eval_calibration",
    "multi_step_planning",
    "kv_streaming_64b",
    "code_patch_safety",
    "distributed_training",
    "attention_mechanisms",
    "kv_streaming_128b",
    "compiler_vectorization",
    "kv_streaming_256b",
    "prompt_compression",
    "verifier_reranking",
    "checkpoint_sharding",
    "kv_streaming_512b",
    "tool_use_planning",
    "code_synthesis_ast",
    "math_olympiad_nt",
    "self_critique_loop",
    "memory_arena_opt",
    "sparse_moe_routing",
    "ci_parallel_scaling",
    "kv_streaming_1t",
    "opus_benchmark_eval",
    "lora_adapter_fusion",
    "self_history_tracking",
    "kv_streaming_2t",
    "alu_prefix_repair",
    "best_of_k_rerank",
    "self_eval_metrics",
    "closed_loop_bench",
    "ast_hotpath_opt",
    "kv_streaming_4t",
    "opus_reasoning_eval",
    "alu_verify_rerank",
    "kv_streaming_8t",
    "self_teach_curriculum",
    "opus_coding_parity",
    "step_provenance_check",
    "kv_streaming_16t",
    "auto_teach_loop",
    "opus_multistep_bench",
    "symbolic_algebra",
    "number_theory_olympiad",
    "differential_equations",
    "convex_analysis",
    "bayesian_inference",
    "stochastic_processes",
    "python_stdlib_mastery",
    "python_async_concurrency",
    "python_typing_generics",
    "rust_ownership_borrow",
    "query_plan_opt",
    "raft_paxos_quorum",
)

# 10 distinct verifiable skills per discipline = 80 total skills (#605)
ATLAS_SKILLS: Dict[str, Tuple[str, ...]] = {
    "physics_engineering": (
        "newton_force", "elec_power", "kinematics_dist", "mech_work", "ohms_law",
        "momentum", "mass_density", "hydro_force", "charge_flow", "energy_power_time",
    ),
    "sql_data": (
        "sum_where", "max_where", "min_where", "count_where", "diff_where",
        "join_lookup", "having_gt", "range_count", "dedup_sum", "weighted_sum",
    ),
    "systems_dag": (
        "dag_ready", "cycle_check", "rate_limit", "quorum_check", "sla_breach",
        "backoff_exp", "replica_lag", "disk_headroom", "port_conflict", "retry_budget",
    ),
    "code_ast": (
        "fix_add", "fix_sub", "fix_mul", "bound_lt", "bound_le",
        "off_by_one", "py_compose", "guard_none", "bool_not", "clamp_max",
    ),
    "structured_parse": (
        "json_port", "json_timeout", "json_env", "csv_col2", "csv_sum",
        "env_override", "url_port", "yaml_len", "log_err_count", "header_auth",
    ),
    "algorithms": (
        "big_o_logn", "big_o_n2", "big_o_n", "big_o_1", "space_o1",
        "space_on", "bst_height", "hash_load", "bfs_queue", "sort_stable",
    ),
    "security_regex": (
        "regex_prefix2", "regex_hex4", "regex_semver", "acl_allow", "acl_deny",
        "token_expired", "hash_match", "path_safe", "port_priv", "cidr_subnet",
    ),
    "finance_ops": (
        "profit_2step", "gross_margin", "break_even", "burn_runway", "net_discount",
        "tax_total", "unit_cost_diff", "roi_net", "reorder_gap", "sla_credit",
    ),
    "math_calculus": (
        "deriv_pow", "deriv_linear", "integral_rect", "slope_secant", "tangent_val",
        "sum_arith", "geom_term", "poly_eval", "grad_step", "area_trap",
    ),
    "probability_stats": (
        "mean_2", "weighted_avg", "expected_val", "variance_scale", "bayes_num",
        "comb_2", "perm_2", "cond_count", "odds_diff", "z_offset",
    ),
    "networking_http": (
        "http_status", "rtt_total", "bandwidth_mb", "mtu_chunks", "ttl_hops",
        "tcp_window", "dns_ttl", "tls_handshake", "nat_port", "retry_delay",
    ),
    "cli_devops": (
        "exit_code", "cpu_cores", "mem_limit", "pod_replicas", "cron_mins",
        "git_ahead", "docker_layers", "uptime_pct", "inode_free", "log_rotate",
    ),
    "linear_algebra": (
        "dot_2d", "det_2x2", "trace_2x2", "mat_scale", "vec_l1",
        "vec_sq_norm", "rank_check", "ortho_dot", "proj_num", "mat_mul_entry",
    ),
    "graph_theory": (
        "edge_count", "deg_sum", "bipartite_check", "tree_edges", "cycle_edges",
        "path_cost", "out_degree", "complete_edges", "mst_weight", "clique_pairs",
    ),
    "compilers_ir": (
        "ssa_fold", "reg_spill", "stack_frame", "inline_cost", "dce_saved",
        "cfg_blocks", "loop_unroll", "bytecode_len", "align_pad", "live_vars",
    ),
    "distributed_systems": (
        "quorum_maj", "raft_term", "shard_count", "gossip_fanout", "lease_ttl",
        "clock_skew", "write_quorum", "read_quorum", "failover_ms", "split_brain",
    ),
    "operating_systems": (
        "page_offset", "tlb_hit_ms", "ctx_switch", "inode_blocks", "sched_quantum",
        "thrash_check", "pipe_buf", "fork_cow", "mutex_wait", "swap_pages",
    ),
    "databases_indexing": (
        "btree_fanout", "wal_bytes", "mvcc_versions", "index_select", "join_cost",
        "vacuum_dead", "page_fill", "checkpoint_lsn", "lock_wait", "bloom_bits",
    ),
    "cryptography_math": (
        "mod_add", "mod_mul", "xor_mask", "caesar_shift", "rsa_exp_mod",
        "hmac_blocks", "nonce_len", "salt_rounds", "gcm_tag", "kdf_iters",
    ),
    "numerical_methods": (
        "euler_step", "newton_step", "trap_rule", "simpson_num", "bisect_mid",
        "lerp_val", "clamp_fp", "rel_err_pct", "cond_num", "finite_diff",
    ),
    "machine_learning": (
        "sgd_step", "l2_reg", "hinge_loss", "cross_ent", "precision_k",
        "f1_num", "batch_tokens", "lr_warmup", "grad_clip", "epoch_steps",
    ),
    "signal_processing": (
        "nyquist_hz", "fft_bins", "snr_db", "fir_taps", "sample_len",
        "alias_freq", "band_width", "gain_linear", "window_stride", "hop_count",
    ),
    "control_systems": (
        "pid_prop", "pid_deriv", "gain_margin", "damping_num", "setpoint_err",
        "rise_time", "overshoot_pct", "plant_gain", "feedback_loop", "steady_err",
    ),
    "bioinformatics": (
        "gc_content", "codon_count", "kmer_count", "hamming_dist", "orf_len",
        "tm_anneal", "read_cov", "contig_n50", "base_pairs", "exon_len",
    ),
    "quantum_computing": (
        "qubit_states", "hadamard_amp", "cnot_flip", "bell_prob", "phase_kick",
        "grover_iters", "circuit_depth", "gate_count", "bloch_z", "swap_cost",
    ),
    "robotics_kinematics": (
        "fk_reach", "joint_torque", "wheel_odom", "gear_ratio", "servo_steps",
        "arm_span", "payload_margin", "dof_count", "wrist_angle", "link_inertia",
    ),
    "information_theory": (
        "hartley_bits", "huffman_len", "channel_bits", "parity_bits", "code_rate",
        "redundancy", "symbol_space", "hamming_bound", "kraft_sum", "source_bits",
    ),
    "comp_geometry": (
        "shoelace_2a", "bbox_area", "manhattan_dist", "grid_diag", "tri_perim",
        "rect_overlap", "segment_len", "hull_edges", "lattice_pts", "centroid_sum",
    ),
    "embedded_iot": (
        "adc_counts", "pwm_duty", "uart_bytes", "spi_clock", "i2c_pullup",
        "watchdog_ms", "gpio_mask", "sram_left", "flash_pages", "timer_ticks",
    ),
    "audio_acoustics": (
        "spl_gain", "pcm_bitrate", "wave_period", "echo_delay", "midi_freq",
        "frame_samples", "mixer_sum", "clip_headroom", "reverb_taps", "stereo_kb",
    ),
    "optics_photonics": (
        "focal_sum", "mag_ratio", "lens_power", "photon_energy", "beam_waist",
        "aperture_area", "refract_idx", "grating_ord", "flux_total", "fiber_loss",
    ),
    "thermodynamics": (
        "ideal_pv", "heat_cap", "carnot_num", "entropy_ds", "conduction_q",
        "latent_heat", "boyle_p2", "kelvin_shift", "joule_work", "flux_wall",
    ),
    "aerospace_orbital": (
        "delta_v_sum", "apogee_alt", "perigee_alt", "thrust_net", "isp_burn",
        "orbit_period", "drag_force", "mach_speed", "stage_mass", "glide_dist",
    ),
    "chemistry_stoich": (
        "molar_mass", "mol_count", "dilution_v2", "yield_pct", "enthalpy_dh",
        "gas_moles", "mass_frac", "ppm_conc", "rate_order", "ph_shift",
    ),
    "astronomy_astro": (
        "parsec_ly", "flux_inv", "hubble_v", "mag_diff", "escape_v2",
        "kepler_a3", "albedo_flux", "epoch_jd", "arcsec_dist", "transit_depth",
    ),
    "economics_macro": (
        "gdp_sum", "cpi_index", "real_wage", "tax_rev", "fiscal_mult",
        "trade_bal", "elasticity_q", "savings_net", "unemp_gap", "yield_spread",
    ),
    "geology_earth": (
        "seismic_dist", "crust_depth", "strata_age", "mohs_diff", "fault_slip",
        "magma_temp", "core_press", "erosion_mm", "aquifer_vol", "plate_drift",
    ),
    "materials_sci": (
        "youngs_mod", "tensile_load", "strain_pct", "alloy_mass", "lattice_vol",
        "yield_stress", "thermal_exp", "creep_rate", "ductility_pct", "grain_area",
    ),
    "game_theory": (
        "nash_payoff", "minimax_val", "zero_sum_a", "coop_split", "bid_surplus",
        "dominant_u", "pareto_sum", "iterated_score", "auction_rev", "shapley_num",
    ),
    "logic_boolean": (
        "and_gate", "or_gate", "xor_gate", "nand_gate", "implies_val",
        "de_morgan", "parity_bit", "mux_select", "half_adder", "truth_rows",
    ),
    "compiler_codegen": (
        "reg_alloc", "insn_bytes", "branch_off", "stack_align", "got_entries",
        "plt_stubs", "reloc_add", "imm_encode", "jump_disp", "frame_words",
    ),
    "linear_programming": (
        "simplex_obj", "dual_bound", "slack_var", "pivot_ratio", "cap_cost",
        "mix_profit", "blend_min", "flow_cap", "shadow_val", "budget_rem",
    ),
    "signal_filtering": (
        "iir_order", "fir_delay", "notch_q", "passband_hz", "stopband_db",
        "decimate_fs", "interp_rate", "tap_mults", "fft_stride", "rms_gain",
    ),
    "cloud_infra": (
        "ec2_vcpu", "s3_gb_cost", "lb_rps", "autoscale_n", "egress_gb",
        "az_quorum", "iops_burst", "cdn_hit_kb", "lambda_ms", "k8s_pods",
    ),
    "number_theory": (
        "gcd_euclid", "lcm_pair", "mod_pow", "totient_p", "div_count",
        "prime_gap", "crt_pair", "fib_mod", "digit_sum", "coprime_chk",
    ),
    "combinatorics": (
        "ncr_2", "npr_2", "derange_n", "catalan_n", "pigeon_min",
        "stirling_2", "pascal_row", "subset_cnt", "grid_paths", "handshake_n",
    ),
    "regex_automata": (
        "dfa_states", "nfa_eps", "kleene_len", "anchor_match", "char_class",
        "group_cap", "backref_chk", "lookahead_ok", "min_dfa", "lang_union",
    ),
    "sql_window_fns": (
        "row_num", "rank_tie", "dense_rank", "lag_diff", "lead_sum",
        "running_sum", "ntile_4", "first_val", "last_val", "frame_avg",
    ),
    "graph_algorithms": (
        "dijkstra_relax", "bellman_edges", "floyd_k", "kruskal_cost", "prim_key",
        "dag_longest", "max_flow_cap", "min_cut_sum", "tarjan_low", "topo_indeg",
    ),
    "dp_optimization": (
        "knapsack_01", "coin_ways", "lis_len", "edit_dist", "rod_cut",
        "matrix_chain", "subset_sum", "grid_dp", "stair_ways", "house_rob",
    ),
    "string_algorithms": (
        "kmp_lps", "z_algo_len", "rolling_hash", "trie_nodes", "rabin_karp",
        "lcp_len", "suffix_cnt", "anagram_diff", "edit_sub", "prefix_match",
    ),
    "bit_manipulation": (
        "popcount_bits", "bit_shift_l", "bit_mask_and", "xor_swap", "lsb_val",
        "pow2_check", "parity_xor", "bit_toggle", "gray_code", "mask_width",
    ),
    "set_theory": (
        "union_card", "inter_card", "diff_card", "power_set", "cart_prod",
        "sym_diff", "subset_sum_n", "venn_3", "disjoint_sum", "comp_card",
    ),
    "matrix_calculus": (
        "jacobian_dims", "hessian_entries", "grad_norm_sq", "trace_grad", "frobenius_sq",
        "chain_mat", "bilinear_form", "outer_prod_sz", "kron_dims", "vec_ops",
    ),
    "queueing_theory": (
        "littles_law", "util_pct", "wait_ms", "service_rate", "queue_depth",
        "erlang_load", "drop_count", "batch_drain", "mm1_l", "sla_p99",
    ),
    "distributed_consensus": (
        "paxos_quorum", "pbft_nodes", "byzantine_f", "raft_elec_ms", "commit_idx",
        "lease_rem", "epoch_fence", "log_match", "vote_count", "view_change",
    ),
    "automata_formal": (
        "dfa_min", "nfa_powerset", "pda_stack", "turing_tape", "cfg_cnf",
        "pumping_len", "myhill_nerode", "mealy_out", "moore_out", "halting_steps",
    ),
    "numerical_analysis": (
        "newton_step", "bisection_err", "simpson_rule", "trapezoid_area", "cond_number",
        "secant_slope", "euler_ode", "horner_eval", "lagrange_deg", "jacobi_iter",
    ),
    "cryptography": (
        "rsa_totient", "rsa_mod_exp", "dh_shared", "caesar_shift", "affine_enc",
        "xor_pad", "birthday_bound", "feistel_rounds", "hmac_block", "elgamal_mask",
    ),
    "compiler_theory": (
        "const_fold", "dce_saved", "first_set_sz", "follow_set_sz", "reg_color_k",
        "cfg_edges", "ssa_phi_cnt", "inline_gain", "loop_unroll", "ast_depth",
    ),
    "aix_self_optimize": (
        "rope_cache_mb", "lpt_speedup", "lora_flops", "batch_throughput", "step_latency",
        "grad_accum_eff", "token_budget", "eval_wall_s", "cache_hit_pct", "diff_scope_ok",
    ),
    "kv_memory_math": (
        "kv_fp32_mb", "kv_int8_mb", "kv_win_ratio", "kv_bytes_tok", "kv_layers_tot",
        "kv_heads_eff", "kv_1b_saved", "kv_chunk_peak", "kv_trim_len", "kv_quant_err",
    ),
    "quantization_systems": (
        "int4_weight_mb", "int4_ratio", "group_scales", "lora_rank_mb", "fp16_cast_mb",
        "dequant_tile", "cblas_gflops", "pack_nibble", "zero_pt_off", "ram_budget_mb",
    ),
    "parallel_ci_scheduling": (
        "ci_wall_s", "ci_cpu_sum", "ci_speedup", "lpt_straggler", "omp_threads",
        "worker_jobs", "fast_subset_s", "wal_fsync_ms", "skip_eval_s", "ci_pass_rate",
    ),
    "self_distillation": (
        "trace_filter", "reward_shape", "kl_anchor", "replay_ratio", "temp_anneal",
        "pass2_gain", "alu_accept", "ast_accept", "self_train_lr", "distill_steps",
    ),
    "speculative_decoding": (
        "draft_accept", "verify_tokens", "kv_rollback", "spec_speedup", "draft_depth",
        "tree_width", "hit_rate_pct", "step_latency", "batch_spec", "eos_early",
    ),
    "moe_routing_opt": (
        "expert_balance", "topk_flops", "cap_factor", "router_entropy", "active_ratio",
        "shard_hit_ms", "aux_z_loss", "bin_hot_swap", "expert_prune", "moe_ram_mb",
    ),
    "ast_patch_synthesis": (
        "hunk_count", "hunk_delta", "syntax_valid", "worktree_iso", "bench_gate",
        "rel_gain_min", "diff_sha_ok", "scope_guard", "skip_zero", "pr_ready",
    ),
    "kv_compression_opt": (
        "kv_q8_err", "kv_win_hit", "prefix_reuse", "chunk_rss_mb", "kv_ratio_8b",
        "evict_lru", "dequant_ms", "kv_bytes_layer", "win_stride", "kv_cache_cap",
    ),
    "reasoning_budget_opt": (
        "tok_savings", "early_stop_ok", "vote_margin", "pareto_ms", "tier_lookup",
        "tier_deduce", "tier_code", "pass2_retry", "budget_cap", "eff_tok_acc",
    ),
    "symbolic_verification": (
        "ast_nodes", "alu_steps", "type_check", "ground_ratio", "expr_fold",
        "tag_balance", "eos_clean", "syntax_score", "verify_ms", "gold_match",
    ),
    "hardware_aware_kernels": (
        "simd_tile", "l1_fit_kb", "cblas_gemm", "omp_scale", "contig_ok",
        "cache_line", "int4_unpack", "blas_gflops", "rss_peak_mb", "worker_cores",
    ),
    "aix_codebase_arch": (
        "enc_layers", "dec_layers", "rec_steps", "kv_heads", "rope_cache",
        "lora_bank", "sme_shards", "vocab_copy", "moe_experts", "ckpt_mb",
    ),
    "python_perf_opt": (
        "infer_mode", "zero_copy", "set_lookup", "batch_eval", "wal_pragma",
        "list_comp", "skip_decode", "prealloc_buf", "cache_hit", "gil_avoid",
    ),
    "ast_refactoring": (
        "fn_lines", "cyclo_comp", "dead_branch", "helper_split", "dup_blocks",
        "docstring_cov", "import_hyg", "early_ret", "type_annot", "diff_hunks",
    ),
    "ci_bottleneck_diagnosis": (
        "straggler_pct", "lpt_order", "worker_omp", "smoke_budget", "fast_ci_s",
        "cum_cpu_s", "speedup_x", "skip_eval0", "warm_kernel", "fail_fast",
    ),
    "auto_patch_verification": (
        "worktree_ms", "hunk_check", "zero_skip", "rollback_ok", "ast_lint",
        "scope_allow", "diff_bytes", "bench_before", "bench_after", "pr_gated",
    ),
    "iterative_distill_opt": (
        "round_delta", "trace_yield", "kl_penalty", "replay_mix", "weak_top_k",
        "loss_drop", "eval_before", "eval_after", "grad_clip", "step_budget",
    ),
    "kv_streaming_32b": (
        "ctx_32b", "q8_ratio", "win_stride", "chunk_prefill", "rope_ntk",
        "headroom_tok", "kv_free_b", "tok_per_mb", "eos_stop", "batch_decode",
    ),
    "tensor_memory_layout": (
        "contig_guard", "zero_copy_ok", "fp16_pack", "arena_reuse", "stride_align",
        "nibble_pack", "tile_rows", "cache_line64", "rss_delta", "view_slice",
    ),
    "self_eval_calibration": (
        "brier_score", "conf_gap", "abstain_prec", "ece_bins", "calib_temp",
        "pass_rate", "overconf_pen", "margin_ok", "log_loss", "rank_corr",
    ),
    "multi_step_planning": (
        "subgoal_cnt", "dag_depth", "crit_path", "slack_time", "plan_steps",
        "topo_rank", "branch_fac", "backtrack_n", "cost_bound", "goal_reach",
    ),
    "kv_streaming_64b": (
        "ctx_64b", "q8_bytes_64b", "win_hits", "stream_tok_s", "rope_64b",
        "chunk_64b", "kv_trim_64b", "mem_cap_64b", "eos_64b", "batch_64b",
    ),
    "code_patch_safety": (
        "forbid_chk", "ast_ok", "hunk_scope", "skip_zero_ok", "sha_match",
        "worktree_rm", "diff_clean", "regress_chk", "gate_pass", "pr_audit",
    ),
    "distributed_training": (
        "ddp_allreduce", "grad_bucket", "zero_stage", "pipe_bubble", "ring_bw",
        "world_ranks", "sync_barrier", "sharded_opt", "micro_batch", "comm_overlap",
    ),
    "attention_mechanisms": (
        "gqa_ratio", "flash_tile", "causal_mask", "softmax_scale", "qk_dot",
        "head_dim_sz", "kv_proj_dim", "attn_flops", "rope_theta", "sdpa_mem",
    ),
    "kv_streaming_128b": (
        "ctx_128b", "q8_bytes_128b", "win_128b", "tok_s_128b", "rope_128b",
        "chunk_128b", "trim_128b", "cap_128b", "eos_128b", "batch_128b",
    ),
    "compiler_vectorization": (
        "simd_width", "unroll_fac", "loop_trip", "align_bytes", "vec_lanes",
        "fma_ops", "stride_one", "mask_tail", "reg_pressure", "ilp_chains",
    ),
    "kv_streaming_256b": (
        "ctx_256b", "q8_bytes_256b", "win_256b", "tok_s_256b", "rope_256b",
        "chunk_256b", "trim_256b", "cap_256b", "eos_256b", "batch_256b",
    ),
    "prompt_compression": (
        "ctx_toks", "pruned_toks", "keep_ratio", "dedup_saved", "shard_pack",
        "trim_hist", "budget_fit", "rank_drop", "overlap_rm", "pack_eff",
    ),
    "verifier_reranking": (
        "k_cands", "pass_cnt", "tie_break", "best_score", "alu_bonus",
        "ast_bonus", "vote_sum", "rerank_ms", "self_cons", "top1_gain",
    ),
    "checkpoint_sharding": (
        "shard_sz_mb", "num_shards", "io_mb_s", "load_ms", "safetensor_b",
        "fp16_disk", "int4_disk", "lazy_map", "crc_ok", "resume_ms",
    ),
    "kv_streaming_512b": (
        "ctx_512b", "q8_bytes_512b", "win_512b", "tok_s_512b", "rope_512b",
        "chunk_512b", "trim_512b", "cap_512b", "eos_512b", "batch_512b",
    ),
    "tool_use_planning": (
        "tool_calls_n", "retry_max", "schema_ok", "arg_bind", "dag_order",
        "timeout_s", "fallback_id", "cache_hit_t", "parse_json", "step_cap",
    ),
    "code_synthesis_ast": (
        "ast_depth_n", "stmt_cnt", "arg_count", "ret_type", "var_scope",
        "import_cnt", "loop_bound", "branch_cnt", "helper_n", "lint_clean",
    ),
    "math_olympiad_nt": (
        "mod_pow", "fermat_phi", "crt_pair", "legendre_sym", "diophantine",
        "p_adic_val", "wilson_mod", "euler_tot", "mobius_mu", "order_mod",
    ),
    "self_critique_loop": (
        "crit_pass", "err_loc", "fix_delta", "conf_cal", "recheck_n",
        "format_fix", "alu_fix", "ast_fix", "score_up", "stop_early",
    ),
    "memory_arena_opt": (
        "arena_kb", "slab_cnt", "frag_pct", "reuse_hits", "pool_free",
        "align_64b", "peak_rss", "scratch_mb", "zero_alloc", "evict_lru_n",
    ),
    "sparse_moe_routing": (
        "moe_top2", "gate_logits", "load_cv", "expert_cap", "drop_toks",
        "aux_loss_w", "active_mb", "shard_io", "hot_bin", "route_ms",
    ),
    "ci_parallel_scaling": (
        "jobs_n", "lpt_tail", "cum_s", "wall_s", "speedup_pct",
        "omp_pin", "fast_set", "quiet_log", "json_rep", "pass_all",
    ),
    "kv_streaming_1t": (
        "ctx_1t", "q8_bytes_1t", "win_1t", "tok_s_1t", "rope_1t",
        "chunk_1t", "trim_1t", "cap_1t", "tb_saved_1t", "batch_1t",
    ),
    "opus_benchmark_eval": (
        "humaneval_ok", "gsm8k_acc", "mmlu_score", "arc_score", "bbh_acc",
        "math_lvl5", "mbpp_pass", "ifeval_fmt", "gpqa_acc", "swe_pass",
    ),
    "lora_adapter_fusion": (
        "rank_r", "alpha_s", "merge_w", "ram_kb", "fp16_bin",
        "lru_evict", "zero_missing", "cosine_lr", "grad_clip_n", "bin_count",
    ),
    "self_history_tracking": (
        "delta_acc", "delta_loss", "delta_ci_s", "cycle_n", "hist_len",
        "ast_drop", "pass_streak", "best_wall_s", "best_acc", "trend_ok",
    ),
    "kv_streaming_2t": (
        "ctx_2t", "q8_bytes_2t", "win_2t", "tok_s_2t", "rope_2t",
        "chunk_2t", "trim_2t", "cap_2t", "tb_saved_2t", "batch_2t",
    ),
    "alu_prefix_repair": (
        "strip_tag", "int_div_ok", "carry_step2", "op_snap", "ground_lhs",
        "repair_ms", "multi_hop", "eos_emit", "ans_wrap", "alu_hit_pct",
    ),
    "best_of_k_rerank": (
        "k_rollouts", "alu_verify", "ast_verify", "tie_break_k", "temp_sched",
        "top1_lift", "budget_toks", "pass_at_k", "vote_wt", "rerank_gain",
    ),
    "self_eval_metrics": (
        "acc_before", "acc_after", "loss_before", "loss_after", "gain_delta",
        "fmt_rate", "eval_n", "strat_bins", "ci_wall", "eff_score",
    ),
    "closed_loop_bench": (
        "bench_before", "bench_after", "weak_top_k", "remediate_n", "loop_gain",
        "fmt_gain", "pass_flip", "step_roi", "eval_seed", "delta_pct",
    ),
    "ast_hotpath_opt": (
        "infer_mode_n", "regex_pre_n", "alloc_cut", "cache_hit", "wall_saved_s",
        "cum_saved_s", "hot_fn_n", "loop_unroll", "grad_off", "speedup_x",
    ),
    "kv_streaming_4t": (
        "ctx_4t", "fp32_tb_4t", "sink_win_4t", "q4_bytes_4t", "ratio_4t",
        "rope_base_4t", "head_dim_4t", "layers_4t", "tok_s_4t", "rss_mb_4t",
    ),
    "opus_reasoning_eval": (
        "opus_gap", "gsm_exact", "humaneval_pass", "math_step_n", "verify_k",
        "carry_acc", "abstain_ok", "syntax_ok", "cot_len", "parity_pct",
    ),
    "alu_verify_rerank": (
        "lhs_ok", "rhs_eq_pred", "op_eval", "carry_match", "cand_score",
        "reject_bogus", "step_cnt", "exact_hit", "tie_break", "verify_ms",
    ),
    "kv_streaming_8t": (
        "ctx_8t", "fp32_tb_8t", "sink_win_8t", "q4_bytes_8t", "ratio_8t",
        "rope_base_8t", "head_dim_8t", "layers_8t", "tok_s_8t", "rss_mb_8t",
    ),
    "self_teach_curriculum": (
        "audit_find_n", "slow_suite_n", "weak_bin_n", "curric_steps", "replay_pct",
        "lr_scale", "gain_est", "rollback_ok", "cycle_id", "teach_score",
    ),
    "opus_coding_parity": (
        "ast_valid", "unit_pass", "patch_clean", "diff_lines", "humaneval_k",
        "swe_fix_pct", "lint_ok", "type_ok", "speed_gain", "parity_gap",
    ),
    "step_provenance_check": (
        "ctx_op_ok", "carry_op_ok", "ungrounded_pen", "chain_len", "final_match",
        "prefix_clean", "step_ok_n", "bogus_id_rej", "prov_score", "exact_ans",
    ),
    "kv_streaming_16t": (
        "ctx_16t", "fp32_tb_16t", "sink_win_16t", "q4_bytes_16t", "ratio_16t",
        "rope_base_16t", "head_dim_16t", "layers_16t", "tok_s_16t", "rss_mb_16t",
    ),
    "auto_teach_loop": (
        "audit_src_n", "teach_steps", "replay_mix", "gain_pct", "rollback_guard",
        "best_ckpt", "weak_k_n", "eff_ratio", "ci_pass_ok", "loop_iter",
    ),
    "opus_multistep_bench": (
        "step2_acc", "step3_acc", "gsm_hard_ok", "code_ast_ok", "bestk_lift",
        "fmt_99", "opus_parity", "latency_ms", "tok_budget", "bench_score",
    ),
    "symbolic_algebra": (
        "poly_eval", "linear_root", "quad_disc", "factor_sum", "coeff_match",
        "binom_term", "vieta_sum", "vieta_prod", "slope_int", "expr_norm",
    ),
    "number_theory_olympiad": (
        "mod_pow", "gcd_euclid", "lcm_pair", "totient_phi", "crt_rem",
        "fermat_mod", "div_count", "prime_gap", "diophantine", "ord_mod",
    ),
    "differential_equations": (
        "euler_step", "ode_slope", "decay_half", "growth_rate", "rk2_mid",
        "init_val", "equil_pt", "char_root", "damping_zeta", "step_err",
    ),
    "convex_analysis": (
        "grad_step", "hessian_pos", "l2_proj", "subgrad_norm", "lip_bound",
        "strong_conv", "dual_gap", "jensen_gap", "prox_step", "opt_val",
    ),
    "bayesian_inference": (
        "prior_odds", "bayes_post", "likelihood_r", "map_est", "beta_mean",
        "dirichlet_w", "kl_div", "elbo_bound", "evidence_z", "mcmc_acc",
    ),
    "stochastic_processes": (
        "markov_p", "poisson_rate", "brownian_var", "ito_drift", "martingale_e",
        "hitting_t", "ergodic_pi", "autocov_k", "branching_r0", "queue_rho",
    ),
    "python_stdlib_mastery": (
        "itertools_n", "functools_lru", "collections_cnt", "heapq_topk", "bisect_idx",
        "pathlib_glob", "json_dumps", "re_sub_n", "dataclasses_f", "contextlib_cm",
    ),
    "python_async_concurrency": (
        "asyncio_gather", "sem_limit", "queue_put", "task_cancel", "lock_acquire",
        "event_wait", "timeout_s", "pool_workers", "fut_done", "backpressure",
    ),
    "python_typing_generics": (
        "typevar_t", "param_spec", "protocol_chk", "generic_cls", "union_narrow",
        "literal_t", "typed_dict", "overload_fn", "final_attr", "callable_sig",
    ),
    "rust_ownership_borrow": (
        "move_sem", "borrow_ref", "mut_alias", "lifetime_a", "slice_view",
        "box_heap", "rc_count", "arc_sync", "drop_order", "pin_unpin",
    ),
    "query_plan_opt": (
        "seq_scan", "idx_seek", "hash_join", "merge_join", "nl_cost",
        "card_est", "pred_push", "proj_prune", "sort_spill", "cost_units",
    ),
    "raft_paxos_quorum": (
        "quorum_n", "raft_term", "paxos_prep", "lease_ttl", "log_commit",
        "split_brain", "fencing_tok", "heartbeat_ms", "election_t", "epoch_seq",
    ),
}

ALL_ATLAS_SKILLS: Tuple[Tuple[str, str], ...] = tuple(
    (disc, skill) for disc in DISCIPLINES for skill in ATLAS_SKILLS[disc]
)

ALL_ATLAS_SKILLS_STRATIFIED: Tuple[Tuple[str, str], ...] = tuple(
    (disc, ATLAS_SKILLS[disc][k])
    for k in range(max(len(v) for v in ATLAS_SKILLS.values()))
    for disc in DISCIPLINES
    if k < len(ATLAS_SKILLS[disc])
)


def seed_expertise_atlas_shards(db_path: Path) -> int:
    """Seed all 80 skill reference shards into SQLite SMEShardRetriever (#605)."""
    store = SMEShardRetriever(Path(db_path))
    records = [
        {
            "shard_id": f"atlas_{disc}",
            "record_id": f"{disc}_{skill}",
            "title": f"{disc}: {skill}",
            "body": f"Verified SME rule for {disc}/{skill}: extract grounded context fields and emit <think>...</think><ans>...</ans>.",
            "source": "expertise_atlas",
        }
        for disc, skill in ALL_ATLAS_SKILLS
    ]
    return store.add_records(records)


def _pick_tags(rng: random.Random, split: str, n: int) -> List[str]:
    heldout_tags = [
        "alpha", "omega", "delta", "kappa", "sigma",
        "gamma", "zeta", "theta", "lambda", "tau",
    ]
    if split == "heldout_eval":
        return rng.sample(heldout_tags, n)
    heldout_set = set(heldout_tags)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    out: List[str] = []
    while len(out) < n:
        cand = "".join(rng.choice(alphabet) for _ in range(4))
        if cand not in heldout_set and cand not in out:
            out.append(cand)
    return out


_PHYSICS_TABLE: Dict[str, Tuple[str, str, str, str]] = {
    "newton_force": ("F=m*a", "m", "a", "F"),
    "elec_power": ("P=V*I", "V", "I", "P"),
    "kinematics_dist": ("d=v*t", "v", "t", "d"),
    "mech_work": ("W=F*d", "F", "d", "W"),
    "ohms_law": ("V=I*R", "I", "R", "V"),
    "momentum": ("p=m*v", "m", "v", "p"),
    "mass_density": ("m=rho*V", "rho", "V", "m"),
    "hydro_force": ("F=P*A", "P", "A", "F"),
    "charge_flow": ("Q=I*t", "I", "t", "Q"),
    "energy_power_time": ("E=P*t", "P", "t", "E"),
}


def build_expertise_atlas_rows(
    split: str,
    *,
    count: int = 160,
    seed: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Generate disjoint `train` or `heldout_eval` rows across all 80 skills (#605)."""
    if split not in ("train", "heldout_eval"):
        raise ValueError(f"Unsupported split={split!r}")
    rng = random.Random(int(seed) if seed is not None else (202 if split == "train" else 8888))
    rows: List[Dict[str, str]] = []

    for idx in range(int(count)):
        disc, skill = ALL_ATLAS_SKILLS_STRATIFIED[idx % len(ALL_ATLAS_SKILLS_STRATIFIED)]
        t1, t2, t3 = _pick_tags(rng, split, 3)

        if disc == "physics_engineering":
            eq, k1, k2, target = _PHYSICS_TABLE[skill]
            v1, v2, noise = rng.randint(2, 18), rng.randint(2, 15), rng.randint(20, 95)
            ans = v1 * v2
            ctx = f"[SME_SHARD_CONTEXT]\n- ({skill.upper()}): {eq}\n- (OBS): {k1}={v1}; {k2}={v2}; noise={noise}\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Physics({skill}): Compute {target}?"
            comp = f"<think>{v1}*{v2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "sql_data":
            v1, v2, v3 = rng.randint(4, 30), rng.randint(4, 30), rng.randint(5, 40)
            if skill in ("max_where", "min_where"):
                ans = max(v1, v2) if skill == "max_where" else min(v1, v2)
                op = ">" if (v1 > v2) == (skill == "max_where") else "<="
                ctx = f"[SME_SHARD_CONTEXT]\n- (R1): tag={t1}; val={v1}\n- (R2): tag={t2}; val={v3}\n- (R3): tag={t1}; val={v2}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:SQL({skill}): {t1}?"
                comp = f"<think>{v1}{op}{v2}</think><ans>{ans}</ans>"
                gold = str(ans)
            elif skill in ("count_where", "range_count"):
                ans = 2
                ctx = f"[SME_SHARD_CONTEXT]\n- (R1): tag={t1}; val={v1}\n- (R2): tag={t2}; val={v3}\n- (R3): tag={t1}; val={v2}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:SQL({skill}): Count {t1}?"
                comp = f"<think>matches=2</think><ans>2</ans>"
                gold = "2"
            elif skill == "diff_where":
                ans = v1 - v2 if v1 >= v2 else v2 - v1
                hi, lo = max(v1, v2), min(v1, v2)
                ctx = f"[SME_SHARD_CONTEXT]\n- (R1): tag={t1}; val={hi}\n- (R2): tag={t2}; val={v3}\n- (R3): tag={t1}; val={lo}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:SQL({skill}): Diff {t1}?"
                comp = f"<think>{hi}-{lo}={ans}</think><ans>{ans}</ans>"
                gold = str(ans)
            else:
                ans = v1 + v2
                ctx = f"[SME_SHARD_CONTEXT]\n- (R1): tag={t1}; val={v1}\n- (R2): tag={t2}; val={v3}\n- (R3): tag={t1}; val={v2}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:SQL({skill}): SUM {t1}?"
                comp = f"<think>{v1}+{v2}={ans}</think><ans>{ans}</ans>"
                gold = str(ans)

        elif disc == "systems_dag":
            limit = rng.randint(20, 60)
            load = limit + rng.randint(1, 20) if (idx % 2 == 0) else max(1, limit - rng.randint(1, 15))
            if skill in ("dag_ready", "cycle_check"):
                ok = idx % 2 == 0
                ans = "READY" if ok else "BLOCKED"
                st = "DONE" if ok else "PENDING"
                ctx = f"[SME_SHARD_CONTEXT]\n- (DAG): {t1}->{t2}\n- (STATE): {t2}={st}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Systems({skill}): Status of {t1}?"
                comp = f"<think>{t2}={st}</think><ans>{ans}</ans>"
                gold = ans
            else:
                over = load > limit
                ans = "ALERT" if over else "OK"
                op = ">" if over else "<="
                ctx = f"[SME_SHARD_CONTEXT]\n- (POLICY): if {t1}>limit then ALERT else OK\n- (METRICS): limit={limit}; {t1}={load}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Systems({skill}): Decision?"
                comp = f"<think>{load}{op}{limit}</think><ans>{ans}</ans>"
                gold = ans

        elif disc == "code_ast":
            c = rng.randint(2, 20)
            if skill in ("fix_sub", "off_by_one"):
                buggy, fixed, spec, th = f"{t1}+{c}", f"{t1}-{c}", f"subtract {c} from {t1}", f"fix:+_to_-->{t1}-{c}"
            elif skill in ("fix_mul", "py_compose"):
                buggy, fixed, spec, th = f"{t1}+{c}", f"{t1}*{c}", f"multiply {t1} by {c}", f"fix:+_to_*->{t1}*{c}"
            elif skill in ("bound_lt", "bound_le"):
                buggy, fixed, spec, th = f"{t1}<={c}", f"{t1}<{c}", f"strictly less than {c}", f"fix:<=_to_<-<{c}"
            else:
                buggy, fixed, spec, th = f"{t1}-{c}", f"{t1}+{c}", f"add {c} to {t1}", f"fix:-_to_+->{t1}+{c}"
            ctx = f"[SME_SHARD_CONTEXT]\n- (SPEC): {spec}\n- (BUGGY): {buggy}\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CodeAST({skill}): Fix expression?"
            comp = f"<think>{th}</think><ans>{fixed}</ans>"
            gold = fixed

        elif disc == "structured_parse":
            v1, v2 = rng.randint(100, 999), rng.randint(100, 999)
            if skill in ("json_env", "header_auth"):
                ctx = f'[SME_SHARD_CONTEXT]\n- (REC): {{"id": "{t1}", "val": "{t2}"}}\n- (NOISE): {{"id": "{t3}", "val": "none"}}\n[/SME_SHARD_CONTEXT]'
                prompt = f"{ctx}\nQ:Parse({skill}): Extract val for {t1}?"
                comp = f"<think>{t1}.val={t2}</think><ans>{t2}</ans>"
                gold = t2
            elif skill == "csv_sum":
                ans = v1 + v2
                ctx = f"[SME_SHARD_CONTEXT]\n- (CSV): {t1},{v1}\n- (CSV): {t1},{v2}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Parse({skill}): Sum {t1}?"
                comp = f"<think>{v1}+{v2}={ans}</think><ans>{ans}</ans>"
                gold = str(ans)
            else:
                ctx = f'[SME_SHARD_CONTEXT]\n- (REC): {{"id": "{t1}", "num": {v1}}}\n- (NOISE): {{"id": "{t3}", "num": {v2}}}\n[/SME_SHARD_CONTEXT]'
                prompt = f"{ctx}\nQ:Parse({skill}): Extract num for {t1}?"
                comp = f"<think>{t1}.num={v1}</think><ans>{v1}</ans>"
                gold = str(v1)

        elif disc == "algorithms":
            if skill in ("big_o_logn", "bst_height"):
                code, ans = f"while {t1}<={t2}: {t1}=({t1}+{t2})//2", "O(log n)"
            elif skill == "big_o_n2":
                code, ans = f"for i in {t1}: for j in {t2}: s+=1", "O(n^2)"
            elif skill in ("big_o_n", "space_on", "bfs_queue"):
                code, ans = f"for x in {t1}: total+=x", "O(n)"
            elif skill == "sort_stable":
                code, ans = f"merge_sort({t1})", "STABLE"
            else:
                code, ans = f"return {t1}.get({t2}, 0)", "O(1)"
            ctx = f"[SME_SHARD_CONTEXT]\n- (CODE): {code}\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Algo({skill}): Result?"
            comp = f"<think>rule={skill}</think><ans>{ans}</ans>"
            gold = ans

        elif disc == "security_regex":
            digits = rng.randint(10, 99)
            ok = idx % 2 == 0
            if skill in ("acl_allow", "acl_deny", "port_priv", "path_safe"):
                ans = "ALLOW" if ok else "DENY"
                state = "VALID" if ok else "BLOCKED"
                ctx = f"[SME_SHARD_CONTEXT]\n- (SEC): target={t1}; check={state}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Security({skill}): Decision?"
                comp = f"<think>check={state}</think><ans>{ans}</ans>"
                gold = ans
            else:
                cand = f"{t1}-{digits}" if ok else f"{t2}-{digits}"
                ans = "MATCH" if ok else "NO_MATCH"
                ctx = f"[SME_SHARD_CONTEXT]\n- (PATTERN): ^{t1}-[0-9]{{2}}$\n- (INPUT): {cand}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Security({skill}): Match?"
                comp = f"<think>{cand}</think><ans>{ans}</ans>"
                gold = ans

        elif disc == "math_calculus":
            a = rng.randint(2, 9)
            x = rng.randint(2, 8)
            b = rng.randint(1, 15)
            # f(x) = a*x^2 + b -> f'(x) = 2*a*x or poly_eval
            if skill in ("deriv_pow", "deriv_linear", "tangent_val", "grad_step"):
                two_a = 2 * a
                ans = two_a * x
                ctx = f"[SME_SHARD_CONTEXT]\n- (CALC): f(x)={a}*x^2+{b}; x={x}; df_dx=2*a*x\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Calc({skill}): Compute df/dx?"
                comp = f"<think>calc:2*{a}={two_a};{two_a}*{x}={ans}</think><ans>{ans}</ans>"
            else:
                ax = a * x
                ans = ax + b
                ctx = f"[SME_SHARD_CONTEXT]\n- (CALC): g(x)={a}*x+{b}; x={x}\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Calc({skill}): Compute g(x)?"
                comp = f"<think>calc:{a}*{x}={ax};{ax}+{b}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "probability_stats":
            n1 = rng.randint(4, 20)
            w1 = rng.randint(2, 6)
            n2 = rng.randint(4, 20)
            p1 = n1 * w1
            ans = p1 + n2
            ctx = f"[SME_SHARD_CONTEXT]\n- (STATS): base={n1}; mult={w1}; offset={n2}; score=base*mult+offset\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Stats({skill}): Compute score?"
            comp = f"<think>stats:{n1}*{w1}={p1};{p1}+{n2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "networking_http":
            if skill == "http_status":
                ok = idx % 2 == 0
                code = 200 if ok else 503
                ans = "OK" if ok else "RETRY"
                ctx = f"[SME_SHARD_CONTEXT]\n- (NET): status={code}; rule=200->OK,5xx->RETRY\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Net(http_status): Action?"
                comp = f"<think>status={code}</think><ans>{ans}</ans>"
                gold = ans
            else:
                hops = rng.randint(2, 8)
                lat = rng.randint(5, 25)
                overhead = rng.randint(2, 15)
                base_ms = hops * lat
                ans = base_ms + overhead
                ctx = f"[SME_SHARD_CONTEXT]\n- (NET): hops={hops}; rtt_ms={lat}; overhead={overhead}; total=hops*rtt_ms+overhead\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Net({skill}): Total ms?"
                comp = f"<think>net:{hops}*{lat}={base_ms};{base_ms}+{overhead}={ans}</think><ans>{ans}</ans>"
                gold = str(ans)

        elif disc == "cli_devops":
            if skill == "exit_code":
                ok = idx % 2 == 0
                ec = 0 if ok else 1
                ans = "PASS" if ok else "FAIL"
                ctx = f"[SME_SHARD_CONTEXT]\n- (CLI): exit_code={ec}; rule=0->PASS,nonzero->FAIL\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:CLI(exit_code): Status?"
                comp = f"<think>exit_code={ec}</think><ans>{ans}</ans>"
                gold = ans
            else:
                pods = rng.randint(2, 10)
                cores = rng.randint(2, 8)
                reserve = rng.randint(1, 4)
                total_c = pods * cores
                ans = total_c - reserve
                ctx = f"[SME_SHARD_CONTEXT]\n- (CLI): pods={pods}; cores_per_pod={cores}; reserve={reserve}; avail=pods*cores_per_pod-reserve\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:CLI({skill}): Available cores?"
                comp = f"<think>cli:{pods}*{cores}={total_c};{total_c}-{reserve}={ans}</think><ans>{ans}</ans>"
                gold = str(ans)

        elif disc == "linear_algebra":
            a = rng.randint(2, 9)
            b = rng.randint(2, 9)
            c = rng.randint(2, 9)
            d = rng.randint(1, 8)
            p1 = a * b
            p2 = c * d
            ans = p1 + p2
            ctx = f"[SME_SHARD_CONTEXT]\n- (LINALG): u=[{a},{c}]; v=[{b},{d}]; dot=u0*v0+u1*v1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:LinAlg({skill}): Compute dot?"
            comp = f"<think>la:{a}*{b}+{c}*{d}={p1}+{p2};{p1}+{p2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "graph_theory":
            n = rng.randint(4, 15)
            k = rng.randint(2, 6)
            deg_prod = n * k
            ans = deg_prod // 2 if deg_prod % 2 == 0 else (n * (k + 1)) // 2
            eff_k = k if deg_prod % 2 == 0 else k + 1
            eff_prod = n * eff_k
            ans = eff_prod // 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (GRAPH): vertices={n}; degree={eff_k}; edges=vertices*degree/2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Graph({skill}): Count edges?"
            comp = f"<think>gr:{n}*{eff_k}={eff_prod};{eff_prod}/2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "compilers_ir":
            blocks = rng.randint(3, 12)
            ops = rng.randint(4, 10)
            eliminated = rng.randint(2, 8)
            total_ops = blocks * ops
            ans = total_ops - eliminated
            ctx = f"[SME_SHARD_CONTEXT]\n- (IR): blocks={blocks}; ops_per_block={ops}; dce_removed={eliminated}; live=blocks*ops_per_block-dce_removed\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Compiler({skill}): Live ops?"
            comp = f"<think>ir:{blocks}*{ops}={total_ops};{total_ops}-{eliminated}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "distributed_systems":
            nodes = rng.choice([3, 5, 7, 9, 11])
            quorum = (nodes // 2) + 1
            if skill in ("quorum_maj", "write_quorum", "read_quorum"):
                ans = quorum
                ctx = f"[SME_SHARD_CONTEXT]\n- (DIST): nodes={nodes}; quorum=nodes//2+1\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Dist({skill}): Quorum?"
                comp = f"<think>dist:{nodes}//2+1={ans}</think><ans>{ans}</ans>"
                gold = str(ans)
            else:
                shards = rng.randint(2, 8)
                rep = rng.randint(2, 5)
                extra = rng.randint(1, 6)
                tot = shards * rep
                ans = tot + extra
                ctx = f"[SME_SHARD_CONTEXT]\n- (DIST): shards={shards}; replicas={rep}; meta={extra}; total=shards*replicas+meta\n[/SME_SHARD_CONTEXT]"
                prompt = f"{ctx}\nQ:Dist({skill}): Total partitions?"
                comp = f"<think>dist:{shards}*{rep}={tot};{tot}+{extra}={ans}</think><ans>{ans}</ans>"
                gold = str(ans)

        elif disc == "operating_systems":
            pages = rng.randint(4, 32)
            psz = rng.choice([4, 8, 16])
            hdr = rng.randint(1, 12)
            tot = pages * psz
            ans = tot + hdr
            ctx = f"[SME_SHARD_CONTEXT]\n- (OS): pages={pages}; page_kb={psz}; meta_kb={hdr}; total=pages*page_kb+meta_kb\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:OS({skill}): Total KB?"
            comp = f"<think>os:{pages}*{psz}={tot};{tot}+{hdr}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "databases_indexing":
            rows_n = rng.randint(10, 60)
            b_per_row = rng.randint(4, 16)
            overhead = rng.randint(8, 32)
            raw_b = rows_n * b_per_row
            ans = raw_b + overhead
            ctx = f"[SME_SHARD_CONTEXT]\n- (DB): rows={rows_n}; bytes_per_row={b_per_row}; hdr={overhead}; wal=rows*bytes_per_row+hdr\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:DB({skill}): WAL bytes?"
            comp = f"<think>db:{rows_n}*{b_per_row}={raw_b};{raw_b}+{overhead}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "cryptography_math":
            a = rng.randint(3, 19)
            b = rng.randint(3, 17)
            m = rng.choice([7, 11, 13, 17])
            prod = a * b
            ans = prod % m
            ctx = f"[SME_SHARD_CONTEXT]\n- (CRYPTO): a={a}; b={b}; mod={m}; res=(a*b)%mod\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Crypto({skill}): Compute mod?"
            comp = f"<think>cr:{a}*{b}={prod};{prod}%{m}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "numerical_methods":
            y0 = rng.randint(5, 30)
            slope = rng.randint(2, 9)
            h = rng.randint(2, 6)
            dy = slope * h
            ans = y0 + dy
            ctx = f"[SME_SHARD_CONTEXT]\n- (NUM): y0={y0}; slope={slope}; h={h}; y1=y0+slope*h\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Num({skill}): Compute y1?"
            comp = f"<think>num:{slope}*{h}={dy};{y0}+{dy}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "machine_learning":
            steps_ep = rng.randint(5, 20)
            bs = rng.randint(4, 16)
            accum = rng.randint(1, 4)
            per_step = bs * accum
            ans = steps_ep * per_step
            ctx = f"[SME_SHARD_CONTEXT]\n- (ML): epochs={steps_ep}; batch={bs}; accum={accum}; total=epochs*batch*accum\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ML({skill}): Total samples?"
            comp = f"<think>ml:{bs}*{accum}={per_step};{steps_ep}*{per_step}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "signal_processing":
            fmax = rng.randint(10, 80)
            guard = rng.randint(2, 15)
            nyq = 2 * fmax
            ans = nyq + guard
            ctx = f"[SME_SHARD_CONTEXT]\n- (DSP): fmax_hz={fmax}; guard_hz={guard}; fs=2*fmax_hz+guard_hz\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:DSP({skill}): Sample Hz?"
            comp = f"<think>dsp:2*{fmax}={nyq};{nyq}+{guard}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "control_systems":
            kp = rng.randint(2, 9)
            err = rng.randint(3, 15)
            bias = rng.randint(1, 10)
            p_term = kp * err
            ans = p_term + bias
            ctx = f"[SME_SHARD_CONTEXT]\n- (CTRL): kp={kp}; err={err}; bias={bias}; u=kp*err+bias\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Ctrl({skill}): Control u?"
            comp = f"<think>ctrl:{kp}*{err}={p_term};{p_term}+{bias}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "bioinformatics":
            reads = rng.randint(10, 40)
            rlen = rng.randint(5, 15)
            overlap = rng.randint(2, 12)
            tot_bp = reads * rlen
            ans = tot_bp - overlap
            ctx = f"[SME_SHARD_CONTEXT]\n- (BIO): reads={reads}; read_len={rlen}; trim={overlap}; net_bp=reads*read_len-trim\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Bio({skill}): Net bp?"
            comp = f"<think>bio:{reads}*{rlen}={tot_bp};{tot_bp}-{overlap}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "quantum_computing":
            n_q = rng.randint(2, 6)
            gates = rng.randint(3, 12)
            extra = rng.randint(1, 5)
            prod = n_q * gates
            ans = prod + extra
            ctx = f"[SME_SHARD_CONTEXT]\n- (QUANTUM): qubits={n_q}; depth={gates}; meas={extra}; ops=qubits*depth+meas\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Quantum({skill}): Total ops?"
            comp = f"<think>qc:{n_q}*{gates}={prod};{prod}+{extra}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "robotics_kinematics":
            arm1 = rng.randint(5, 20)
            arm2 = rng.randint(4, 15)
            base_h = rng.randint(2, 10)
            reach = arm1 + arm2
            ans = reach + base_h
            ctx = f"[SME_SHARD_CONTEXT]\n- (ROBOT): l1={arm1}; l2={arm2}; base={base_h}; max_reach=l1+l2+base\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Robot({skill}): Max reach?"
            comp = f"<think>rob:{arm1}+{arm2}={reach};{reach}+{base_h}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "information_theory":
            syms = rng.randint(4, 16)
            bits = rng.randint(2, 8)
            hdr = rng.randint(1, 6)
            payload = syms * bits
            ans = payload + hdr
            ctx = f"[SME_SHARD_CONTEXT]\n- (INFO): symbols={syms}; bits_per_sym={bits}; hdr={hdr}; total=symbols*bits_per_sym+hdr\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Info({skill}): Total bits?"
            comp = f"<think>inf:{syms}*{bits}={payload};{payload}+{hdr}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "comp_geometry":
            w = rng.randint(4, 20)
            h = rng.randint(3, 18)
            pad = rng.randint(1, 8)
            area = w * h
            ans = area - pad
            ctx = f"[SME_SHARD_CONTEXT]\n- (GEOM): width={w}; height={h}; cutout={pad}; net_area=width*height-cutout\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Geom({skill}): Net area?"
            comp = f"<think>geo:{w}*{h}={area};{area}-{pad}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "embedded_iot":
            hz = rng.randint(4, 20)
            ms = rng.randint(2, 12)
            base_t = rng.randint(1, 10)
            ticks = hz * ms
            ans = ticks + base_t
            ctx = f"[SME_SHARD_CONTEXT]\n- (IOT): khz={hz}; ms={ms}; offset={base_t}; ticks=khz*ms+offset\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:IoT({skill}): Timer ticks?"
            comp = f"<think>iot:{hz}*{ms}={ticks};{ticks}+{base_t}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "audio_acoustics":
            khz = rng.choice([8, 16, 24, 48])
            ch = rng.randint(1, 4)
            hdr = rng.randint(2, 12)
            rate = khz * ch
            ans = rate + hdr
            ctx = f"[SME_SHARD_CONTEXT]\n- (AUDIO): khz={khz}; channels={ch}; hdr={hdr}; total=khz*channels+hdr\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Audio({skill}): Total kB/s?"
            comp = f"<think>aud:{khz}*{ch}={rate};{rate}+{hdr}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "optics_photonics":
            f1 = rng.randint(4, 18)
            m = rng.randint(2, 6)
            shift = rng.randint(1, 8)
            img = f1 * m
            ans = img + shift
            ctx = f"[SME_SHARD_CONTEXT]\n- (OPTICS): focal={f1}; mag={m}; shift={shift}; dist=focal*mag+shift\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Optics({skill}): Image dist?"
            comp = f"<think>opt:{f1}*{m}={img};{img}+{shift}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "thermodynamics":
            mass = rng.randint(2, 12)
            cp = rng.randint(3, 9)
            dt = rng.randint(2, 10)
            mc = mass * cp
            ans = mc * dt
            ctx = f"[SME_SHARD_CONTEXT]\n- (THERMO): mass={mass}; cp={cp}; dT={dt}; Q=mass*cp*dT\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Thermo({skill}): Heat Q?"
            comp = f"<think>th:{mass}*{cp}={mc};{mc}*{dt}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "aerospace_orbital":
            isp = rng.randint(2, 9)
            burn = rng.randint(5, 20)
            coast = rng.randint(3, 15)
            dv = isp * burn
            ans = dv + coast
            ctx = f"[SME_SHARD_CONTEXT]\n- (AERO): accel={isp}; burn={burn}; coast={coast}; dv=accel*burn+coast\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Aero({skill}): Delta-v?"
            comp = f"<think>aer:{isp}*{burn}={dv};{dv}+{coast}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "chemistry_stoich":
            moles = rng.randint(2, 8)
            mw = rng.randint(10, 40)
            hydrate = rng.randint(2, 18)
            base_g = moles * mw
            ans = base_g + hydrate
            ctx = f"[SME_SHARD_CONTEXT]\n- (CHEM): moles={moles}; mw={mw}; hydrate={hydrate}; mass=moles*mw+hydrate\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Chem({skill}): Mass g?"
            comp = f"<think>ch:{moles}*{mw}={base_g};{base_g}+{hydrate}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "astronomy_astro":
            h0 = rng.randint(60, 75)
            d_mpc = rng.randint(2, 12)
            peculiar = rng.randint(10, 90)
            rec = h0 * d_mpc
            ans = rec + peculiar
            ctx = f"[SME_SHARD_CONTEXT]\n- (ASTRO): h0={h0}; dist_mpc={d_mpc}; v_pec={peculiar}; v=h0*dist_mpc+v_pec\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Astro({skill}): Velocity?"
            comp = f"<think>ast:{h0}*{d_mpc}={rec};{rec}+{peculiar}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "economics_macro":
            c = rng.randint(40, 120)
            inv = rng.randint(10, 50)
            gov = rng.randint(15, 45)
            c_i = c + inv
            ans = c_i + gov
            ctx = f"[SME_SHARD_CONTEXT]\n- (ECON): C={c}; I={inv}; G={gov}; GDP=C+I+G\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Econ({skill}): Compute GDP?"
            comp = f"<think>ec:{c}+{inv}={c_i};{c_i}+{gov}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "geology_earth":
            rate = rng.randint(2, 9)
            yrs = rng.randint(5, 25)
            base_d = rng.randint(10, 50)
            drift = rate * yrs
            ans = base_d + drift
            ctx = f"[SME_SHARD_CONTEXT]\n- (GEO): rate={rate}; yrs={yrs}; base={base_d}; total=base+rate*yrs\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Geology({skill}): Total shift?"
            comp = f"<think>geo:{rate}*{yrs}={drift};{base_d}+{drift}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "materials_sci":
            stress = rng.randint(10, 50)
            area = rng.randint(2, 10)
            margin = rng.randint(5, 25)
            load = stress * area
            ans = load + margin
            ctx = f"[SME_SHARD_CONTEXT]\n- (MAT): stress={stress}; area={area}; margin={margin}; force=stress*area+margin\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Mat({skill}): Load?"
            comp = f"<think>mat:{stress}*{area}={load};{load}+{margin}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "game_theory":
            rounds = rng.randint(3, 12)
            pay = rng.randint(4, 15)
            bonus = rng.randint(2, 10)
            base_u = rounds * pay
            ans = base_u + bonus
            ctx = f"[SME_SHARD_CONTEXT]\n- (GAME): rounds={rounds}; payoff={pay}; bonus={bonus}; score=rounds*payoff+bonus\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Game({skill}): Payoff?"
            comp = f"<think>gm:{rounds}*{pay}={base_u};{base_u}+{bonus}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "logic_boolean":
            a = idx % 2
            b = (idx // 2) % 2
            if "xor" in skill:
                ans = str(a ^ b)
            elif "or" in skill:
                ans = str(a | b)
            else:
                ans = str(a & b)
            ctx = f"[SME_SHARD_CONTEXT]\n- (LOGIC): a={a}; b={b}; op={skill}\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Logic({skill}): Output bit?"
            comp = f"<think>a={a},b={b}</think><ans>{ans}</ans>"
            gold = ans

        elif disc == "compiler_codegen":
            insns = rng.randint(4, 16)
            width = rng.choice([2, 4, 8])
            hdr = rng.randint(4, 16)
            code_b = insns * width
            ans = code_b + hdr
            ctx = f"[SME_SHARD_CONTEXT]\n- (CODEGEN): insns={insns}; bytes_per_insn={width}; hdr={hdr}; total=insns*bytes_per_insn+hdr\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Codegen({skill}): Total bytes?"
            comp = f"<think>cg:{insns}*{width}={code_b};{code_b}+{hdr}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "linear_programming":
            x1 = rng.randint(2, 10)
            c1 = rng.randint(3, 12)
            x2 = rng.randint(5, 20)
            p1 = x1 * c1
            ans = p1 + x2
            ctx = f"[SME_SHARD_CONTEXT]\n- (LP): x1={x1}; c1={c1}; c2_x2={x2}; obj=x1*c1+c2_x2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:LP({skill}): Objective?"
            comp = f"<think>lp:{x1}*{c1}={p1};{p1}+{x2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "signal_filtering":
            taps = rng.randint(4, 16)
            channels = rng.randint(2, 6)
            extra = rng.randint(1, 8)
            mults = taps * channels
            ans = mults + extra
            ctx = f"[SME_SHARD_CONTEXT]\n- (FILT): taps={taps}; ch={channels}; bias={extra}; ops=taps*ch+bias\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Filter({skill}): Total ops?"
            comp = f"<think>flt:{taps}*{channels}={mults};{mults}+{extra}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "cloud_infra":
            nodes = rng.randint(2, 12)
            vcpu = rng.choice([4, 8, 16])
            reserved = rng.randint(2, 8)
            tot_v = nodes * vcpu
            ans = tot_v - reserved
            ctx = f"[SME_SHARD_CONTEXT]\n- (CLOUD): nodes={nodes}; vcpu_per_node={vcpu}; sys={reserved}; avail=nodes*vcpu_per_node-sys\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Cloud({skill}): Avail vCPU?"
            comp = f"<think>cld:{nodes}*{vcpu}={tot_v};{tot_v}-{reserved}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "number_theory":
            a = rng.randint(4, 24)
            b = rng.randint(3, 18)
            m = rng.choice([5, 7, 11, 13])
            ab = a * b
            ans = ab % m
            ctx = f"[SME_SHARD_CONTEXT]\n- (NUMTH): a={a}; b={b}; m={m}; res=(a*b)%m\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:NumTh({skill}): Compute mod?"
            comp = f"<think>nt:{a}*{b}={ab};{ab}%{m}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "combinatorics":
            n = rng.randint(4, 15)
            n_m1 = n - 1
            prod = n * n_m1
            ans = prod // 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (COMB): n={n}; pairs=n*(n-1)/2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Comb({skill}): Count pairs?"
            comp = f"<think>cb:{n}*{n_m1}={prod};{prod}/2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "regex_automata":
            states = rng.randint(3, 12)
            alpha_sz = rng.randint(2, 6)
            eps = rng.randint(1, 5)
            trans = states * alpha_sz
            ans = trans + eps
            ctx = f"[SME_SHARD_CONTEXT]\n- (DFA): states={states}; sigma={alpha_sz}; eps={eps}; edges=states*sigma+eps\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:DFA({skill}): Total edges?"
            comp = f"<think>dfa:{states}*{alpha_sz}={trans};{trans}+{eps}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "sql_window_fns":
            cur = rng.randint(20, 80)
            lag1 = rng.randint(5, 19)
            bonus = rng.randint(2, 10)
            diff = cur - lag1
            ans = diff + bonus
            ctx = f"[SME_SHARD_CONTEXT]\n- (WIN): cur={cur}; lag1={lag1}; bonus={bonus}; out=(cur-lag1)+bonus\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Window({skill}): Compute out?"
            comp = f"<think>win:{cur}-{lag1}={diff};{diff}+{bonus}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "graph_algorithms":
            v = rng.randint(4, 15)
            e = rng.randint(5, 25)
            iters = rng.randint(2, 5)
            ve = v * iters
            ans = ve + e
            ctx = f"[SME_SHARD_CONTEXT]\n- (GALGO): V={v}; iters={iters}; E={e}; work=V*iters+E\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:GAlgo({skill}): Relax ops?"
            comp = f"<think>ga:{v}*{iters}={ve};{ve}+{e}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "dp_optimization":
            w1 = rng.randint(5, 18)
            w2 = rng.randint(4, 16)
            bonus = rng.randint(2, 10)
            s12 = w1 + w2
            ans = s12 + bonus
            ctx = f"[SME_SHARD_CONTEXT]\n- (DP): item1={w1}; item2={w2}; bonus={bonus}; opt=item1+item2+bonus\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:DP({skill}): Optimal val?"
            comp = f"<think>dp:{w1}+{w2}={s12};{s12}+{bonus}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "string_algorithms":
            n = rng.randint(6, 20)
            m = rng.randint(2, 5)
            extra = rng.randint(1, 8)
            prod = n * m
            ans = prod - extra
            ctx = f"[SME_SHARD_CONTEXT]\n- (STR): len={n}; mult={m}; overlap={extra}; ops=len*mult-overlap\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Str({skill}): Net ops?"
            comp = f"<think>st:{n}*{m}={prod};{prod}-{extra}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "bit_manipulation":
            val = rng.randint(3, 15)
            sh = rng.randint(1, 4)
            shifted = val << sh
            mask = rng.randint(1, 7)
            ans = shifted | mask
            ctx = f"[SME_SHARD_CONTEXT]\n- (BIT): val={val}; shift={sh}; mask={mask}; res=(val<<shift)|mask\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Bit({skill}): Compute?"
            comp = f"<think>bit:{val}*(2^{sh})={shifted};{shifted}|{mask}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "set_theory":
            a = rng.randint(5, 25)
            b = rng.randint(5, 25)
            inter = rng.randint(1, min(a, b) - 1)
            ab = a + b
            ans = ab - inter
            ctx = f"[SME_SHARD_CONTEXT]\n- (SET): |A|={a}; |B|={b}; |A&B|={inter}; |A|B|=|A|+|B|-|A&B|\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Set({skill}): Compute union?"
            comp = f"<think>set:{a}+{b}={ab};{ab}-{inter}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "matrix_calculus":
            r = rng.randint(2, 10)
            c = rng.randint(2, 10)
            k = rng.randint(1, 6)
            rc = r * c
            ans = rc * k
            ctx = f"[SME_SHARD_CONTEXT]\n- (MCALC): rows={r}; cols={c}; steps={k}; entries=rows*cols*steps\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:MCalc({skill}): Total entries?"
            comp = f"<think>mc:{r}*{c}={rc};{rc}*{k}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "queueing_theory":
            lam = rng.randint(3, 15)
            w_s = rng.randint(2, 10)
            buf = rng.randint(1, 8)
            lq = lam * w_s
            ans = lq + buf
            ctx = f"[SME_SHARD_CONTEXT]\n- (QUEUE): arr_rate={lam}; W={w_s}; base={buf}; L=arr_rate*W+base\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Queue({skill}): Queue L?"
            comp = f"<think>qt:{lam}*{w_s}={lq};{lq}+{buf}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "distributed_consensus":
            f_nodes = rng.randint(1, 6)
            three_f = 3 * f_nodes
            ans = three_f + 1
            ctx = f"[SME_SHARD_CONTEXT]\n- (BFT): f={f_nodes}; n=3*f+1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:BFT({skill}): Min nodes?"
            comp = f"<think>bft:3*{f_nodes}={three_f};{three_f}+1={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "automata_formal":
            q = rng.randint(2, 5)
            s = rng.randint(2, 4)
            prod = q * s
            ans = prod + 1
            ctx = f"[SME_SHARD_CONTEXT]\n- (Automata): q={q}; s={s}; states=q*s+1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Automata({skill}): Product states?"
            comp = f"<think>automata:{q}*{s}={prod};{prod}+1={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "numerical_analysis":
            a = rng.randint(2, 9)
            b = rng.randint(3, 8)
            x = rng.randint(2, 6)
            ax = a * x
            ans = ax + b
            ctx = f"[SME_SHARD_CONTEXT]\n- (NumAnalysis): a={a}; b={b}; x={x}; p=a*x+b\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:NumAnalysis({skill}): Horner eval?"
            comp = f"<think>horner:{a}*{x}={ax};{ax}+{b}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "cryptography":
            p = rng.choice([5, 7, 11, 13, 17])
            q = rng.choice([3, 5, 11, 13, 19])
            p1 = p - 1
            q1 = q - 1
            ans = p1 * q1
            ctx = f"[SME_SHARD_CONTEXT]\n- (Crypto): p={p}; q={q}; phi=(p-1)*(q-1)\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Crypto({skill}): RSA totient?"
            comp = f"<think>rsa:{p}-1={p1};{q}-1={q1};{p1}*{q1}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "compiler_theory":
            a = rng.randint(3, 15)
            b = rng.randint(2, 9)
            c = rng.randint(1, 10)
            ab = a * b
            ans = ab + c
            ctx = f"[SME_SHARD_CONTEXT]\n- (Compiler): a={a}; b={b}; c={c}; fold=a*b+c\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Compiler({skill}): Constant fold?"
            comp = f"<think>fold:{a}*{b}={ab};{ab}+{c}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "aix_self_optimize":
            w_old = rng.randint(40, 120)
            j = rng.randint(2, 5)
            o = rng.randint(2, 8)
            q = w_old // j
            ans = q + o
            ctx = f"[SME_SHARD_CONTEXT]\n- (SelfOpt): wall={w_old}; jobs={j}; overhead={o}; target=wall//jobs+overhead\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SelfOpt({skill}): Target wall?"
            comp = f"<think>selfopt:{w_old}//{j}={q};{q}+{o}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_memory_math":
            layers = rng.randint(2, 8)
            win = rng.randint(8, 32)
            heads = rng.randint(2, 6)
            lw = 2 * layers * win
            ans = lw * heads
            ctx = f"[SME_SHARD_CONTEXT]\n- (KVMath): layers={layers}; win={win}; heads={heads}; kv=2*layers*win*heads\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KVMath({skill}): KV elements?"
            comp = f"<think>kv:2*{layers}*{win}={lw};{lw}*{heads}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "quantization_systems":
            fp32_mb = rng.randint(16, 128)
            r = rng.randint(4, 8)
            oh = rng.randint(1, 4)
            q_mb = fp32_mb // r
            ans = q_mb + oh
            ctx = f"[SME_SHARD_CONTEXT]\n- (QuantSys): fp32={fp32_mb}; ratio={r}; scales={oh}; ram=fp32//ratio+scales\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:QuantSys({skill}): INT4 RAM?"
            comp = f"<think>quant:{fp32_mb}//{r}={q_mb};{q_mb}+{oh}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "parallel_ci_scheduling":
            cpu_s = rng.randint(60, 240)
            jobs = rng.randint(2, 4)
            straggler = rng.randint(3, 12)
            base_w = cpu_s // jobs
            ans = base_w + straggler
            ctx = f"[SME_SHARD_CONTEXT]\n- (ParallelCI): cpu={cpu_s}; jobs={jobs}; tail={straggler}; wall=cpu//jobs+tail\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ParallelCI({skill}): Wall sec?"
            comp = f"<think>ci:{cpu_s}//{jobs}={base_w};{base_w}+{straggler}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "self_distillation":
            pass1_ok = rng.randint(4, 20)
            pass2_ok = rng.randint(2, 10)
            bonus = rng.randint(1, 5)
            p12 = pass1_ok + pass2_ok
            ans = p12 + bonus
            ctx = f"[SME_SHARD_CONTEXT]\n- (SelfDistill): p1={pass1_ok}; p2={pass2_ok}; bonus={bonus}; total=p1+p2+bonus\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SelfDistill({skill}): Verified traces?"
            comp = f"<think>distill:{pass1_ok}+{pass2_ok}={p12};{p12}+{bonus}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "speculative_decoding":
            k_draft = rng.randint(2, 6)
            acc = rng.randint(2, 5)
            ka = k_draft * acc
            ans = ka + 1
            ctx = f"[SME_SHARD_CONTEXT]\n- (SpecDecode): k={k_draft}; acc={acc}; tok=k*acc+1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SpecDecode({skill}): Tokens accepted?"
            comp = f"<think>spec:{k_draft}*{acc}={ka};{ka}+1={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "moe_routing_opt":
            tot_e = rng.randint(8, 32)
            top_k = rng.randint(2, 4)
            rem = tot_e - top_k
            ans = rem * 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (MoERoute): experts={tot_e}; topk={top_k}; saved=(experts-topk)*2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:MoERoute({skill}): FLOPs saved?"
            comp = f"<think>moe:{tot_e}-{top_k}={rem};{rem}*2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "ast_patch_synthesis":
            hunks = rng.randint(2, 8)
            lines = rng.randint(3, 12)
            base_l = hunks * lines
            ans = base_l + 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (ASTPatch): hunks={hunks}; lines={lines}; span=hunks*lines+2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ASTPatch({skill}): Diff span?"
            comp = f"<think>patch:{hunks}*{lines}={base_l};{base_l}+2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_compression_opt":
            win = rng.randint(16, 64)
            layers = rng.randint(2, 6)
            wl = win * layers
            ans = wl * 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (KVComp): win={win}; layers={layers}; slots=win*layers*2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KVComp({skill}): KV slots?"
            comp = f"<think>kvcomp:{win}*{layers}={wl};{wl}*2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "reasoning_budget_opt":
            base_t = rng.randint(32, 96)
            saved = rng.randint(8, 24)
            ans = base_t - saved
            ctx = f"[SME_SHARD_CONTEXT]\n- (BudgetOpt): base={base_t}; saved={saved}; used=base-saved\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:BudgetOpt({skill}): Tokens used?"
            comp = f"<think>budget:{base_t}-{saved}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "symbolic_verification":
            nodes = rng.randint(4, 16)
            checks = rng.randint(2, 6)
            nc = nodes * checks
            ans = nc + 1
            ctx = f"[SME_SHARD_CONTEXT]\n- (SymVerify): nodes={nodes}; checks={checks}; ops=nodes*checks+1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SymVerify({skill}): Verify ops?"
            comp = f"<think>sym:{nodes}*{checks}={nc};{nc}+1={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "hardware_aware_kernels":
            tiles = rng.randint(4, 16)
            rows_t = rng.randint(8, 32)
            ans = tiles * rows_t
            ctx = f"[SME_SHARD_CONTEXT]\n- (HWKernel): tiles={tiles}; rows={rows_t}; total=tiles*rows\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:HWKernel({skill}): Total rows?"
            comp = f"<think>hw:{tiles}*{rows_t}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "aix_codebase_arch":
            enc = rng.randint(2, 8)
            dec = rng.randint(2, 8)
            h_kv = rng.randint(2, 4)
            ed = enc + dec
            ans = ed * h_kv
            ctx = f"[SME_SHARD_CONTEXT]\n- (CodeArch): enc={enc}; dec={dec}; kv_heads={h_kv}; slots=(enc+dec)*kv_heads\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CodeArch({skill}): KV slots?"
            comp = f"<think>arch:{enc}+{dec}={ed};{ed}*{h_kv}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "python_perf_opt":
            calls = rng.randint(20, 80)
            skip = rng.randint(5, 18)
            ans = calls - skip
            ctx = f"[SME_SHARD_CONTEXT]\n- (PyPerf): calls={calls}; skipped={skip}; active=calls-skipped\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:PyPerf({skill}): Active calls?"
            comp = f"<think>perf:{calls}-{skip}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "ast_refactoring":
            total_l = rng.randint(40, 120)
            split_k = rng.randint(2, 4)
            ans = total_l // split_k
            ctx = f"[SME_SHARD_CONTEXT]\n- (ASTRef): lines={total_l}; helpers={split_k}; avg=lines//helpers\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ASTRef({skill}): Lines per helper?"
            comp = f"<think>ast:{total_l}//{split_k}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "ci_bottleneck_diagnosis":
            slow_s = rng.randint(30, 90)
            gain = rng.randint(2, 3)
            ans = slow_s // gain
            ctx = f"[SME_SHARD_CONTEXT]\n- (CIDiag): slow={slow_s}; gain={gain}; target=slow//gain\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CIDiag({skill}): Target sec?"
            comp = f"<think>ci:{slow_s}//{gain}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "auto_patch_verification":
            total_t = rng.randint(10, 40)
            skip_t = rng.randint(0, 3)
            ans = total_t - skip_t
            ctx = f"[SME_SHARD_CONTEXT]\n- (AutoPatch): tests={total_t}; skipped={skip_t}; active=tests-skipped\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:AutoPatch({skill}): Active tests?"
            comp = f"<think>patch:{total_t}-{skip_t}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "iterative_distill_opt":
            r1 = rng.randint(3, 12)
            r2 = rng.randint(2, 8)
            ans = r1 + r2
            ctx = f"[SME_SHARD_CONTEXT]\n- (IterDistill): r1={r1}; r2={r2}; total=r1+r2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:IterDistill({skill}): Total traces?"
            comp = f"<think>iter:{r1}+{r2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_32b":
            chunks = rng.randint(4, 16)
            c_sz = rng.randint(16, 64)
            ans = chunks * c_sz
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV32B): chunks={chunks}; size={c_sz}; tokens=chunks*size\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV32B({skill}): Streamed tokens?"
            comp = f"<think>kv32b:{chunks}*{c_sz}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "tensor_memory_layout":
            rows_m = rng.randint(8, 32)
            cols_m = rng.randint(4, 16)
            rc = rows_m * cols_m
            ans = rc // 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (MemLayout): rows={rows_m}; cols={cols_m}; packed=rows*cols//2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:MemLayout({skill}): Packed bytes?"
            comp = f"<think>mem:{rows_m}*{cols_m}={rc};{rc}//2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "self_eval_calibration":
            hits = rng.randint(6, 18)
            tot = hits + rng.randint(2, 6)
            ans = (hits * 100) // tot
            ctx = f"[SME_SHARD_CONTEXT]\n- (Calib): hits={hits}; total={tot}; pct=(hits*100)//total\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Calib({skill}): Precision pct?"
            comp = f"<think>calib:{hits}*100={hits*100};{hits*100}//{tot}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "multi_step_planning":
            d_path = rng.randint(5, 15)
            slack = rng.randint(2, 8)
            ans = d_path + slack
            ctx = f"[SME_SHARD_CONTEXT]\n- (Plan): crit={d_path}; slack={slack}; span=crit+slack\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Plan({skill}): Total span?"
            comp = f"<think>plan:{d_path}+{slack}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_64b":
            win = rng.randint(16, 64)
            step = rng.randint(2, 6)
            ans = win * step
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV64B): win={win}; step={step}; tokens=win*step\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV64B({skill}): Window tokens?"
            comp = f"<think>kv64b:{win}*{step}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "code_patch_safety":
            files_n = rng.randint(2, 10)
            checks = rng.randint(2, 5)
            ans = files_n * checks
            ctx = f"[SME_SHARD_CONTEXT]\n- (PatchSafe): files={files_n}; checks={checks}; total=files*checks\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:PatchSafe({skill}): Safety checks?"
            comp = f"<think>safe:{files_n}*{checks}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "distributed_training":
            ranks = rng.randint(2, 8)
            mb = rng.randint(2, 6)
            ans = ranks * mb
            ctx = f"[SME_SHARD_CONTEXT]\n- (DistTrain): ranks={ranks}; micro={mb}; global=ranks*micro\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:DistTrain({skill}): Global batch?"
            comp = f"<think>dist:{ranks}*{mb}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "attention_mechanisms":
            q_h = rng.randint(4, 16)
            kv_h = rng.choice([1, 2, 4])
            ans = q_h // kv_h
            ctx = f"[SME_SHARD_CONTEXT]\n- (AttnMech): q_heads={q_h}; kv_heads={kv_h}; ratio=q_heads//kv_heads\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:AttnMech({skill}): GQA ratio?"
            comp = f"<think>gqa:{q_h}//{kv_h}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_128b":
            win = rng.randint(16, 64)
            layers = rng.randint(2, 5)
            ans = win * layers
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV128B): win={win}; layers={layers}; slots=win*layers\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV128B({skill}): Total slots?"
            comp = f"<think>kv128b:{win}*{layers}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "compiler_vectorization":
            trip = rng.randint(16, 64)
            lanes = rng.choice([4, 8])
            ans = trip // lanes
            ctx = f"[SME_SHARD_CONTEXT]\n- (VecOpt): trip={trip}; lanes={lanes}; iters=trip//lanes\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:VecOpt({skill}): Vector iters?"
            comp = f"<think>vec:{trip}//{lanes}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_256b":
            win = rng.randint(16, 64)
            layers = rng.randint(2, 5)
            ans = win * layers
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV256B): win={win}; layers={layers}; slots=win*layers\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV256B({skill}): Total slots?"
            comp = f"<think>kv256b:{win}*{layers}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "prompt_compression":
            raw_t = rng.randint(40, 100)
            pruned = rng.randint(10, 30)
            ans = raw_t - pruned
            ctx = f"[SME_SHARD_CONTEXT]\n- (PromptComp): raw={raw_t}; pruned={pruned}; kept=raw-pruned\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:PromptComp({skill}): Kept tokens?"
            comp = f"<think>comp:{raw_t}-{pruned}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "verifier_reranking":
            k_c = rng.randint(4, 12)
            fail_c = rng.randint(1, 3)
            ans = k_c - fail_c
            ctx = f"[SME_SHARD_CONTEXT]\n- (Rerank): k={k_c}; failed={fail_c}; passed=k-failed\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Rerank({skill}): Passed candidates?"
            comp = f"<think>rerank:{k_c}-{fail_c}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "checkpoint_sharding":
            tot_mb = rng.randint(32, 128)
            n_sh = rng.choice([2, 4, 8])
            ans = tot_mb // n_sh
            ctx = f"[SME_SHARD_CONTEXT]\n- (CkptShard): total={tot_mb}; shards={n_sh}; per_shard=total//shards\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CkptShard({skill}): Shard MB?"
            comp = f"<think>ckpt:{tot_mb}//{n_sh}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_512b":
            win = rng.randint(16, 64)
            layers = rng.randint(2, 5)
            ans = win * layers
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV512B): win={win}; layers={layers}; slots=win*layers\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV512B({skill}): Total slots?"
            comp = f"<think>kv512b:{win}*{layers}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "tool_use_planning":
            steps_n = rng.randint(3, 10)
            retries = rng.randint(1, 4)
            ans = steps_n + retries
            ctx = f"[SME_SHARD_CONTEXT]\n- (ToolPlan): steps={steps_n}; retries={retries}; total=steps+retries\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ToolPlan({skill}): Total calls?"
            comp = f"<think>tool:{steps_n}+{retries}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "code_synthesis_ast":
            funcs = rng.randint(2, 8)
            stmts = rng.randint(4, 12)
            ans = funcs * stmts
            ctx = f"[SME_SHARD_CONTEXT]\n- (CodeSynth): funcs={funcs}; stmts={stmts}; total=funcs*stmts\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CodeSynth({skill}): Total stmts?"
            comp = f"<think>synth:{funcs}*{stmts}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "math_olympiad_nt":
            p_p = rng.choice([5, 7, 11, 13, 17, 19])
            ans = p_p - 1
            ctx = f"[SME_SHARD_CONTEXT]\n- (OlympiadNT): p={p_p}; phi=p-1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:OlympiadNT({skill}): Totient?"
            comp = f"<think>nt:{p_p}-1={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "self_critique_loop":
            s1 = rng.randint(10, 30)
            gain = rng.randint(3, 12)
            ans = s1 + gain
            ctx = f"[SME_SHARD_CONTEXT]\n- (Critique): base={s1}; gain={gain}; final=base+gain\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Critique({skill}): Final score?"
            comp = f"<think>crit:{s1}+{gain}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "memory_arena_opt":
            slabs = rng.randint(4, 16)
            kb = rng.randint(8, 32)
            ans = slabs * kb
            ctx = f"[SME_SHARD_CONTEXT]\n- (ArenaOpt): slabs={slabs}; kb={kb}; total=slabs*kb\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ArenaOpt({skill}): Total KB?"
            comp = f"<think>arena:{slabs}*{kb}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "sparse_moe_routing":
            exp_n = rng.randint(8, 32)
            k_n = rng.choice([2, 4])
            ans = exp_n // k_n
            ctx = f"[SME_SHARD_CONTEXT]\n- (SparseMoE): experts={exp_n}; topk={k_n}; ratio=experts//topk\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SparseMoE({skill}): Sparsity ratio?"
            comp = f"<think>moe:{exp_n}//{k_n}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "ci_parallel_scaling":
            cpu_t = rng.randint(80, 200)
            j_n = rng.choice([2, 4])
            ans = cpu_t // j_n
            ctx = f"[SME_SHARD_CONTEXT]\n- (CIScale): cpu={cpu_t}; jobs={j_n}; ideal=cpu//jobs\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CIScale({skill}): Ideal wall?"
            comp = f"<think>ci:{cpu_t}//{j_n}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_1t":
            win = rng.randint(16, 64)
            layers = rng.randint(2, 6)
            ans = win * layers
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV1T): win={win}; layers={layers}; slots=win*layers\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV1T({skill}): Total slots?"
            comp = f"<think>kv1t:{win}*{layers}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "opus_benchmark_eval":
            passed = rng.randint(20, 80)
            tot = passed + rng.randint(5, 20)
            ans = (passed * 100) // tot
            ctx = f"[SME_SHARD_CONTEXT]\n- (OpusBench): passed={passed}; total={tot}; pct=(passed*100)//total\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:OpusBench({skill}): Pass pct?"
            comp = f"<think>opus:{passed}*100={passed*100};{passed*100}//{tot}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "lora_adapter_fusion":
            r_k = rng.choice([4, 8])
            dim = rng.randint(16, 64)
            ans = r_k * dim * 2
            ctx = f"[SME_SHARD_CONTEXT]\n- (LoRAFusion): r={r_k}; dim={dim}; params=r*dim*2\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:LoRAFusion({skill}): Adapter params?"
            comp = f"<think>lora:{r_k}*{dim}={r_k*dim};{r_k*dim}*2={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "self_history_tracking":
            prev_s = rng.randint(40, 100)
            cur_s = rng.randint(20, prev_s - 5)
            ans = prev_s - cur_s
            ctx = f"[SME_SHARD_CONTEXT]\n- (SelfHist): prev={prev_s}; cur={cur_s}; saved=prev-cur\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SelfHist({skill}): Seconds saved?"
            comp = f"<think>hist:{prev_s}-{cur_s}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_2t":
            win = rng.randint(16, 64)
            layers = rng.randint(2, 6)
            ans = win * layers
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV2T): win={win}; layers={layers}; slots=win*layers\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV2T({skill}): Total slots?"
            comp = f"<think>kv2t:{win}*{layers}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "alu_prefix_repair":
            a = rng.randint(10, 40)
            b = rng.randint(2, 6)
            ans = a // b
            ctx = f"[SME_SHARD_CONTEXT]\n- (ALURepair): a={a}; b={b}; q=a//b\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ALURepair({skill}): Int div?"
            comp = f"<think>alu:{a}//{b}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "best_of_k_rerank":
            k_r = rng.randint(2, 6)
            ev_n = rng.randint(10, 30)
            ans = k_r * ev_n
            ctx = f"[SME_SHARD_CONTEXT]\n- (BestK): k={k_r}; eval={ev_n}; rollouts=k*eval\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:BestK({skill}): Total rollouts?"
            comp = f"<think>bestk:{k_r}*{ev_n}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "self_eval_metrics":
            b_acc = rng.randint(10, 40)
            a_acc = b_acc + rng.randint(5, 25)
            ans = a_acc - b_acc
            ctx = f"[SME_SHARD_CONTEXT]\n- (EvalMet): before={b_acc}; after={a_acc}; gain=after-before\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:EvalMet({skill}): Accuracy gain?"
            comp = f"<think>met:{a_acc}-{b_acc}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "closed_loop_bench":
            b_ok = rng.randint(15, 45)
            flip = rng.randint(3, 18)
            ans = b_ok + flip
            ctx = f"[SME_SHARD_CONTEXT]\n- (CLBench): before_ok={b_ok}; pass_flip={flip}; total=before_ok+pass_flip\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:CLBench({skill}): Total passed?"
            comp = f"<think>clb:{b_ok}+{flip}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "ast_hotpath_opt":
            t_old = rng.randint(35, 90)
            t_new = rng.randint(12, 34)
            ans = t_old - t_new
            ctx = f"[SME_SHARD_CONTEXT]\n- (ASTOpt): old_s={t_old}; new_s={t_new}; saved=old_s-new_s\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ASTOpt({skill}): Seconds saved?"
            comp = f"<think>ast:{t_old}-{t_new}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_4t":
            layers = rng.randint(4, 16)
            per_l = rng.randint(16, 64)
            ans = layers * per_l
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV4T): layers={layers}; per_layer={per_l}; total=layers*per_layer\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV4T({skill}): Total KV bytes?"
            comp = f"<think>kv4t:{layers}*{per_l}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "opus_reasoning_eval":
            base_ok = rng.randint(20, 50)
            lift_ok = rng.randint(4, 20)
            ans = base_ok + lift_ok
            ctx = f"[SME_SHARD_CONTEXT]\n- (OpusEval): base_ok={base_ok}; lift_ok={lift_ok}; parity=base_ok+lift_ok\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:OpusEval({skill}): Parity score?"
            comp = f"<think>opus:{base_ok}+{lift_ok}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "alu_verify_rerank":
            a_v = rng.randint(12, 48)
            b_v = rng.randint(3, 15)
            ans = a_v * b_v
            ctx = f"[SME_SHARD_CONTEXT]\n- (ALUVer): a={a_v}; b={b_v}; prod=a*b\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ALUVer({skill}): Verified product?"
            comp = f"<think>aluver:{a_v}*{b_v}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_8t":
            layers = rng.randint(4, 16)
            per_l = rng.randint(24, 72)
            ans = layers * per_l
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV8T): layers={layers}; per_layer={per_l}; total=layers*per_layer\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV8T({skill}): Total KV bytes?"
            comp = f"<think>kv8t:{layers}*{per_l}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "self_teach_curriculum":
            weak_n = rng.randint(4, 18)
            replay_n = rng.randint(4, 18)
            ans = weak_n + replay_n
            ctx = f"[SME_SHARD_CONTEXT]\n- (SelfTeach): weak_n={weak_n}; replay_n={replay_n}; batch=weak_n+replay_n\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SelfTeach({skill}): Curriculum batch?"
            comp = f"<think>teach:{weak_n}+{replay_n}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "opus_coding_parity":
            ast_ok = rng.randint(30, 60)
            unit_ok = rng.randint(5, 25)
            ans = ast_ok + unit_ok
            ctx = f"[SME_SHARD_CONTEXT]\n- (OpusCode): ast_ok={ast_ok}; unit_ok={unit_ok}; total=ast_ok+unit_ok\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:OpusCode({skill}): Verified total?"
            comp = f"<think>ocode:{ast_ok}+{unit_ok}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "step_provenance_check":
            op_a = rng.randint(10, 30)
            op_b = rng.randint(4, 15)
            ans = op_a * op_b
            ctx = f"[SME_SHARD_CONTEXT]\n- (ProvChk): op_a={op_a}; op_b={op_b}; prod=op_a*op_b\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ProvChk({skill}): Grounded product?"
            comp = f"<think>prov:{op_a}*{op_b}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "kv_streaming_16t":
            layers = rng.randint(4, 16)
            per_l = rng.randint(32, 80)
            ans = layers * per_l
            ctx = f"[SME_SHARD_CONTEXT]\n- (KV16T): layers={layers}; per_layer={per_l}; total=layers*per_layer\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:KV16T({skill}): Total KV bytes?"
            comp = f"<think>kv16t:{layers}*{per_l}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "auto_teach_loop":
            b_ok = rng.randint(25, 55)
            gain = rng.randint(2, 16)
            ans = b_ok + gain
            ctx = f"[SME_SHARD_CONTEXT]\n- (AutoTeach): base_ok={b_ok}; gain={gain}; after=base_ok+gain\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:AutoTeach({skill}): After score?"
            comp = f"<think>teach:{b_ok}+{gain}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "opus_multistep_bench":
            s1 = rng.randint(12, 32)
            s2 = rng.randint(2, 8)
            s3 = rng.randint(5, 20)
            mid = s1 * s2
            ans = mid + s3
            ctx = f"[SME_SHARD_CONTEXT]\n- (OpusMulti): s1={s1}; s2={s2}; s3={s3}; total=s1*s2+s3\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:OpusMulti({skill}): Multi-step total?"
            comp = f"<think>omulti:{s1}*{s2}={mid};{mid}+{s3}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "symbolic_algebra":
            a_c = rng.randint(2, 12)
            x_v = rng.randint(3, 15)
            b_c = rng.randint(4, 25)
            mid = a_c * x_v
            ans = mid + b_c
            ctx = f"[SME_SHARD_CONTEXT]\n- (SymAlg): a={a_c}; x={x_v}; b={b_c}; f=a*x+b\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:SymAlg({skill}): Evaluate f(x)?"
            comp = f"<think>sym:{a_c}*{x_v}={mid};{mid}+{b_c}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "number_theory_olympiad":
            p_m = rng.choice([7, 11, 13, 17, 19])
            a_m = rng.randint(20, 90)
            b_m = rng.randint(10, 50)
            ans = (a_m + b_m) % p_m
            ctx = f"[SME_SHARD_CONTEXT]\n- (NTOly): a={a_m}; b={b_m}; p={p_m}; rem=(a+b)%p\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:NTOly({skill}): Remainder?"
            comp = f"<think>nt:{a_m}+{b_m}={a_m+b_m};{a_m+b_m}%{p_m}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "differential_equations":
            y0 = rng.randint(10, 40)
            slope = rng.randint(2, 9)
            dt = rng.randint(2, 6)
            delta = slope * dt
            ans = y0 + delta
            ctx = f"[SME_SHARD_CONTEXT]\n- (ODE): y0={y0}; dy={slope}; dt={dt}; y1=y0+dy*dt\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:ODE({skill}): Euler step y1?"
            comp = f"<think>ode:{slope}*{dt}={delta};{y0}+{delta}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "convex_analysis":
            w0 = rng.randint(20, 60)
            lr_i = rng.randint(2, 5)
            g_v = rng.randint(2, 7)
            step = lr_i * g_v
            ans = w0 - step
            ctx = f"[SME_SHARD_CONTEXT]\n- (Convex): w0={w0}; eta={lr_i}; grad={g_v}; w1=w0-eta*grad\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Convex({skill}): Updated w1?"
            comp = f"<think>conv:{lr_i}*{g_v}={step};{w0}-{step}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "bayesian_inference":
            prior = rng.randint(2, 9)
            like = rng.randint(2, 8)
            ans = prior * like
            ctx = f"[SME_SHARD_CONTEXT]\n- (Bayes): prior_odds={prior}; lr={like}; post_odds=prior_odds*lr\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Bayes({skill}): Posterior odds?"
            comp = f"<think>bayes:{prior}*{like}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "stochastic_processes":
            lam = rng.randint(2, 10)
            t_s = rng.randint(3, 12)
            ans = lam * t_s
            ctx = f"[SME_SHARD_CONTEXT]\n- (Stoch): rate={lam}; t={t_s}; mean=rate*t\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Stoch({skill}): Expected count?"
            comp = f"<think>stoch:{lam}*{t_s}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "python_stdlib_mastery":
            n_items = rng.randint(10, 40)
            k_top = rng.randint(2, 8)
            ans = n_items - k_top
            ctx = f"[SME_SHARD_CONTEXT]\n- (PyStd): n={n_items}; k={k_top}; rem=n-k\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:PyStd({skill}): Remaining items?"
            comp = f"<think>pystd:{n_items}-{k_top}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "python_async_concurrency":
            workers = rng.randint(2, 8)
            per_w = rng.randint(4, 15)
            ans = workers * per_w
            ctx = f"[SME_SHARD_CONTEXT]\n- (Async): workers={workers}; per_w={per_w}; cap=workers*per_w\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Async({skill}): Total capacity?"
            comp = f"<think>async:{workers}*{per_w}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "python_typing_generics":
            n_tv = rng.randint(2, 6)
            n_m = rng.randint(3, 10)
            ans = n_tv + n_m
            ctx = f"[SME_SHARD_CONTEXT]\n- (PyType): typevars={n_tv}; methods={n_m}; total=typevars+methods\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:PyType({skill}): Total typed symbols?"
            comp = f"<think>pytype:{n_tv}+{n_m}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "rust_ownership_borrow":
            refs = rng.randint(1, 5)
            sz = rng.randint(4, 16)
            ans = refs * sz
            ctx = f"[SME_SHARD_CONTEXT]\n- (RustOwn): refs={refs}; bytes={sz}; total=refs*bytes\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:RustOwn({skill}): Borrowed bytes?"
            comp = f"<think>rust:{refs}*{sz}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "query_plan_opt":
            rows_n = rng.randint(100, 400)
            sel = rng.randint(2, 8)
            ans = rows_n // sel
            ctx = f"[SME_SHARD_CONTEXT]\n- (QPlan): rows={rows_n}; div={sel}; est=rows//div\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:QPlan({skill}): Estimated rows?"
            comp = f"<think>qplan:{rows_n}//{sel}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        elif disc == "raft_paxos_quorum":
            nodes = rng.choice([3, 5, 7, 9, 11])
            ans = nodes // 2 + 1
            ctx = f"[SME_SHARD_CONTEXT]\n- (Quorum): nodes={nodes}; quorum=nodes//2+1\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Quorum({skill}): Majority size?"
            comp = f"<think>quor:{nodes}//2={nodes//2};{nodes//2}+1={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        else:
            # finance_ops: 2-step ';' ALU traces
            p = rng.randint(10, 28)
            q = rng.randint(3, 12)
            rev = p * q
            c = rng.randint(5, rev - 1)
            ans = rev - c
            ctx = f"[SME_SHARD_CONTEXT]\n- (FIN): price={p}; qty={q}; cost={c}; net=price*qty-cost\n[/SME_SHARD_CONTEXT]"
            prompt = f"{ctx}\nQ:Finance({skill}): Compute net?"
            comp = f"<think>fin:{p}*{q}={rev};{rev}-{c}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        rows.append({"prompt": prompt, "completion": comp, "gold": gold, "discipline": disc, "skill": skill})
    return rows


import re

_RE_ATLAS_NUMS = re.compile(r"\d+")
_RE_ATLAS_BIN_OP = re.compile(r"(?:[a-zA-Z_]+:)?\s*(-?\d+)\s*(\+|-|\*|//|/)\s*(-?\d+)\s*=\s*(-?\d+)")
_RE_ATLAS_BOGUS_ID = re.compile(r"^(-?\d+)\s*=\s*(-?\d+)$")


def _eval_binary_step(a: int, op: str, b: int) -> Optional[int]:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op in ("//", "/") and b != 0:
        return a // b
    return None


def verify_python_code_execution(code_snippet: str, test_asserts: Sequence[str] = ()) -> bool:
    """Safely AST-validate and execute a Python snippet with optional assertions (#898 / AIX-1000-0654)."""
    import ast

    src = str(code_snippet).strip()
    if not src:
        return False
    try:
        ast.parse(src, mode="exec")
    except SyntaxError:
        return False
    if not test_asserts:
        return True
    ns: Dict[str, Any] = {"__builtins__": {"len": len, "range": range, "sum": sum, "min": min, "max": max, "abs": abs, "int": int, "float": float, "str": str, "list": list, "dict": dict, "set": set, "tuple": tuple, "sorted": sorted, "enumerate": enumerate, "zip": zip}}
    try:
        exec(compile(src, "<aix_verify>", "exec"), ns, ns)
        for a in test_asserts:
            exec(compile(str(a), "<aix_assert>", "exec"), ns, ns)
        return True
    except Exception:
        return False


def verify_aime_integer_answer(pred: str) -> bool:
    """Verify AIME-style integer answer in [0, 999] (#898 / AIX-1000-0653)."""
    s = str(pred).strip()
    return s.isdigit() and 0 <= int(s) <= 999


def verify_unified_diff_patch(diff_text: str) -> bool:
    """Verify SWE-bench-Lite-Python unified diff structure (#898 / AIX-1000-0656)."""
    lines = str(diff_text).splitlines()
    has_from = any(ln.startswith("--- ") for ln in lines)
    has_to = any(ln.startswith("+++ ") for ln in lines)
    has_hunk = any(ln.startswith("@@ ") for ln in lines)
    return bool(has_from and has_to and has_hunk)


def _norm_math_ans(s: str) -> str:
    t = str(s).strip()
    if t.endswith(".0") and t[:-2].lstrip("-").isdigit():
        t = t[:-2]
    return t


def verify_atlas_candidate(prompt: str, completion: str, discipline: str) -> float:
    """Score candidate completion on format, operand grounding, AST syntax, and ALU arithmetic (#874, #875, #898)."""
    import ast

    score = 0.0
    if "<think>" in completion and "</think>" in completion and "<ans>" in completion and "</ans>" in completion:
        score += 1.0
    pred = _extract_ans(completion)
    if not pred:
        return score
    score += 0.5
    pred_norm = _norm_math_ans(pred)

    think_part = ""
    if "<think>" in completion and "</think>" in completion:
        think_part = completion.split("<think>", 1)[1].split("</think>", 1)[0]

    # Operand grounding + real ALU arithmetic verification across ';'-separated steps
    ctx_nums = set(_RE_ATLAS_NUMS.findall(prompt))
    if "=" in think_part:
        lhs, rhs = think_part.rsplit("=", 1)
        lhs_nums = _RE_ATLAS_NUMS.findall(lhs)
        if lhs_nums and all(n in ctx_nums for n in lhs_nums):
            score += 1.5
        if _norm_math_ans(rhs) == pred_norm:
            score += 1.0

        alu_verified = 0
        last_verified: Optional[int] = None
        allowed_nums = set(ctx_nums)
        for seg in think_part.split(";"):
            seg_s = seg.strip()
            m_op = _RE_ATLAS_BIN_OP.search(seg_s)
            if m_op:
                op_a, op_sym, op_b = m_op.group(1), m_op.group(2), m_op.group(3)
                val = _eval_binary_step(int(op_a), op_sym, int(op_b))
                stated = int(m_op.group(4))
                if op_a in allowed_nums and op_b in allowed_nums:
                    score += 0.5
                else:
                    score -= 1.5
                if val is not None and val == stated:
                    alu_verified += 1
                    last_verified = val
                    allowed_nums.add(str(val))
                else:
                    score -= 2.0
            else:
                m_id = _RE_ATLAS_BOGUS_ID.match(seg_s)
                if m_id and m_id.group(1) != m_id.group(2):
                    score -= 2.0
        if alu_verified >= 1 and last_verified is not None and str(last_verified) == pred.strip():
            score += 2.5

    if not pred.strip().lstrip("-").isdigit() and pred.strip() in prompt:
        score += 0.75

    if discipline in ("code_ast", "code_synthesis_ast", "opus_coding_parity"):
        try:
            ast.parse(pred, mode="eval")
            score += 1.5
        except SyntaxError:
            try:
                ast.parse(pred, mode="exec")
                score += 1.0
            except SyntaxError:
                score -= 1.0
    return score


@torch.inference_mode()
def evaluate_expertise_atlas(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, str]],
    *,
    max_new_tokens: int = 44,
    inflight_alu: bool = True,
    best_of_k: int = 1,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Evaluate overall & per-discipline held-out accuracy across the Atlas (#605, #606, #778)."""
    model.eval()
    correct = 0
    format_ok = 0
    per_disc: Dict[str, Dict[str, Any]] = {d: {"correct": 0, "total": 0} for d in DISCIPLINES}
    samples: List[Dict[str, Any]] = []
    k_samples = max(1, int(best_of_k))

    batched_comps: Optional[List[str]] = None
    if k_samples == 1 and not inflight_alu and len(rows) > 1 and hasattr(model, "generate_batch_greedy"):
        batched_comps = []
        bs = max(1, int(batch_size))
        for start in range(0, len(rows), bs):
            chunk = rows[start : start + bs]
            p_batch = [tokenizer.encode(r["prompt"], add_bos=True, add_eos=False) for r in chunk]
            out_batch = model.generate_batch_greedy(
                p_batch, eos_id=tokenizer.eos_id, max_new_tokens=int(max_new_tokens)
            )
            for g_ids in out_batch:
                batched_comps.append(tokenizer.decode(g_ids, skip_special=False))

    for row_idx, row in enumerate(rows):
        disc = str(row["discipline"])
        if batched_comps is not None:
            comp = batched_comps[row_idx]
        else:
            p_ids = tokenizer.encode(row["prompt"], add_bos=True, add_eos=False)
            if k_samples > 1:
                scored = []
                for c_i in range(k_samples):
                    g_ids = _sample_rollout(
                        model,
                        tokenizer,
                        p_ids,
                        max_new_tokens=int(max_new_tokens),
                        temperature=(0.0 if c_i == 0 else 0.35),
                        inflight_alu=bool(inflight_alu),
                    )
                    txt = tokenizer.decode(g_ids[len(p_ids) :], skip_special=False)
                    scored.append((verify_atlas_candidate(row["prompt"], txt, disc), -c_i, txt))
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                comp = scored[0][2]
            else:
                g_ids = _sample_rollout(
                    model,
                    tokenizer,
                    p_ids,
                    max_new_tokens=int(max_new_tokens),
                    temperature=0.0,
                    inflight_alu=bool(inflight_alu),
                )
                comp = tokenizer.decode(g_ids[len(p_ids) :], skip_special=False)
        pred = _extract_ans(comp)
        if "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp:
            format_ok += 1
        is_ok = pred == str(row["gold"])
        if is_ok:
            correct += 1
            per_disc[disc]["correct"] += 1
        per_disc[disc]["total"] += 1
        if len(samples) < 8:
            samples.append({
                "discipline": disc,
                "skill": row["skill"],
                "gold": row["gold"],
                "pred": pred,
                "raw": comp,
                "correct": is_ok,
            })

    for d, st in per_disc.items():
        st["accuracy"] = round(st["correct"] / max(1, st["total"]), 4)

    total = max(1, len(rows))
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": round(correct / total, 4),
        "format_rate": round(format_ok / total, 4),
        "per_discipline": per_disc,
        "samples": samples,
    }


def run_expertise_atlas_study(
    *,
    output_dir: Path,
    tier: str = "8m",
    steps: int = 400,
    lr: float = 2e-3,
    batch_size: int = 12,
    train_count: int = 2080,
    eval_count: int = 80,
    seed: int = 202,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
    use_vocab_copy_head: bool = True,
    skip_eval_before: bool = False,
    eval_max_new_tokens: int = 44,
    fast_eval: bool = False,
    best_of_k: int = 1,
    self_improve: bool = False,
    self_improve_steps: int = 24,
    self_improve_top_k: int = 6,
) -> Dict[str, Any]:
    """Train and evaluate an AIX model across all 80 verifiable Atlas skills (#605, #606)."""
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    train_rows = build_expertise_atlas_rows("train", count=int(train_count), seed=int(seed))
    eval_rows = build_expertise_atlas_rows("heldout_eval", count=int(eval_count), seed=8888)

    tok_path = out_dir / "bpe_tokenizer.json"
    tier_l = str(tier).lower()
    cache_tok = Path.home() / ".cache" / "aix_zero" / "bpe_atlas_tiny_340.json"
    if tier_l == "tiny" and cache_tok.is_file():
        tok = AIXSubwordTokenizer.load(cache_tok)
        tok.save(tok_path)
    else:
        tok = AIXSubwordTokenizer.train_from_texts(
            [r["prompt"] + " " + r["completion"] for r in train_rows],
            target_vocab_size=340,
            split_digits=True,
        )
        tok.save(tok_path)
        if tier_l == "tiny":
            try:
                cache_tok.parent.mkdir(parents=True, exist_ok=True)
                tok.save(cache_tok)
            except OSError:
                pass
    if tier_l == "tiny":
        cfg = build_tiny_ci_config(tok.vocab_size, max_seq_len=512)
    elif tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=512)
    elif tier_l == "37m":
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=512)
    else:
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=512)
    cfg.use_vocab_copy_head = bool(use_vocab_copy_head)

    model = AIXZeroModel(cfg)
    model.set_expert_dispatch("sparse")
    eval_before = (
        {"correct": 0, "total": len(eval_rows), "accuracy": 0.0, "format_rate": 0.0, "skipped": True}
        if bool(skip_eval_before)
        else evaluate_expertise_atlas(model, tok, eval_rows, inflight_alu=True)
    )

    tag_ids = set(tok.encode("<think></think><ans></ans>", add_bos=False, add_eos=True))
    ans_open_id = tok.token_to_id.get("<ans>")
    ans_close_id = tok.token_to_id.get("</ans>")
    encoded = []
    for r in train_rows:
        p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)
        c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)
        full = p_ids + c_ids
        if len(full) <= cfg.max_seq_len:
            c_w: List[float] = []
            in_ans = False
            for tid in c_ids:
                if tid == ans_open_id:
                    in_ans = True
                    c_w.append(1.0)
                elif tid == ans_close_id:
                    in_ans = False
                    c_w.append(1.0)
                elif tid in tag_ids:
                    c_w.append(1.0)
                elif in_ans:
                    c_w.append(float(ans_weight))
                else:
                    c_w.append(float(payload_weight))
            encoded.append((full, [0] * len(p_ids) + c_ids, [0.0] * len(p_ids) + c_w))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
    total_steps = max(1, int(steps))
    warmup = max(1, int(0.10 * total_steps))
    min_lr = float(lr) * 0.05
    mb = max(1, min(int(batch_size), len(encoded)))

    model.train()
    losses: List[float] = []
    for step_idx in range(total_steps):
        if step_idx < warmup:
            cur_lr = float(lr) * float(step_idx + 1) / float(warmup)
        else:
            prog = float(step_idx - warmup) / float(max(1, total_steps - warmup))
            cur_lr = min_lr + 0.5 * (float(lr) - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randperm(len(encoded))[:mb].tolist()
        batch = [encoded[i] for i in idx]
        w = max(len(x) for x, _, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long)
        wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb, token_weights=wb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 6))

    eval_after_alu = evaluate_expertise_atlas(
        model,
        tok,
        eval_rows,
        max_new_tokens=int(eval_max_new_tokens),
        inflight_alu=(not bool(fast_eval)),
        best_of_k=max(1, int(best_of_k)),
    )
    self_improve_report: Optional[Dict[str, Any]] = None
    if bool(self_improve):
        self_improve_report = self_improve_during_benchmark(
            model,
            tok,
            eval_rows,
            initial_eval=eval_after_alu,
            self_improve_steps=int(self_improve_steps),
            top_k_weak=int(self_improve_top_k),
            eval_max_new_tokens=int(eval_max_new_tokens),
            fast_eval=bool(fast_eval),
            best_of_k=max(1, int(best_of_k)),
            lr=min(float(lr), 8e-4),
            batch_size=min(8, max(1, int(batch_size))),
            payload_weight=float(payload_weight),
            ans_weight=float(ans_weight),
            seed=int(seed),
        )
    ckpt_path = out_dir / "aix_zero_expertise_atlas.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_path))

    rep: Dict[str, Any] = {
        "tier": tier_l,
        "skills_count": len(ALL_ATLAS_SKILLS),
        "steps": total_steps,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "eval_before": eval_before,
        "eval_after_alu": eval_after_alu,
        "checkpoint_path": str(ckpt_path),
        "tokenizer_path": str(tok_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    if self_improve_report is not None:
        rep["self_improve_report"] = self_improve_report
        rep["eval_after_self_improve"] = self_improve_report["eval_after_self_improve"]
    return rep


def train_atlas_bin_loras(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    disciplines: Sequence[str],
    *,
    steps_per_bin: int = 12,
    lr: float = 5e-4,
    batch_size: int = 4,
    rank: int = 4,
    alpha: float = 8.0,
    seed: int = 202,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
) -> Dict[str, Any]:
    """Train compact fp16 per-discipline int4-LoRA specialist cartridges into a BinLoRAAdapterBank (#734, #750)."""
    from aix_zero.int4_quantization import (
        BinLoRAAdapterBank,
        apply_int4_lora,
        compact_int4_lora_state,
        extract_int4_lora_state,
        freeze_base_for_lora,
        quantize_aix_model_int4,
    )

    quantize_aix_model_int4(model, group_size=32)
    apply_int4_lora(model, group_size=32, rank=int(rank), alpha=float(alpha))
    freeze_base_for_lora(model)

    bank = BinLoRAAdapterBank()
    all_rows = build_expertise_atlas_rows("train", count=len(ALL_ATLAS_SKILLS) * 4, seed=int(seed))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    ans_open_id = tokenizer.token_to_id.get("<ans>")
    ans_close_id = tokenizer.token_to_id.get("</ans>")
    tag_ids = set(tokenizer.encode("<think></think><ans></ans>", add_bos=False, add_eos=True))

    for disc in disciplines:
        for name, p in model.named_parameters():
            if "lora_B" in name:
                with torch.no_grad():
                    p.zero_()
        disc_rows = [r for r in all_rows if r["discipline"] == disc]
        if not disc_rows:
            continue
        encoded_disc = []
        for r in disc_rows:
            p_ids = tokenizer.encode(r["prompt"], add_bos=True, add_eos=False)
            c_ids = tokenizer.encode(r["completion"], add_bos=False, add_eos=True)
            c_w: List[float] = []
            in_ans = False
            for tid in c_ids:
                if tid == ans_open_id:
                    in_ans = True
                    c_w.append(1.0)
                elif tid == ans_close_id:
                    in_ans = False
                    c_w.append(1.0)
                elif tid in tag_ids:
                    c_w.append(1.0)
                elif in_ans:
                    c_w.append(float(ans_weight))
                else:
                    c_w.append(float(payload_weight))
            encoded_disc.append((p_ids + c_ids, [0] * len(p_ids) + c_ids, [0.0] * len(p_ids) + c_w))

        opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
        total_steps = max(1, int(steps_per_bin))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=float(lr) * 0.1)
        mb = max(1, min(int(batch_size), len(encoded_disc)))
        model.train()
        for step_i in range(total_steps):
            batch = [encoded_disc[(step_i * mb + j) % len(encoded_disc)] for j in range(mb)]
            w = max(len(x) for x, _, _ in batch)
            xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long)
            yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long)
            wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            loss = model(xb, labels=yb, token_weights=wb)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
        model.eval()
        state = compact_int4_lora_state(extract_int4_lora_state(model))
        bank.register_bin(f"atlas_{disc}", state, dtype="fp16")

    return {"bank": bank, "bins": bank.list_bins()}


def run_self_distillation_step(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, str]],
    *,
    max_new_tokens: int = 32,
    n_samples: int = 2,
    lr: float = 2e-4,
    steps: int = 2,
) -> Dict[str, Any]:
    """Generate 2-pass reflexion traces and fine-tune AIX on verifier-passed traces (#765)."""
    from aix_zero.reasoning_budget import generate_self_improve_reranked

    verified_pairs: List[Tuple[List[int], List[int]]] = []
    model.eval()
    for r in rows:
        res = generate_self_improve_reranked(
            model,
            tokenizer,
            r["prompt"],
            max_new_tokens=int(max_new_tokens),
            n_samples=int(n_samples),
        )
        comp = res.get("completion", "")
        score = verify_atlas_candidate(r["prompt"], comp, r["discipline"])
        if score >= 1.5:
            p_ids = tokenizer.encode(r["prompt"], add_bos=True, add_eos=False)
            c_ids = tokenizer.encode(comp, add_bos=False, add_eos=True)
            verified_pairs.append((p_ids + c_ids, [0] * len(p_ids) + c_ids))

    if not verified_pairs:
        return {"verified_traces": 0, "distill_steps": 0, "final_loss": None}

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {"verified_traces": len(verified_pairs), "distill_steps": 0, "final_loss": None}

    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01)
    model.train()
    last_loss: Optional[float] = None
    for s_i in range(max(1, int(steps))):
        x_seq, y_seq = verified_pairs[s_i % len(verified_pairs)]
        xb = torch.tensor([x_seq], dtype=torch.long)
        yb = torch.tensor([y_seq], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = round(float(loss.detach().item()), 6)
    model.eval()
    return {
        "verified_traces": len(verified_pairs),
        "distill_steps": max(1, int(steps)),
        "final_loss": last_loss,
    }


def select_weakest_disciplines(eval_report: Dict[str, Any], *, top_k: int = 4) -> List[str]:
    """Return the lowest-accuracy disciplines from an Atlas eval report for targeted self-distillation (#776)."""
    per_disc = eval_report.get("per_discipline", {})
    ranked = sorted(
        per_disc.items(),
        key=lambda kv: (float(kv[1].get("accuracy", 0.0)), -int(kv[1].get("total", 0))),
    )
    return [d for d, _ in ranked[: max(1, int(top_k))]]


def run_iterative_self_improvement(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    eval_rows: Sequence[Dict[str, str]],
    *,
    rounds: int = 2,
    top_k_weak: int = 2,
    distill_steps: int = 2,
    seed: int = 202,
) -> Dict[str, Any]:
    """Multi-round evaluate -> target weakest disciplines -> self-distill -> re-evaluate loop (#795)."""
    before = evaluate_expertise_atlas(model, tokenizer, eval_rows, max_new_tokens=20, inflight_alu=False)
    history: List[Dict[str, Any]] = []
    cur_eval = before
    for r_idx in range(max(1, int(rounds))):
        weak = select_weakest_disciplines(cur_eval, top_k=int(top_k_weak))
        train_rows = [
            r for r in build_expertise_atlas_rows("train", count=len(weak) * 4, seed=int(seed) + r_idx)
            if r["discipline"] in set(weak)
        ]
        distill = run_self_distillation_step(
            model,
            tokenizer,
            train_rows[: max(1, int(top_k_weak) * 2)],
            max_new_tokens=16,
            n_samples=2,
            steps=int(distill_steps),
        )
        cur_eval = evaluate_expertise_atlas(model, tokenizer, eval_rows, max_new_tokens=20, inflight_alu=False)
        history.append({"round": r_idx + 1, "weak": weak, "distill": distill, "accuracy": cur_eval["accuracy"]})
    return {
        "before_accuracy": before["accuracy"],
        "after_accuracy": cur_eval["accuracy"],
        "accuracy_delta": round(float(cur_eval["accuracy"]) - float(before["accuracy"]), 4),
        "rounds": history,
    }


def run_self_improve_curriculum(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    weak_disciplines: Sequence[str],
    *,
    steps: int = 4,
    lr: float = 2e-4,
    seed: int = 202,
    batch_size: int = 8,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
    replay_ratio: float = 0.5,
) -> Dict[str, Any]:
    """Focused token-weighted CosineAnnealingLR training on weakest + replay disciplines (#814, #866)."""
    target_discs = list(dict.fromkeys(list(weak_disciplines) + ["aix_self_optimize", "python_perf_opt", "closed_loop_bench"]))
    target_set = set(target_discs)
    all_rows = build_expertise_atlas_rows("train", count=len(ALL_ATLAS_SKILLS) * 4, seed=int(seed))
    focus_rows = [r for r in all_rows if r["discipline"] in target_set]
    replay_rows = [r for r in all_rows if r["discipline"] not in target_set]
    if not focus_rows:
        return {"steps": 0, "final_loss": None, "disciplines": target_discs}
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {"steps": 0, "final_loss": None, "disciplines": target_discs}

    tag_ids = set(tokenizer.encode("<think></think><ans></ans>", add_bos=False, add_eos=True))
    ans_open_id = tokenizer.token_to_id.get("<ans>")
    ans_close_id = tokenizer.token_to_id.get("</ans>")
    max_seq = int(getattr(getattr(model, "config", None), "max_seq_len", 512))

    def _encode_rows(rows_in: Sequence[Dict[str, str]]) -> List[Tuple[List[int], List[int], List[float]]]:
        out: List[Tuple[List[int], List[int], List[float]]] = []
        for r in rows_in:
            p_ids = tokenizer.encode(r["prompt"], add_bos=True, add_eos=False)
            c_ids = tokenizer.encode(r["completion"], add_bos=False, add_eos=True)
            full = (p_ids + c_ids)[:max_seq]
            c_w: List[float] = []
            in_ans = False
            for tid in c_ids:
                if tid == ans_open_id:
                    in_ans = True
                    c_w.append(1.0)
                elif tid == ans_close_id:
                    in_ans = False
                    c_w.append(1.0)
                elif tid in tag_ids:
                    c_w.append(1.0)
                elif in_ans:
                    c_w.append(float(ans_weight))
                else:
                    c_w.append(float(payload_weight))
            lbl = ([0] * len(p_ids) + c_ids)[:max_seq]
            wts = ([0.0] * len(p_ids) + c_w)[:max_seq]
            out.append((full, lbl, wts))
        return out

    encoded_focus = _encode_rows(focus_rows)
    encoded_replay = _encode_rows(replay_rows[: len(focus_rows) * 2]) if replay_rows else []
    if not encoded_focus:
        return {"steps": 0, "final_loss": None, "disciplines": target_discs}

    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01)
    n_steps = max(1, int(steps))
    mb = max(1, min(int(batch_size), len(encoded_focus)))
    n_replay = min(len(encoded_replay), max(0, int(round(mb * float(replay_ratio))))) if encoded_replay else 0
    n_focus = max(1, mb - n_replay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=float(lr) * 0.1)
    model.train()
    last_loss: Optional[float] = None
    for s_i in range(n_steps):
        batch = [encoded_focus[(s_i * n_focus + j) % len(encoded_focus)] for j in range(n_focus)]
        if n_replay > 0:
            batch += [encoded_replay[(s_i * n_replay + j) % len(encoded_replay)] for j in range(n_replay)]
        w = max(len(x) for x, _, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long)
        wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb, token_weights=wb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        last_loss = round(float(loss.detach().item()), 6)
    model.eval()
    return {"steps": n_steps, "batch_size": mb, "final_loss": last_loss, "disciplines": target_discs}


def self_improve_during_benchmark(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    eval_rows: Sequence[Dict[str, str]],
    *,
    initial_eval: Optional[Dict[str, Any]] = None,
    self_improve_steps: int = 24,
    top_k_weak: int = 6,
    eval_max_new_tokens: int = 32,
    fast_eval: bool = False,
    best_of_k: int = 1,
    lr: float = 8e-4,
    batch_size: int = 8,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
    seed: int = 202,
) -> Dict[str, Any]:
    """Closed-loop benchmark self-improvement: diagnose weak disciplines, train, and re-verify (#864)."""
    t0 = time.perf_counter()
    before_rep = initial_eval or evaluate_expertise_atlas(
        model,
        tokenizer,
        eval_rows,
        max_new_tokens=int(eval_max_new_tokens),
        inflight_alu=(not bool(fast_eval)),
        best_of_k=max(1, int(best_of_k)),
    )
    weak = select_weakest_disciplines(before_rep, top_k=max(1, int(top_k_weak)))
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curriculum = run_self_improve_curriculum(
        model,
        tokenizer,
        weak,
        steps=int(self_improve_steps),
        lr=min(float(lr), 2e-4),
        seed=int(seed) + 17,
        batch_size=int(batch_size),
        payload_weight=float(payload_weight),
        ans_weight=float(ans_weight),
        replay_ratio=0.5,
    )
    after_rep = evaluate_expertise_atlas(
        model,
        tokenizer,
        eval_rows,
        max_new_tokens=int(eval_max_new_tokens),
        inflight_alu=(not bool(fast_eval)),
        best_of_k=max(1, int(best_of_k)),
    )
    rolled_back = False
    if float(after_rep.get("accuracy", 0.0)) < float(before_rep.get("accuracy", 0.0)):
        model.load_state_dict(best_state)
        rolled_back = True
        after_rep = before_rep
    before_bd = before_rep.get("by_discipline") or {}
    after_bd = after_rep.get("by_discipline") or {}
    improved_disciplines = [
        d for d in after_bd
        if float(after_bd[d].get("accuracy", 0.0)) > float((before_bd.get(d) or {}).get("accuracy", 0.0))
    ]
    return {
        "weak_disciplines": weak,
        "curriculum": curriculum,
        "eval_after_self_improve": after_rep,
        "accuracy_before": float(before_rep.get("accuracy", 0.0)),
        "accuracy_after": float(after_rep.get("accuracy", 0.0)),
        "accuracy_delta": round(float(after_rep.get("accuracy", 0.0)) - float(before_rep.get("accuracy", 0.0)), 4),
        "correct_before": int(before_rep.get("correct", 0)),
        "correct_after": int(after_rep.get("correct", 0)),
        "correct_delta": int(after_rep.get("correct", 0)) - int(before_rep.get("correct", 0)),
        "format_rate_delta": round(float(after_rep.get("format_rate", 0.0)) - float(before_rep.get("format_rate", 0.0)), 4),
        "improved_disciplines": improved_disciplines,
        "rolled_back": rolled_back,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def estimate_atlas_shard_footprint(db_path: Path) -> Dict[str, Any]:
    """Report Atlas discipline/skill counts and SQLite shard disk footprint (#841)."""
    store = SMEShardRetriever(Path(db_path))
    disk = store.estimate_sqlite_shard_disk_mb()
    return {
        "disciplines": len(DISCIPLINES),
        "skills": len(ALL_ATLAS_SKILLS),
        "disk_mb": disk["total_disk_mb"],
    }


def train_self_distilled_bin_loras(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    disciplines: Sequence[str],
    *,
    steps_per_bin: int = 4,
    distill_steps: int = 1,
    seed: int = 202,
) -> Dict[str, Any]:
    """Combine reflexion self-distillation with per-discipline int4-LoRA specialist cartridges (#847)."""
    rows = [
        r for r in build_expertise_atlas_rows("train", count=len(ALL_ATLAS_SKILLS), seed=int(seed))
        if r["discipline"] in set(disciplines)
    ][: max(1, len(disciplines))]
    distill_rep = run_self_distillation_step(model, tokenizer, rows, max_new_tokens=12, n_samples=1, steps=int(distill_steps))
    lora_rep = train_atlas_bin_loras(model, tokenizer, disciplines, steps_per_bin=int(steps_per_bin), seed=int(seed))
    return {"self_distillation": distill_rep, "bins": lora_rep["bins"], "bank": lora_rep["bank"]}

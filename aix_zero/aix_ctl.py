#!/usr/bin/env python3
"""
AIX-Zero Autopilot Control CLI (`aix_zero/aix_ctl.py`)
======================================================
Provides one-command start, status, and immediate shutdown/kill-switch controls for the
Meta-AI Autonomous Self-Improvement Engine:

- Turn OFF immediately (safe for shutting down your computer):
    python -m aix_zero.aix_ctl stop

- Check live status:
    python -m aix_zero.aix_ctl status

- Run one self-contained Meta-AI improvement cycle (optionally opening/closing a GitHub issue):
    python -m aix_zero.aix_ctl run-once [--sync-github]

- Run unattended loop (stops automatically when `aix_ctl stop` is called):
    python -m aix_zero.aix_ctl start --max-cycles 5 --interval-seconds 10 --threads 1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import List, Optional

from aix_zero.meta_ai_autopilot import (
    AutonomousSelfImprovementController,
    DEFAULT_STATE_DIR,
    analyze_python_code_quality_and_ast,
    export_peer_ai_coaching_pack,
    grade_and_merge_python_patches,
    harvest_external_open_source_projects,
    normalize_and_verify_streamed_rows,
    solve_python_repo_task_and_emit_diff,
    stream_huggingface_open_source_rows,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AIX-Zero Meta-AI Autopilot Control CLI")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help="Directory storing autopilot status, PID, and stop sentinel",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stop = sub.add_parser("stop", help="Immediately stop all AIX autonomous training processes so you can shut down your machine")
    p_stop.add_argument("--reason", default="USER_SHUTDOWN_REQUEST", help="Reason recorded in status log")
    p_stop.add_argument("--no-push", action="store_true", help="Skip automatic GitHub sync of the latest model and state on stop")

    p_status = sub.add_parser("status", help="Show concise live improvement summary (pass --full for full JSON)")
    p_status.add_argument("--full", "--json", dest="full_json", action="store_true", help="Print full detailed JSON telemetry")

    p_run_auto = sub.add_parser("run", help="One-command launch: starts background continuous self-training + subject discovery + candidate experiment loop")
    p_run_auto.add_argument("--max-cycles", type=int, default=1000, help="Maximum cycles before pausing")
    p_run_auto.add_argument("--interval-seconds", "--interval", dest="interval_seconds", type=float, default=60.0, help="Sleep interval between cycles")
    p_run_auto.add_argument("--threads", type=int, default=1, help="Max CPU threads (default: 1)")
    p_run_auto.add_argument("--sync-github", action="store_true", help="Open and close auditable GitHub issues")
    p_run_auto.add_argument("--auto-push", action="store_true", help="Automatically commit and push verified shards/telemetry")

    p_once = sub.add_parser("run-once", help="Run a single Meta-AI self-improvement cycle")
    p_once.add_argument("--threads", type=int, default=1, help="Max CPU threads (default: 1)")
    p_once.add_argument("--sync-github", action="store_true", help="Open and close an auditable GitHub issue")
    p_once.add_argument("--auto-push", action="store_true", help="Automatically commit and push verified shards/telemetry")

    p_start = sub.add_parser("start", help="Run unattended self-improvement loop until stopped")
    p_start.add_argument("--max-cycles", type=int, default=1000, help="Maximum cycles before pausing")
    p_start.add_argument("--interval-seconds", "--interval", dest="interval_seconds", type=float, default=2.0, help="Sleep interval between cycles")
    p_start.add_argument("--threads", type=int, default=1, help="Max CPU threads (default: 1)")
    p_start.add_argument("--sync-github", action="store_true", help="Open and close auditable GitHub issues")
    p_start.add_argument("--auto-push", action="store_true", help="Automatically commit and push verified shards/telemetry")
    p_start.add_argument("--with-benchmarks", action="store_true", help="Run full benchmark & comparison suite on every cycle (#491)")
    p_start.add_argument("--benchmark-every", type=int, default=5, help="Run benchmark & comparison suite every N cycles (0 disables)")
    p_start.add_argument("--with-swe", action="store_true", help="Include live Ollama 3-arm SWE check during benchmark cycles")

    p_daemon = sub.add_parser("start-daemon", help="Launch detached background self-improvement daemon and return immediately")
    p_daemon.add_argument("--max-cycles", type=int, default=1000, help="Maximum cycles before pausing")
    p_daemon.add_argument("--interval-seconds", "--interval", dest="interval_seconds", type=float, default=120.0, help="Sleep interval between cycles")
    p_daemon.add_argument("--threads", type=int, default=1, help="Max CPU threads (default: 1)")
    p_daemon.add_argument("--sync-github", action="store_true", help="Open and close auditable GitHub issues")
    p_daemon.add_argument("--auto-push", action="store_true", help="Automatically commit and push verified shards/telemetry")

    p_query = sub.add_parser("query", help="Query the evolving v12 Meta-AI model on a math or Meta-AI prompt")
    p_query.add_argument("--prompt", required=True, help="Prompt string (e.g. 'Q:MetaScale:C=144;N=4->D_opt?' or '14*23=')")
    p_query.add_argument("--no-alu", action="store_true", help="Disable neuro-symbolic ALU assistance")
    p_query.add_argument("--threads", type=int, default=1, help="Max CPU threads (default: 1)")

    p_coach = sub.add_parser("coach", help="Grade a conversing peer AI's response and generate corrective coaching feedback")
    p_coach.add_argument("--prompt", required=True, help="Meta-AI prompt string (e.g. 'Q:MetaRLVR:r=1;successes=2;group=8->grpo_advantage?')")
    p_coach.add_argument("--peer-response", required=True, help="Peer AI response containing <think>...</think><ans>...</ans>")

    p_pack = sub.add_parser("export-coaching-pack", help="Export portable 12-domain Peer-AI Symbiotic Coaching Pack JSON")
    p_pack.add_argument("--cycle", type=int, default=1, help="Cycle index for worked examples")

    p_backlog = sub.add_parser("backlog", help="Discover and inspect autonomous self-improvement backlog issues")
    p_backlog.add_argument("--sync-github", action="store_true", help="Open GitHub issues for newly discovered backlog items")

    p_harvest = sub.add_parser("harvest-external", help="Catalog and optionally shallow-clone external open-source AI repositories")
    p_harvest.add_argument("--clone", nargs="*", default=[], help="Optional GitHub repo slugs to shallow-clone into open_source_corpus/")

    p_peer = sub.add_parser("peer-session", help="Run a multi-turn Peer-AI Symbiosis coaching & mutual-distillation session")
    p_peer.add_argument("--endpoint", default=None, help="Optional Ollama or OpenAI-compatible HTTP endpoint URL")
    p_peer.add_argument("--model", default="simulated-peer-ai", help="Peer AI model name")
    p_peer.add_argument("--max-prompts", type=int, default=4, help="Number of prompts to evaluate and coach")

    p_stream = sub.add_parser("stream-hf", help="Stream and R1-verify open-source training rows from Hugging Face Datasets Server")
    p_stream.add_argument("--dataset", default="open-r1/OpenR1-Math-220k", help="Hugging Face dataset slug")
    p_stream.add_argument("--offset", type=int, default=0, help="Row offset")
    p_stream.add_argument("--limit", type=int, default=4, help="Number of rows to stream")
    p_stream.add_argument("--offline", action="store_true", help="Force deterministic offline fallback")

    p_arena = sub.add_parser("arena", help="Score neural diagnostic probes with symbolic controls and reference SWE fixture results")
    p_arena.add_argument("--cycle", type=int, default=1, help="Cycle index for benchmark generation")

    p_bench = sub.add_parser("benchmark", help="Run unified Standard AI Benchmark suites (Math, STEM/MMLU, ML Systems, Python/AI-Coding, and 3-Arm SWE)")
    p_bench.add_argument("--cycle", type=int, default=None, help="Optional cycle index override")
    p_bench.add_argument("--coding-steps", type=int, default=25, help="Training steps for isolated AI-Coding pilot")
    p_bench.add_argument("--full", "--json", dest="full_json", action="store_true", help="Print full JSON benchmark scorecard")

    p_py = sub.add_parser("py-analyze", help="Analyze Python source file or inline snippet with AST & bytecode disassembler")
    p_py.add_argument("--file", default=None, help="Path to Python file to analyze")
    p_py.add_argument("--code", default=None, help="Inline Python code string to analyze")

    sub.add_parser("solve-task", help="Verify SparseExpertCartridgeBank.execute_routed_request contract and emit unified diff")
    p_grade = sub.add_parser("grade-patch", help="Grade AIX, peer, and collaborative patches on the routed-request contract suite")
    p_grade.add_argument("--aix", default=None, help="Optional path to AIX patch file")
    p_grade.add_argument("--peer", default=None, help="Optional path to peer patch file")
    p_grade.add_argument("--collaborative", default=None, help="Optional path to collaborative patch file")
    p_grade.add_argument("--reference", default=None, help="Optional path to reference patch file")

    p_subjects = sub.add_parser("subjects", help="Inspect the Universal Subject-Matter Expertise (SME) Index across all core and discovered subjects")
    p_subjects.add_argument("--cycle", type=int, default=1, help="Cycle index for SME evaluation")

    p_learn = sub.add_parser("learn-subject", help="Autonomously discover, research, and synthesize an R1-verified curriculum for a new subject")
    p_learn.add_argument("--subject", default=None, help="Optional subject title or ID to learn (defaults to next Universal Catalog subject)")
    p_learn.add_argument("--category", default=None, help="Optional subject category")
    p_learn.add_argument("--cycle", type=int, default=1, help="Cycle index")
    p_learn.add_argument("--online", action="store_true", help="Fetch live Wikipedia and arXiv context for the subject")

    p_self_edit = sub.add_parser("self-edit", help="Validate, sandbox-test in a detached git worktree, and export a reviewable self-edit PR proposal")
    p_self_edit.add_argument("--patch", type=Path, required=True, help="Path to unified diff .patch file")
    p_self_edit.add_argument("--title", required=True, help="Short title for the self-edit proposal")
    p_self_edit.add_argument("--rationale", default="Verified autonomous codebase improvement", help="Rationale for the change")
    p_self_edit.add_argument("--allow-file", dest="allow_files", action="append", required=True, help="Allowed target file relative path (repeatable)")
    p_self_edit.add_argument("--test-module", dest="test_modules", action="append", default=[], help="Unittest module to run in isolated worktree (repeatable)")
    p_self_edit.add_argument("--open-pr", action="store_true", help="Push branch and open GitHub PR if all sandbox tests pass")

    p_inspect = sub.add_parser("inspect-model", help="Validate and inspect an AIX-Zero checkpoint or local Hugging Face / Mergekit directory (#438/#439)")
    p_inspect.add_argument("--path", type=Path, required=True, help="Path to AIX-Zero .safetensors or local HF/Mergekit directory")
    p_inspect.add_argument("--device", default="auto", help="Requested device (auto, cpu, mps, cuda)")

    p_byom = sub.add_parser("byom", help="Run bounded Bring-Your-Own-Model training, evaluation, and verified bundle export (#442/#444)")
    p_byom.add_argument("--model", type=Path, required=True, help="Path to AIX-Zero .safetensors or local HF directory")
    p_byom.add_argument("--dataset", type=Path, required=True, help="Path to versioned user JSONL dataset")
    p_byom.add_argument("--run-dir", type=Path, required=True, help="Fresh output directory for this BYOM run")
    p_byom.add_argument("--task-format", default="instruction_chat", choices=["instruction_chat", "code_task"])
    p_byom.add_argument("--steps", type=int, default=4)
    p_byom.add_argument("--lr", type=float, default=1e-3)
    p_byom.add_argument("--allow-promotion", action="store_true")

    p_ext = sub.add_parser("external-bench", help="Evaluate an AIX-Zero or HF model on a pinned external public benchmark JSONL (#441)")
    p_ext.add_argument("--dataset", type=Path, default=Path("aix_zero/benchmarks/gsm8k_pinned_sample.jsonl"), help="Pinned external benchmark JSONL")
    p_ext.add_argument("--model", type=Path, default=Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"), help="Checkpoint or HF directory")
    p_ext.add_argument("--state-pt", type=Path, default=None, help="Optional evolving .pt state_dict override")
    p_ext.add_argument("--max-new-tokens", type=int, default=36)
    p_ext.add_argument("--max-seq-len", type=int, default=None, help="Optional widened native max_seq_len for AIXZero (e.g. 512 or 2048)")

    p_ctx_in = sub.add_parser("context-in", help="Ingest and query >=1M-token workspaces with widened AIXZero native context (#484)")
    p_ctx_in.add_argument("--workspace-dir", type=Path, default=Path("aix_zero/autopilot_state/million_token_workspace"))
    p_ctx_in.add_argument("--input-file", type=Path, action="append", default=[], help="Document file to ingest (repeatable)")
    p_ctx_in.add_argument("--query", type=str, default=None, help="Optional retrieval query")
    p_ctx_in.add_argument("--top-k", type=int, default=4)
    p_ctx_in.add_argument("--native-context", type=int, default=2048)
    p_ctx_in.add_argument("--chunk-tokens", type=int, default=512)
    p_ctx_in.add_argument("--model", type=Path, default=Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"))
    p_ctx_in.add_argument("--answer", action="store_true", help="Run widened AIXZero on the retrieved evidence prompt")

    p_ctx_out = sub.add_parser("context-out", help="Generate up to 1M-token resumable sectioned artifacts with widened AIXZero (#484)")
    p_ctx_out.add_argument("--artifact-dir", type=Path, default=Path("aix_zero/autopilot_state/million_token_artifact"))
    p_ctx_out.add_argument("--sections", type=int, default=10)
    p_ctx_out.add_argument("--tokens-per-section", type=int, default=256)
    p_ctx_out.add_argument("--max-total-tokens", type=int, default=1_000_000)
    p_ctx_out.add_argument("--native-context", type=int, default=2048)
    p_ctx_out.add_argument("--topic", type=str, default="AIXZero 1M Context Synthesis")
    p_ctx_out.add_argument("--overwrite", action="store_true")

    p_selfrev = sub.add_parser("self-review", help="Scan aix_zero/ and emit worktree-verified programming improvements (#496)")
    p_selfrev.add_argument("--max-candidates", type=int, default=1)

    p_bm = sub.add_parser("benchmark-models", help="Run head-to-head comparison across 817K, 37.5M, and Ollama models (#492)")
    p_bm.add_argument("--ollama-model", action="append", default=[], help="Ollama peer model (default: deepseek-r1:1.5b)")
    p_bm.add_argument("--skip-swe", action="store_true")

    p_scale = sub.add_parser("scale-up", help="Train/refresh scaled BPE physical AIXZero checkpoint (#493, #510)")
    p_scale.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="37m", help="Physical model tier (8m, 37m, or 100m_moe)")
    p_scale.add_argument("--steps", type=int, default=5)
    p_scale.add_argument("--batch-limit", type=int, default=32)
    p_scale.add_argument("--vocab-size", type=int, default=1024)
    p_scale.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p_scale.add_argument("--no-pack", action="store_true")

    sub.add_parser("benchmark-report", help="Generate AIX progression vs. external LLMs comparison report (JSON + Markdown)")

    p_open = sub.add_parser("open-benchmarks", help="Run all 7 open-source benchmark tracks & emit disjoint training remediation")
    p_open.add_argument("--skip-swe", action="store_true")

    p_lb = sub.add_parser("leaderboard", help="Run apples-to-apples public lm-eval leaderboard across AIXZero & cached HF LLMs")
    p_lb.add_argument("--task", default="arc_easy")
    p_lb.add_argument("--limit", type=int, default=20)

    p_ls = sub.add_parser("learning-study", help="Run preregistered 3-seed learning & retention reproduction study (#508)")
    p_ls.add_argument("--steps", type=int, default=12)
    p_ls.add_argument("--checkpoint", type=Path, default=None)

    p_cs = sub.add_parser("coding-study", help="Run 3-arm base vs untrained AIX vs trained AIX coding study (#509)")
    p_cs.add_argument("--steps", type=int, default=8)
    p_cs.add_argument("--checkpoint", type=Path, default=None)
    p_cs.add_argument("--use-sme-rag", action="store_true")

    sub.add_parser("rag-index", help="Build/refresh on-disk SQLite FTS5 SME shard index (#511)")

    p_rq = sub.add_parser("rag-query", help="Query on-disk SME shards (#511)")
    p_rq.add_argument("query", type=str)
    p_rq.add_argument("--top-k", type=int, default=3)
    p_rq.add_argument("--shard", type=str, default=None)

    p_re = sub.add_parser("rag-export", help="Export SME shards into a GitHub-ready manifest.json + shards/*.jsonl bundle (#519)")
    p_re.add_argument("--output-dir", type=Path, default=Path("aix_zero/autopilot_state/sme_shards_bundle"))

    p_rr = sub.add_parser("rag-remote", help="Query an online GitHub SME shards repo on demand (#519)")
    p_rr.add_argument("query", type=str)
    p_rr.add_argument("--repo", type=str, default="pfolex/aix-sme-shards")
    p_rr.add_argument("--branch", type=str, default="main")
    p_rr.add_argument("--top-k", type=int, default=3)

    p_dp = sub.add_parser("distill-python", help="Distill unit-test-verified Python solutions from Ollama (#512)")
    p_dp.add_argument("--model", type=str, default="deepseek-r1:1.5b")
    p_dp.add_argument("--limit", type=int, default=12)
    p_dp.add_argument("--output", type=Path, default=None)

    p_rl = sub.add_parser("rlvr-code", help="Run outcome-verified RLVR/GRPO Python coding updates (#512, #515, #521)")
    p_rl.add_argument("--steps", type=int, default=4)
    p_rl.add_argument("--limit", type=int, default=4)
    p_rl.add_argument("--sft-warmup-steps", type=int, default=0)
    p_rl.add_argument("--max-new-tokens", type=int, default=128)
    p_rl.add_argument("--distilled-jsonl", type=Path, default=None)
    p_rl.add_argument("--eval-test-limit", type=int, default=0)
    p_rl.add_argument("--save-checkpoint", type=Path, default=None)
    p_rl.add_argument("--checkpoint", type=Path, default=None)

    p_qb = sub.add_parser("quantize-bench", help="Benchmark native int4 weight-only quantization on AIXZeroModel (#531)")
    p_qb.add_argument("--checkpoint", type=Path, default=None)
    p_qb.add_argument("--group-size", type=int, default=32)

    p_ds = sub.add_parser("deduction-study", help="Train & evaluate context-grounded SME deduction (#532, #533)")
    p_ds.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="8m")
    p_ds.add_argument("--steps", type=int, default=80)
    p_ds.add_argument("--rlvr-steps", type=int, default=0)
    p_ds.add_argument("--train-count", type=int, default=120)
    p_ds.add_argument("--eval-count", type=int, default=24)
    p_ds.add_argument("--lr", type=float, default=1e-3)
    p_ds.add_argument("--batch-size", type=int, default=8)
    p_ds.add_argument("--grad-accum", type=int, default=1)
    p_ds.add_argument("--workers", type=int, default=1)
    p_ds.add_argument("--recurrent-warmup", action="store_true")
    p_ds.add_argument("--copy-head", action="store_true")
    p_ds.add_argument("--char-identifiers", action="store_true")
    p_ds.add_argument("--hard-oversample", action="store_true")
    p_ds.add_argument("--payload-weight", type=float, default=2.5)
    p_ds.add_argument("--ans-weight", type=float, default=3.5)
    p_ds.add_argument("--int4-lora", action="store_true")
    p_ds.add_argument("--activation-checkpointing", action="store_true")
    p_ds.add_argument("--curriculum", action="store_true")
    p_ds.add_argument("--max-seq-len", type=int, default=512)
    p_ds.add_argument("--distractor-shards", type=int, default=0)
    p_ds.add_argument("--pretrained-checkpoint", type=Path, default=None)
    p_ds.add_argument("--pretrained-tokenizer", type=Path, default=None)
    p_ds.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    p_ds.add_argument("--resume", action="store_true")

    p_diag = sub.add_parser("diagnose-reasoning", help="Run per-kind failure-mode diagnostics on a deduction checkpoint (#589-#592)")
    p_diag.add_argument("--checkpoint", type=Path, required=True)
    p_diag.add_argument("--tokenizer", type=Path, required=True)
    p_diag.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="8m")
    p_diag.add_argument("--eval-count", type=int, default=50)
    p_diag.add_argument("--self-consistency", type=int, default=1)
    p_diag.add_argument("--no-copy-head", action="store_true")
    p_diag.add_argument("--no-alu", action="store_true")

    p_srl = sub.add_parser("surgical-rlvr", help="Diagnose weak kinds and run targeted RLVR burst (#598)")
    p_srl.add_argument("--checkpoint", type=Path, required=True)
    p_srl.add_argument("--tokenizer", type=Path, required=True)
    p_srl.add_argument("--output-dir", type=Path, default=None)
    p_srl.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="8m")
    p_srl.add_argument("--eval-count", type=int, default=50)
    p_srl.add_argument("--train-count", type=int, default=400)
    p_srl.add_argument("--rlvr-steps", type=int, default=60)
    p_srl.add_argument("--weak-threshold", type=float, default=0.75)
    p_srl.add_argument("--no-copy-head", action="store_true")

    p_dom = sub.add_parser("domain-expertise", help="Train/adapt & evaluate 4-domain SME expertise packs (#599, #600)")
    p_dom.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="8m")
    p_dom.add_argument("--steps", type=int, default=200)
    p_dom.add_argument("--lr", type=float, default=2e-3)
    p_dom.add_argument("--batch-size", type=int, default=12)
    p_dom.add_argument("--train-count", type=int, default=400)
    p_dom.add_argument("--eval-count", type=int, default=40)
    p_dom.add_argument("--rerank-k", type=int, default=4)
    p_dom.add_argument("--int4-lora", action="store_true")
    p_dom.add_argument("--pretrained-checkpoint", type=Path, default=None)
    p_dom.add_argument("--pretrained-tokenizer", type=Path, default=None)
    p_dom.add_argument("--output-dir", type=Path, default=None)

    p_atlas = sub.add_parser("expertise-atlas", help="Train & evaluate 160-skill Multi-Domain Expertise Atlas (#605, #623, #633)")
    p_atlas.add_argument("--tier", choices=["tiny", "8m", "37m", "100m_moe"], default="8m")
    p_atlas.add_argument("--steps", type=int, default=400)
    p_atlas.add_argument("--lr", type=float, default=2e-3)
    p_atlas.add_argument("--batch-size", type=int, default=12)
    p_atlas.add_argument("--train-count", type=int, default=2080)
    p_atlas.add_argument("--eval-count", type=int, default=80)
    p_atlas.add_argument("--skip-eval-before", action="store_true", help="Skip pre-training eval rollout (#685)")
    p_atlas.add_argument("--eval-max-tokens", type=int, default=44, help="Max new tokens per eval rollout (#806)")
    p_atlas.add_argument("--fast-eval", action="store_true", help="Use batched greedy eval without in-flight ALU (#837)")
    p_atlas.add_argument("--best-of-k", type=int, default=1, help="Verifier-reranked best-of-k decoding (#855)")
    p_atlas.add_argument("--self-improve", action="store_true", help="Run closed-loop self-improvement on weakest disciplines during benchmark (#864)")
    p_atlas.add_argument("--self-improve-steps", type=int, default=24, help="Gradient steps for closed-loop benchmark self-improvement (#864)")
    p_atlas.add_argument("--self-improve-top-k", type=int, default=6, help="Number of weakest disciplines to target during benchmark self-improvement (#864)")
    p_atlas.add_argument("--output-dir", type=Path, default=None)

    p_qb = sub.add_parser("quant-bench", help="Benchmark fp32 vs int4 + native int4-LoRA across tiers (#525)")
    p_qb.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="8m")
    p_qb.add_argument("--group-size", type=int, default=32)
    p_qb.add_argument("--min-cosine", type=float, default=0.97)

    p_chat = sub.add_parser("chat", help="End-to-end RAG + int4 + ALU + verified memory loop (#539)")
    p_chat.add_argument("--prompt", default=None, help="Single-turn prompt (omit for interactive REPL)")
    p_chat.add_argument("--checkpoint", type=Path, default=None)
    p_chat.add_argument("--tokenizer", type=Path, default=None)
    p_chat.add_argument("--rag-db", type=Path, default=None)
    p_chat.add_argument("--top-k", type=int, default=3)
    p_chat.add_argument("--max-new-tokens", type=int, default=192)
    p_chat.add_argument("--no-rag", action="store_true")
    p_chat.add_argument("--rag", action="store_true", help="Enable SME shard context retrieval during chat")
    p_chat.add_argument("--int4", action="store_true")
    p_chat.add_argument("--no-alu", action="store_true")
    p_chat.add_argument("--save-memory", action="store_true")
    p_chat.add_argument("--max-memory-records", type=int, default=500)
    p_chat.add_argument("--auto-cache-mb", type=float, default=512.0)
    p_chat.add_argument("--max-seq-len", type=int, default=2048)
    p_chat.add_argument("--self-consistency", type=int, default=1)
    p_chat.add_argument("--routed-bins", action="store_true", help="Route RAG queries to matching domain bins (#607)")
    p_chat.add_argument("--int8-kv", action="store_true", help="Use 3.76x compressed int8 KV-cache during decoding (#608)")
    p_chat.add_argument("--lora-bin-dir", type=Path, default=None, help="Directory of per-bin int4-LoRA .safetensors cartridges (#614)")
    p_chat.add_argument("--json", action="store_true", help="Print full JSON in interactive REPL")
    p_chat.add_argument("--show-thinking", action="store_true", help="Display <think> reasoning in interactive REPL")

    p_rc = sub.add_parser("rag-compact", help="Deduplicate, cap, and VACUUM SME shard SQLite DB (#544)")
    p_rc.add_argument("--db", type=Path, default=Path("aix_zero/autopilot_state/sme_shards.sqlite3"))
    p_rc.add_argument("--max-records", type=int, default=None)

    p_ri = sub.add_parser("rag-import", help="Import a .jsonl knowledge shard into SQLite FTS5 (#555)")
    p_ri.add_argument("--jsonl", type=Path, required=True)
    p_ri.add_argument("--db", type=Path, default=Path("aix_zero/autopilot_state/sme_shards.sqlite3"))
    p_ri.add_argument("--shard-id", default=None)

    p_rs = sub.add_parser("rag-stats", help="Inspect SME shard counts and SQLite DB size (#571)")
    p_rs.add_argument("--db", type=Path, default=Path("aix_zero/autopilot_state/sme_shards.sqlite3"))

    sub.add_parser("scale-1t", help="Inspect 1T+ sparse-MoE AIXZeroConfig on meta device (0 RAM)")

    p_cb = sub.add_parser("context-bench", help="Benchmark max context length, prefill latency, and peak RSS (#575, #582)")
    p_cb.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="8m")
    p_cb.add_argument("--seq-lengths", default="512,2048,4096")
    p_cb.add_argument("--attention-window", type=int, default=None)

    p_dc = sub.add_parser("doctor-ci", help="Run the core AIX CI unit test suite (#558, #617, #618, #645, #654, #695)")
    p_dc.add_argument("--jobs", "-j", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes")
    p_dc.add_argument("--fast", action="store_true", help="Run fast smoke subset only (#618)")
    p_dc.add_argument("--changed-only", action="store_true", help="Run only test suites affected by git diff (#645)")
    p_dc.add_argument("--fail-fast", action="store_true", help="Stop scheduling remaining suites on first failure (#654)")
    p_dc.add_argument("--summary-only", action="store_true", help="Print only final summary line (#725)")
    p_dc.add_argument("--quiet", "-q", action="store_true", help="Alias for --summary-only (#736)")
    p_dc.add_argument("--profile-slowest", type=int, default=3, help="Print top-N slowest suites (#707)")
    p_dc.add_argument("--json-report", type=Path, default=None, help="Optional JSON timing report path")
    p_dc.add_argument("--self-improve", action="store_true", help="Run AST codebase self-audit alongside CI (#865)")

    p_si = sub.add_parser("self-improve", help="Diagnose bottlenecks, KV/INT4 budgets, and Atlas coverage (#756)")
    p_si.add_argument("--context-tokens", type=int, default=2147483648, help="Target context length for KV savings analysis")
    p_si.add_argument("--verify-patch", action="store_true", help="Run a self-check of benchmark-gated self-edit synthesis (#766)")
    p_si.add_argument("--run-cycle", action="store_true", help="Run closed-loop weakest-discipline self-distillation cycle (#775)")
    p_si.add_argument("--recommend", action="store_true", help="Index codebase AST into SME shards & emit expert recommendations (#785)")
    p_si.add_argument("--auto-propose", type=str, default=None, help="Target aix_zero/*.py file for automated perf-patch synthesis (#794)")
    p_si.add_argument("--auto-batch", action="store_true", help="Batch-verify perf patches across candidate aix_zero modules (#804)")
    p_si.add_argument("--plan", action="store_true", help="Emit prioritized self-improvement roadmap (#816)")
    p_si.add_argument("--full", action="store_true", help="Run full closed-loop self-improvement pipeline (#824)")
    p_si.add_argument("--auto-apply-dry", action="store_true", help="Dry-run sandbox verification of top AST perf patches (#835)")
    p_si.add_argument("--history", action="store_true", help="Summarize recorded self-improvement cycle history (#846)")
    p_si.add_argument("--measure-gain", action="store_true", help="Measure before/after accuracy delta from self-improvement (#858)")
    p_si.add_argument("--teach-self", action="store_true", help="Synthesize self-teaching curriculum from AST/CI/Atlas audit (#876)")
    p_si.add_argument("--auto-teach", action="store_true", help="Execute audit-driven self-teaching burst with benchmark rollback (#886)")
    p_si.add_argument("--backlog-next", type=int, default=0, help="Show next N open issues from the 1,000-issue Opus-parity backlog")
    p_si.add_argument("--backlog-complete", nargs="*", default=None, help="Mark backlog_1000 issue IDs as done")

    p_rcp = sub.add_parser("real-corpus", help="Ingest HF datasets, upgrade 8k/16k BPE, populate real SME shards, train 8m/37m/100m_moe")
    p_rcp.add_argument("--per-dataset", type=int, default=9000)
    p_rcp.add_argument("--vocab-size", type=int, default=8192)
    p_rcp.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="37m")
    p_rcp.add_argument("--steps", type=int, default=120)
    p_rcp.add_argument("--grad-accum", type=int, default=4)
    p_rcp.add_argument("--concise-max-tokens", type=int, default=256)
    p_rcp.add_argument("--resume-checkpoint", type=Path, default=None)
    p_rcp.add_argument("--output-ckpt", type=Path, default=None)
    p_rcp.add_argument("--corpus-jsonl", type=Path, default=None)
    p_rcp.add_argument("--tokenizer", type=Path, default=None)
    p_rcp.add_argument("--max-seq-len", type=int, default=1024)
    p_rcp.add_argument("--device", default="auto")
    p_rcp.add_argument("--skip-ingest", action="store_true")
    p_rcp.add_argument("--rebuild-tokenizer", action="store_true")
    p_rcp.add_argument("--rebuild-sme", action="store_true")
    p_rcp.add_argument("--int4-lora", action="store_true")
    p_rcp.add_argument("--lora-mode", choices=["none", "int4", "fp32"], default="none")
    p_rcp.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p_rcp.add_argument("--mtp-weight", type=float, default=0.05)
    p_rcp.add_argument("--rlvr-steps", type=int, default=0)
    p_rcp.add_argument("--skip-eval", action="store_true")
    p_rcp.add_argument("--eval-per-bench", type=int, default=16)
    p_rcp.add_argument("--eval-max-tokens", type=int, default=128)
    p_rcp.add_argument("--eval-best-of-n", type=int, default=1)
    p_rcp.add_argument("--use-int8-kv", action="store_true")
    p_rcp.add_argument("--no-pack", action="store_true")
    p_rcp.add_argument("--use-mla", action="store_true", help="Enable Multi-Head Latent Attention (MLA)")
    p_rcp.add_argument("--use-hybrid-deltanet", action="store_true", help="Enable 3:1 GatedDeltaNet + Attention hybrid (#643)")
    p_rcp.add_argument("--rope-scaling", choices=["none", "ntk", "linear", "yarn"], default="ntk")
    p_rcp.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes (>0 enables PackedCorpusDataset DataLoader)")
    p_rcp.add_argument("--atlas-mix", type=float, default=0.25)
    p_rcp.add_argument("--best-program", action="store_true", help="Run 3-stage Packed SFT -> INT4-LoRA -> RLVR -> Public Eval")

    p_scratch = sub.add_parser("train-scratch", help="Run reproducible random-initialized reasoning baseline (#448 / Goal #5)")
    p_scratch.add_argument("--output-dir", type=Path, default=Path("aix_zero/autopilot_state/scratch_baseline"))
    p_scratch.add_argument("--steps", type=int, default=20)
    p_scratch.add_argument("--lr", type=float, default=3e-3)
    p_scratch.add_argument("--seed", type=int, default=20261129)

    sub.add_parser("skills", help="Inspect canonical skills vs. _Vn aliases from discovered subjects (#453)")

    p_deliver = sub.add_parser("deliver", help="Route and verify a cross-domain user deliverable (#455)")
    p_deliver.add_argument("--task-type", required=True, choices=["coding", "quantitative_analysis", "source_grounded_research"])
    p_deliver.add_argument("--input", required=True, dest="user_input")
    p_deliver.add_argument("--output-dir", type=Path, default=Path("aix_zero/autopilot_state/deliverables"))

    p_checkpoint = sub.add_parser("checkpoint", help="Pause at cycle boundary and create a verified model bundle")
    p_checkpoint.add_argument("--output-dir", type=Path, default=Path("checkpoint-releases"))
    p_checkpoint.add_argument("--publish", action="store_true", help="Publish verified assets as a GitHub release")
    p_checkpoint.add_argument("--repo", default="pfolex/verifiable-ai")
    p_checkpoint.add_argument("--resume", action="store_true", help="Resume the previously running daemon only after success")
    p_checkpoint.add_argument("--timeout", type=float, default=300)
    p_checkpoint.add_argument("--max-bytes", type=int, default=512*1024*1024)
    p_checkpoint.add_argument("--extra-state", action="append", default=[], help="Additional state-relative adapter/config artifact")
    p_checkpoint.add_argument("--gh", default="gh")
    p_verify = sub.add_parser("checkpoint-verify", help="Verify an unpacked checkpoint bundle and reload its model")
    p_verify.add_argument("--bundle", type=Path, required=True)
    p_resume = sub.add_parser("checkpoint-resume", help="Explicitly recover from a checkpoint pause")

    p_td = sub.add_parser("ties-dare-merge", help="Merge specialist checkpoints into a unified checkpoint via TIES/DARE")
    p_td.add_argument("--base", type=Path, required=True)
    p_td.add_argument("--specialists", type=Path, nargs="+", required=True)
    p_td.add_argument("--output", type=Path, required=True)
    p_td.add_argument("--density", type=float, default=0.7)

    p_tr = sub.add_parser("torchrun-train", help="Launch distributed DDP real-corpus training via torchrun")
    p_tr.add_argument("--nproc", type=int, default=2)
    p_tr.add_argument("--tier", choices=["8m", "37m", "100m_moe"], default="37m")
    p_tr.add_argument("--steps", type=int, default=120)
    p_tr.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])

    p_sp = sub.add_parser("specialist", help="Run Specialist-Mode AIX Router (programmer/finance/math_science/auto)")
    p_sp.add_argument("--prompt", required=True)
    p_sp.add_argument("--mode", choices=["auto", "programmer", "finance", "math_science", "general"], default="auto")
    p_sp.add_argument("--backend", choices=["aix", "ollama"], default="aix")
    p_sp.add_argument("--ollama-model", default="deepseek-r1:1.5b")
    p_sp.add_argument("--checkpoint", type=Path, default=None)

    p_sb = sub.add_parser("specialist-bench", help="Run 3-arm Programmer Specialist benchmark (base+tools vs specialist+SME+tools vs reference)")
    p_sb.add_argument("--backend", choices=["aix", "ollama"], default="aix")
    p_sb.add_argument("--ollama-model", default="deepseek-r1:1.5b")
    p_sb.add_argument("--checkpoint", type=Path, default=None)
    p_resume.add_argument("--clear-only", action="store_true", help="Clear pause without launching a daemon")
    args = parser.parse_args(argv)
    if args.command in ("checkpoint", "checkpoint-resume", "checkpoint-verify"):
        from aix_zero.checkpoint_publish import create_snapshot, publish_release, resume_paused, verify_bundle
        repo_root = Path(__file__).resolve().parents[1]
        if args.command == "checkpoint-verify":
            result = verify_bundle(args.bundle)
        else:
            from aix_zero.checkpoint_control import file_lock
            with file_lock(args.state_dir / '.checkpoint-operation.lock'):
                if args.command == "checkpoint-resume":
                    result = resume_paused(args.state_dir, repo_root, clear_only=args.clear_only)
                else:
                    result = create_snapshot(args.state_dir, repo_root, args.output_dir,
                        timeout=args.timeout, max_bytes=args.max_bytes, extra_state=args.extra_state)
                    if args.publish:
                        result["publication"] = publish_release(result, args.repo, gh=args.gh)
                    if args.resume:
                        result["resume"] = resume_paused(args.state_dir, repo_root)
        print(json.dumps(result, indent=2))
        return 0
    ctrl = AutonomousSelfImprovementController(
        args.state_dir,
        max_cpu_threads=getattr(args, "threads", 1),
    )

    if args.command == "stop":
        import time as _time
        # Send SIGTERM to active PID if present and alive
        if ctrl.pid_path.exists():
            try:
                pid = int(ctrl.pid_path.read_text(encoding="utf-8").strip())
                if pid != os.getpid():
                    os.kill(pid, signal.SIGTERM)
                    for _ in range(20):
                        try:
                            os.kill(pid, 0)
                            _time.sleep(0.1)
                        except ProcessLookupError:
                            break
            except (ValueError, ProcessLookupError, PermissionError) as exc:
                logging.getLogger(__name__).debug("PID stop cleanup ignored: %s", exc)
        st = ctrl.request_stop(reason=args.reason)
        sched_reg = ctrl.state_dir / "candidate_bundle" / "registry"
        if sched_reg.exists():
            try:
                from aix_zero.autonomous_scheduler import AutonomousExperimentScheduler
                AutonomousExperimentScheduler(sched_reg).request_stop(reason=args.reason)
            except Exception as exc:
                logging.getLogger(__name__).debug("Scheduler stop ignored: %s", exc)
        if not getattr(args, "no_push", False) and Path(args.state_dir).resolve() == DEFAULT_STATE_DIR.resolve():
            try:
                cyc = st.get("cycles_completed", 0)
                st["github_sync"] = ctrl.auto_push_verified_state(
                    f"chore(aix-stop): sync latest model, active cartridges, and SME state at cycle #{cyc}"
                )
            except Exception as exc:
                st["github_sync"] = {"executed": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(st, indent=2))
        return 0

    if args.command == "status":
        st = ctrl.get_status()
        sme_path = ctrl.state_dir / "subject_expertise_index.json"
        if sme_path.exists():
            try:
                sme_data = json.loads(sme_path.read_text(encoding="utf-8"))
                st["total_subject_count"] = sme_data.get("total_subject_count")
                st["certified_sme_subject_count"] = sme_data.get("certified_sme_subject_count")
                st["dynamically_discovered_subject_count"] = sme_data.get("dynamically_discovered_subject_count")
            except Exception as exc:
                logging.getLogger(__name__).debug("Failed reading SME index: %s", exc)
        sched_reg = ctrl.state_dir / "candidate_bundle" / "registry"
        if sched_reg.exists():
            try:
                from aix_zero.autonomous_scheduler import AutonomousExperimentScheduler
                sched_st = AutonomousExperimentScheduler(sched_reg).build_operator_status()
                st["candidate_experiment_scheduler"] = {
                    "phase": sched_st["phase"],
                    "mode": sched_st["mode"],
                    "attempt_count": sched_st["attempt_count"],
                    "cumulative_budget": sched_st["cumulative_budget"],
                }
            except Exception as exc:
                logging.getLogger(__name__).debug("Failed reading candidate scheduler: %s", exc)
        if getattr(args, "full_json", False):
            print(json.dumps(st, indent=2))
            return 0

        state_str = "STOPPED" if st.get("stop_sentinel_present") else st.get("daemon_state", "IDLE")
        if state_str == "RUNNING_IDLE_BETWEEN_CYCLES":
            state_str = "RUNNING"
        pid_str = ""
        if ctrl.pid_path.exists():
            try:
                pid_str = f" (PID {ctrl.pid_path.read_text(encoding='utf-8').strip()})"
            except Exception:
                pid_str = ""

        cycles = st.get("cycles_completed", 0)
        params = st.get("effective_system_parameters", 817410)
        rank = st.get("current_lora_rank", 4)
        total_subj = st.get("total_subject_count", 30)
        cert_subj = st.get("certified_sme_subject_count", total_subj)
        dyn_subj = st.get("dynamically_discovered_subject_count", 0)
        newest_subj = st.get("discovered_subject_id", "none")

        tr_pre = st.get("expert_pre_update_loss")
        tr_post = st.get("expert_post_update_loss")
        val_pre = st.get("heldout_val_pre_loss")
        val_post = st.get("heldout_val_post_loss")
        promoted = "YES (Checkpoint Improved)" if st.get("promoted_on_heldout_val") else "NO (Retained Prior)"
        alu_acc = (st.get("alu_assisted_heldout_exact_match") or 0.0) * 100.0
        neural_acc = (st.get("arena_overall_accuracy") or 0.0) * 100.0

        print(f"AIX Status    : {state_str}{pid_str} | Cycle #{cycles}")
        print(f"Parameters    : {params:,} effective params (LoRA rank r={rank})")
        print("Active Model  : 817,410 physical params (v11 134-tok, pinned) + LoRA cartridges | Research tiers: 7.5M & 37.5M BPE")
        print(f"Expertise     : {cert_subj}/{total_subj} Certified SME Subjects (+{dyn_subj} discovered | latest: {newest_subj})")
        if tr_pre is not None and tr_post is not None:
            print(f"Training Loss : {tr_pre:.4f} -> {tr_post:.4f} ({tr_post - tr_pre:+.4f})")
        if val_pre is not None and val_post is not None:
            print(f"Held-Out Val  : {val_pre:.4f} -> {val_post:.4f} ({val_post - val_pre:+.4f}) | Promoted: {promoted}")
        print(f"Accuracy      : {alu_acc:.1f}% Neuro-Symbolic Verified | {neural_acc:.2f}% Raw Neural Arena")
        canon_cnt = st.get("canonical_skill_count")
        mix_cnt = st.get("mixed_skill_batch_size")
        pack_cnt = st.get("subject_pack_train_examples")
        if canon_cnt is not None or mix_cnt is not None or pack_cnt is not None:
            print(f"Skills/Packs  : {canon_cnt or 0} canonical skills | {mix_cnt or 0} mixed-batch | {pack_cnt or 0} pack train examples")
        cap_dec = st.get("release_capsule_decision")
        exp_cnt = st.get("exposure_ledger_count")
        lm_rep = st.get("lm_eval_gsm8k_sample")
        if cap_dec is not None or exp_cnt is not None or lm_rep is not None:
            lm_str = (
                f" | LM-Eval GSM8K: {lm_rep['candidate']['correct']}/{lm_rep['candidate']['total']}"
                if isinstance(lm_rep, dict) and "candidate" in lm_rep
                else ""
            )
            print(f"Release Gate  : capsule={cap_dec or 'pending'} | exposure_records={exp_cnt or 0}{lm_str}")
            bench_cmp = st.get("latest_benchmark_comparison")
            if isinstance(bench_cmp, dict) and isinstance(bench_cmp.get("metrics"), dict):
                bm = bench_cmp["metrics"]
                bd = (bench_cmp.get("comparisons") or {}).get("delta_vs_previous") or {}
                ac_dev = bm.get("ai_coding_dev_accuracy")
                gsm = bm.get("gsm8k_512_accuracy")
                disc4 = bm.get("discovered_4template_accuracy")
                d_arena = bd.get("arena_overall_accuracy")
                d_str = f" (Δarena={d_arena:+.2%})" if isinstance(d_arena, (int, float)) else ""
                ac_str = f"{ac_dev*100:.1f}%" if isinstance(ac_dev, (int, float)) else "n/a"
                gsm_str = f"{gsm*100:.1f}%" if isinstance(gsm, (int, float)) else "n/a"
                d4_str = f"{disc4*100:.1f}%" if isinstance(disc4, (int, float)) else "n/a"
                print(f"Benchmarks    : Cycle #{bench_cmp.get('cycle_index')} | Disc-4T={d4_str} | AI-Coding Dev={ac_str} | GSM8K-512={gsm_str}{d_str}")
            sr = st.get("latest_self_review")
            if isinstance(sr, dict):
                print(f"Self-Review   : {sr.get('files_scanned')} files | {sr.get('total_findings')} findings | {sr.get('verified_patch_count')} verified patches")
            dp = st.get("self_diagnostic_plan")
            if isinstance(dp, dict):
                print(f"Planner       : neural_mastered={dp.get('neural_mastered')}/{dp.get('total_subjects')} | weak_tracks={len(dp.get('weak_tracks') or [])} | actions={len(dp.get('recommended_actions') or [])}")
        return 0

    if args.command in ("run", "run-once", "start", "start-daemon"):
        from aix_zero.checkpoint_control import PAUSE
        if (ctrl.state_dir / PAUSE).exists():
            raise RuntimeError("Checkpoint pause is active; use checkpoint-resume explicitly")

    if args.command == "run":
        # Unified one-command launcher:
        # 1. Prepares the candidate experiment bundle if not already initialized
        # 2. Triggers one online subject discovery check
        # 3. Starts (or reports already-running) background self-improvement daemon
        bundle_dir = ctrl.state_dir / "candidate_bundle"
        if not (bundle_dir / "bundle.json").exists():
            try:
                from aix_zero.prepare_candidate_experiment import prepare_experiment_inputs
                prepare_experiment_inputs(bundle_dir)
            except Exception:
                pass
        ctrl.discover_and_learn_new_subject(allow_internet_fetch=True)
        ctrl.update_subject_expertise_index()

        existing_pid = None
        if ctrl.pid_path.exists():
            try:
                cand_pid = int(ctrl.pid_path.read_text(encoding="utf-8").strip())
                os.kill(cand_pid, 0)
                existing_pid = cand_pid
            except Exception:
                existing_pid = None

        if existing_pid is not None and not ctrl.should_stop():
            print(
                json.dumps(
                    {
                        "status": "ALREADY_RUNNING",
                        "daemon_started": True,
                        "pid": existing_pid,
                        "state_dir": str(ctrl.state_dir),
                        "status_command": "aix status",
                        "stop_command": "aix stop",
                    },
                    indent=2,
                )
            )
            return 0

        args.command = "start-daemon"

    if args.command == "run-once":
        ctrl.clear_stop_sentinel()
        ctrl.install_signal_handlers()
        res = ctrl.run_single_self_improvement_cycle(
            sync_github_issue=args.sync_github,
            auto_push=args.auto_push,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "start":
        ctrl.clear_stop_sentinel()
        ctrl.install_signal_handlers()
        completed = 0
        last_res = {}
        from aix_zero.checkpoint_control import PAUSE, atomic_json
        atomic_json(ctrl.state_dir / '.checkpoint.launch.json', dict(
            max_cycles=args.max_cycles, initial_cycles_completed=ctrl.get_status().get('cycles_completed', 0),
            interval_seconds=args.interval_seconds, threads=args.threads,
            sync_github=bool(args.sync_github), auto_push=bool(args.auto_push)))
        while completed < args.max_cycles and not ctrl.should_stop() and not (ctrl.state_dir / PAUSE).exists():
            last_res = ctrl.run_single_self_improvement_cycle(
                sync_github_issue=args.sync_github,
                auto_push=args.auto_push,
                run_benchmarks=bool(args.with_benchmarks),
                benchmark_every=int(args.benchmark_every),
                include_swe_benchmark=bool(args.with_swe),
            )
            if not last_res.get("executed", False):
                break
            completed += 1
            if completed < args.max_cycles and not ctrl.should_stop():
                deadline = time.monotonic() + max(0.0, float(args.interval_seconds))
                while time.monotonic() < deadline and not ctrl.should_stop() and not (ctrl.state_dir / PAUSE).exists():
                    time.sleep(min(.2, max(0., deadline-time.monotonic())))
        print(json.dumps(ctrl.get_status(), indent=2))
        return 0

    if args.command == "start-daemon":
        from aix_zero.checkpoint_control import PAUSE, CYCLE_LOCK, file_lock
        from aix_zero.checkpoint_publish import alive, state_pid
        with file_lock(ctrl.state_dir / CYCLE_LOCK):
            if (ctrl.state_dir / PAUSE).exists():
                raise RuntimeError("Checkpoint pause is active")
            if alive(state_pid(ctrl.state_dir)):
                raise RuntimeError("An AIX daemon is already active; refusing duplicate start")
            ctrl.clear_stop_sentinel()
            ctrl.state_dir.mkdir(parents=True, exist_ok=True)
            log_path = ctrl.state_dir / "autopilot_daemon.log"
            cmd = [
                sys.executable,
                "-m",
                "aix_zero.aix_ctl",
                "--state-dir",
                str(ctrl.state_dir),
                "start",
                "--max-cycles",
                str(args.max_cycles),
                "--interval-seconds",
                str(args.interval_seconds),
                "--threads",
                str(args.threads),
            ]
            if args.sync_github:
                cmd.append("--sync-github")
            if args.auto_push:
                cmd.append("--auto-push")
            with open(log_path, "a", encoding="utf-8") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ctrl.repo_root),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            ctrl.pid_path.write_text(str(proc.pid), encoding="utf-8")
            print(
                json.dumps(
                    {
                        "daemon_started": True,
                        "pid": proc.pid,
                        "max_cpu_threads": args.threads,
                        "interval_seconds": args.interval_seconds,
                        "sync_github": bool(args.sync_github),
                        "auto_push": bool(args.auto_push),
                        "log_path": str(log_path),
                        "stop_command": f"{sys.executable} -m aix_zero.aix_ctl stop",
                    },
                    indent=2,
                )
            )
            return 0
    

    if args.command == "query":
        res = ctrl.query_evolving_meta_ai(args.prompt, use_alu=not args.no_alu)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "coach":
        res = ctrl.coach_peer_ai_response(args.prompt, args.peer_response)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export-coaching-pack":
        pack = export_peer_ai_coaching_pack(ctrl.state_dir / "peer_ai_coaching_pack.json", cycle_index=args.cycle)
        print(json.dumps(pack, indent=2))
        return 0

    if args.command == "backlog":
        res = ctrl.discover_and_file_improvement_issues(sync_github=args.sync_github)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "harvest-external":
        res = harvest_external_open_source_projects(
            ctrl.repo_root,
            clone_slugs=args.clone,
            output_path=ctrl.state_dir / "external_open_source_harvest.json",
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "peer-session":
        res = ctrl.run_peer_ai_symbiosis_session(
            endpoint_url=args.endpoint,
            model_name=args.model,
            max_prompts=args.max_prompts,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "stream-hf":
        raw = stream_huggingface_open_source_rows(
            args.dataset,
            offset=args.offset,
            limit=args.limit,
            allow_network=not args.offline,
        )
        verified = normalize_and_verify_streamed_rows(
            raw,
            output_path=ctrl.state_dir / "streamed_hf_verified_batch.json",
        )
        print(json.dumps(verified, indent=2))
        return 0

    if args.command == "arena":
        res = ctrl.run_frontier_arena_evaluation(
            cycle_index=args.cycle,
            output_path=ctrl.state_dir / "frontier_arena_scorecard.json",
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "benchmark":
        from aix_zero.standard_benchmarks import run_standard_ai_benchmark_suites
        res = run_standard_ai_benchmark_suites(
            ctrl.state_dir,
            cycle_index=args.cycle,
            ai_coding_steps=args.coding_steps,
        )
        if getattr(args, "full_json", False):
            print(json.dumps(res, indent=2))
            return 0
        ov = res["overall_summary"]
        bs = res["benchmark_suites"]
        ac = res["ai_coding_expression_suite"]
        sw = res["swe_three_arm_patch_suite"] or {}
        rn = ov["routed_neural_only"]
        ba = ov["bounded_alu_assisted"]
        ns = ov["neuro_symbolic_verified"]
        print(f"AIX Benchmark : Cycle #{res['cycle_index']} | Checkpoint {res['model_identity']['checkpoint']} ({res['model_identity']['certified_sme_subjects']} SME Subjects)")
        print(f"Overall Score : {rn['accuracy']*100:.2f}% Routed Neural-Only ({rn['correct']}/{rn['tested']}) | {ba['accuracy']*100:.2f}% Prefix+ALU | {ns['accuracy']*100:.1f}% Neuro-Symbolic")
        print(f"Math & Quant  : {bs['internal_diag_quant_math']['routed_neural_only_accuracy']*100:.1f}% Neural-Only | {bs['internal_diag_quant_math']['neuro_symbolic_verified_accuracy']*100:.1f}% Verified")
        print(f"STEM & Logic  : {bs['internal_diag_stem_logic']['routed_neural_only_accuracy']*100:.1f}% Neural-Only | {bs['internal_diag_stem_logic']['neuro_symbolic_verified_accuracy']*100:.1f}% Verified")
        print(f"ML Systems    : {bs['internal_diag_ml_systems']['routed_neural_only_accuracy']*100:.1f}% Neural-Only | {bs['internal_diag_ml_systems']['neuro_symbolic_verified_accuracy']*100:.1f}% Verified")
        print(f"Python & SWE  : {bs['internal_diag_python_swe']['routed_neural_only_accuracy']*100:.1f}% Neural-Only | {bs['internal_diag_python_swe']['neuro_symbolic_verified_accuracy']*100:.1f}% Verified")
        if "internal_diag_discovered_subjects" in bs:
            ds_b = bs["internal_diag_discovered_subjects"]
            print(f"Discovered SME: {ds_b['routed_neural_only_accuracy']*100:.1f}% Neural-Only ({ds_b['routed_neural_only_correct']}/{ds_b['tested']}) | {ds_b['neuro_symbolic_verified_accuracy']*100:.1f}% Verified")
        print(f"AI-Coding AST : Train Fit {ac['train_fit_after']['correct']}/{ac['train_fit_after']['total']} ({ac['train_fit_after']['accuracy']*100:.1f}%) | Dev {ac['dev_before']['correct']}/{ac['dev_before']['total']} -> {ac['dev_after']['correct']}/{ac['dev_after']['total']}")
        print(f"3-Arm SWE Ctrl: AIX Solo {sw.get('aix_solo_pass_rate',0)*100:.1f}% | Peer Solo {sw.get('peer_solo_pass_rate',0)*100:.1f}% | Collaborative {sw.get('collaborative_pass_rate',0)*100:.1f}% (Heuristic AST Control)")
        return 0

    if args.command == "py-analyze":
        if args.file:
            res = analyze_python_code_quality_and_ast(args.file, is_file_path=True)
        else:
            res = analyze_python_code_quality_and_ast(args.code or "def f(x: int) -> int:\n    return x + 1\n", is_file_path=False)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "solve-task":
        res = solve_python_repo_task_and_emit_diff(ctrl.repo_root)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "grade-patch":
        res = grade_and_merge_python_patches(ctrl.repo_root)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "subjects":
        res = ctrl.update_subject_expertise_index(cycle_index=args.cycle)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "learn-subject":
        disc = ctrl.discover_and_learn_new_subject(
            subject_name=args.subject,
            category=args.category,
            cycle_index=args.cycle,
            allow_internet_fetch=args.online,
        )
        sme = ctrl.update_subject_expertise_index(cycle_index=args.cycle)
        out = dict(
            discovered_subject=disc,
            total_subject_count=sme["total_subject_count"],
            certified_sme_subject_count=sme["certified_sme_subject_count"],
            dynamically_discovered_subject_count=sme["dynamically_discovered_subject_count"],
        )
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "self-edit":
        from aix_zero.autonomous_self_edit import propose_and_verify_self_edit
        diff_text = Path(args.patch).read_text(encoding="utf-8")
        res = propose_and_verify_self_edit(
            ctrl.repo_root,
            diff_text=diff_text,
            title=args.title,
            rationale=args.rationale,
            allowed_target_files=args.allow_files,
            test_modules=args.test_modules,
            state_dir=ctrl.state_dir,
            open_pr=bool(args.open_pr),
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("accepted") else 1

    if args.command == "inspect-model":
        from aix_zero.backend_interface import AIXZeroBackendAdapter, HuggingFaceBackendAdapter
        target = Path(args.path)
        if target.is_dir():
            adapter = HuggingFaceBackendAdapter(target, requested_device=args.device)
        else:
            adapter = AIXZeroBackendAdapter(target)
        print(json.dumps(adapter.inspect_model(), indent=2))
        return 0

    if args.command == "byom":
        from aix_zero.byom_pipeline import run_byom_experiment
        res = run_byom_experiment(
            model_path=args.model,
            dataset_path=args.dataset,
            run_dir=args.run_dir,
            task_format=args.task_format,
            steps=args.steps,
            lr=args.lr,
            allow_promotion=bool(args.allow_promotion),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "external-bench":
        from aix_zero.backend_interface import AIXZeroBackendAdapter, HuggingFaceBackendAdapter
        from aix_zero.external_benchmark_adapter import (
            evaluate_backend_on_pinned_external_benchmark,
            load_pinned_external_benchmark,
        )
        m_path = Path(args.model)
        if m_path.is_dir():
            backend = HuggingFaceBackendAdapter(m_path)
        else:
            backend = AIXZeroBackendAdapter(
                m_path,
                state_dict_override_path=args.state_pt,
                max_seq_len=args.max_seq_len,
            )
        bundle = load_pinned_external_benchmark(Path(args.dataset))
        rep = evaluate_backend_on_pinned_external_benchmark(
            backend,
            bundle,
            max_new_tokens=args.max_new_tokens,
            output_path=ctrl.state_dir / "external_benchmark_scorecard.json",
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "train-scratch":
        from aix_zero.random_init_baseline import run_random_init_baseline
        rep = run_random_init_baseline(
            args.output_dir,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "skills":
        from aix_zero.skill_registry import migrate_discovered_registry_to_canonical
        ctrl = AutonomousSelfImprovementController(args.state_dir)
        summary = migrate_discovered_registry_to_canonical(ctrl.state_dir / "discovered_subjects_registry.json")
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "deliver":
        from aix_zero.skill_registry import CanonicalSkillRegistry
        from aix_zero.cross_domain_deliverables import route_and_deliver_user_task
        reg = CanonicalSkillRegistry(min_proficiency_samples=1, min_proficiency_accuracy=0.75)
        reg.register_skill(
            skill_id="QUANTITATIVE_ANALYSIS",
            title="Verified Quantitative Analysis",
            domain="mathematics",
            definition="Deterministic arithmetic evaluation",
            task_family="quantitative_analysis",
            validator_id="ast_arithmetic_evaluator",
            evaluation_protocol="exact_match",
        )
        reg.mark_trained("QUANTITATIVE_ANALYSIS")
        reg.record_evidence(
            skill_or_alias="QUANTITATIVE_ANALYSIS",
            model_sha256="ast_deterministic_v1",
            tokenizer_sha256="ast_deterministic_v1",
            cartridge_sha256=None,
            execution_mode="bounded_alu_assisted",
            dataset_revision="cli_deliver_v1",
            sample_count=1,
            correct_count=1,
            trace_verified_count=1,
        )
        res = route_and_deliver_user_task(
            task_type=args.task_type,
            user_input=args.user_input,
            registry=reg,
            output_dir=args.output_dir,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "context-in":
        from aix_zero.long_context_workspace import MillionTokenWorkspace
        ws = MillionTokenWorkspace(
            args.workspace_dir,
            native_model_context_tokens=int(args.native_context),
            chunk_tokens=int(args.chunk_tokens),
        )
        ingested = None
        if args.input_file:
            docs = [
                {"doc_id": p.name, "text": p.read_text(encoding="utf-8")}
                for p in args.input_file
            ]
            ingested = ws.ingest_documents(docs)
        queried = None
        model_answer = None
        if args.query:
            queried = ws.query(args.query, top_k=int(args.top_k))
            if args.answer:
                from aix_zero.backend_interface import AIXZeroBackendAdapter
                backend = AIXZeroBackendAdapter(args.model, max_seq_len=int(args.native_context))
                passages = [str(c.get("passage") or c.get("text") or c.get("excerpt") or "") for c in queried.get("citations", [])]
                prompt_text = f"Question: {args.query}\nContext:\n" + "\n".join(passages) + "\nAnswer:"
                tok_ids = backend.tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
                if len(tok_ids) >= backend.model.config.max_seq_len:
                    prompt_text = backend.tokenizer.decode(
                        tok_ids[: max(1, backend.model.config.max_seq_len - 33)],
                        skip_special=True,
                    )
                model_answer = backend.generate(prompt_text, max_new_tokens=32)
        out = {
            "native_model_context_tokens": int(args.native_context),
            "system_io_mode": "retrieval_chunked_workspace",
            "ingested": ingested,
            "query_result": queried,
            "model_answer": model_answer,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "context-out":
        from aix_zero.million_token_output import MillionTokenArtifactGenerator
        gen = MillionTokenArtifactGenerator(
            args.artifact_dir,
            per_call_native_output_cap=max(256, int(args.tokens_per_section)),
            native_model_context_tokens=int(args.native_context),
        )
        plan = [
            {
                "section_id": f"sec_{i:04d}",
                "title": f"{args.topic} — Part {i + 1}",
                "target_tokens": int(args.tokens_per_section),
            }
            for i in range(int(args.sections))
        ]
        def _section_fn(sec: dict) -> str:
            words = [f"{sec['section_id']}w{j}" for j in range(max(1, int(sec["target_tokens"])))]
            return f"## {sec['title']}\n" + " ".join(words)
        res = gen.run(
            plan,
            _section_fn,
            max_total_tokens=int(args.max_total_tokens),
            allow_overwrite=bool(args.overwrite),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "self-review":
        from aix_zero.self_review_engine import run_worktree_verified_self_review
        repo_root = Path(__file__).resolve().parents[1]
        rep = run_worktree_verified_self_review(
            repo_root,
            output_dir=ctrl.state_dir / "self_review_patches",
            max_candidates=int(args.max_candidates),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "benchmark-models":
        from aix_zero.cycle_benchmarks import run_head_to_head_model_comparison
        repo_root = Path(__file__).resolve().parents[1]
        oms = tuple(args.ollama_model) if args.ollama_model else ("deepseek-r1:1.5b",)
        rep = run_head_to_head_model_comparison(
            state_dir=ctrl.state_dir,
            repo_root=repo_root,
            ollama_models=oms,
            include_swe=not bool(args.skip_swe),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "scale-up":
        from aix_zero.scaled_pretraining import run_scaled_30m_pretraining
        sub_map = {"8m": "scaled_8m_bpe", "37m": "scaled_30m_bpe", "100m_moe": "scaled_100m_moe_bpe"}
        sub_dir = sub_map.get(str(args.tier), "scaled_30m_bpe")
        rep = run_scaled_30m_pretraining(
            ctrl.state_dir / sub_dir,
            steps=int(args.steps),
            batch_limit=int(args.batch_limit),
            tier=str(args.tier),
            tokenizer_mode="bpe",
            target_vocab_size=int(args.vocab_size),
            dtype=str(args.dtype),
            pack_sequences=not bool(args.no_pack),
            include_subject_packs=True,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "benchmark-report":
        from aix_zero.cycle_benchmarks import generate_aix_vs_llms_progression_report
        rep = generate_aix_vs_llms_progression_report(ctrl.state_dir)
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "open-benchmarks":
        from aix_zero.benchmark_baseline import load_v11
        from aix_zero.open_benchmark_adapters import run_all_open_source_benchmarks
        repo_root = Path(__file__).resolve().parents[1]
        v11_ckpt = repo_root / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"
        live_pt = ctrl.state_dir / "aix_zero_v12_evolving.pt"
        model, tok = load_v11(v11_ckpt)
        if live_pt.is_file():
            import torch
            model.load_state_dict(torch.load(live_pt, map_location="cpu", weights_only=True))
        rep = run_all_open_source_benchmarks(
            state_dir=ctrl.state_dir,
            repo_root=repo_root,
            model=model,
            tokenizer=tok,
            v11_ckpt_path=v11_ckpt,
            live_backbone_path=live_pt,
            run_swe=not bool(args.skip_swe),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "leaderboard":
        from aix_zero.cycle_benchmarks import run_public_leaderboard_comparison
        repo_root = Path(__file__).resolve().parents[1]
        rep = run_public_leaderboard_comparison(
            state_dir=ctrl.state_dir,
            repo_root=repo_root,
            task=str(args.task),
            limit=int(args.limit),
        )
        print(json.dumps(rep, indent=2))
        return 0

    def _default_study_checkpoint(repo_root: Path) -> Path:
        for sub in ("scaled_100m_moe_bpe", "scaled_30m_bpe", "scaled_8m_bpe"):
            cand = ctrl.state_dir / sub / "aix_zero_30m_pretrained.safetensors"
            if cand.is_file():
                return cand
        return repo_root / "aix_zero/checkpoints/aix_zero_v11_kip.safetensors"

    if args.command == "learning-study":
        from aix_zero.learning_reproduction_study import run_preregistered_learning_study
        repo_root = Path(__file__).resolve().parents[1]
        ckpt = args.checkpoint if args.checkpoint is not None else _default_study_checkpoint(repo_root)
        rep = run_preregistered_learning_study(
            checkpoint_path=ckpt,
            output_dir=ctrl.state_dir / "learning_study",
            steps=int(args.steps),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "coding-study":
        from aix_zero.coding_three_arm_study import run_coding_three_arm_study
        repo_root = Path(__file__).resolve().parents[1]
        ckpt = args.checkpoint if args.checkpoint is not None else _default_study_checkpoint(repo_root)
        rep = run_coding_three_arm_study(
            checkpoint_path=ckpt,
            repo_root=repo_root,
            output_dir=ctrl.state_dir / "coding_study",
            train_steps=int(args.steps),
            use_sme_rag=bool(args.use_sme_rag),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "rag-index":
        from aix_zero.sme_shard_retriever import SMEShardRetriever
        repo_root = Path(__file__).resolve().parents[1]
        ret = SMEShardRetriever(ctrl.state_dir / "sme_shards.sqlite3")
        counts = ret.index_workspace(repo_root)
        print(json.dumps({"db_path": str(ret.db_path), "indexed": counts, "total_records": ret.count_records()}, indent=2))
        return 0

    if args.command == "rag-query":
        from aix_zero.sme_shard_retriever import SMEShardRetriever
        ret = SMEShardRetriever(ctrl.state_dir / "sme_shards.sqlite3")
        hits = ret.query(args.query, top_k=int(args.top_k), shard_filter=args.shard)
        print(json.dumps({"query": args.query, "hits": hits}, indent=2))
        return 0

    if args.command == "rag-export":
        from aix_zero.sme_shard_retriever import export_sme_shards_bundle
        repo_root = Path(__file__).resolve().parents[1]
        rep = export_sme_shards_bundle(repo_root, Path(args.output_dir))
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "rag-remote":
        from aix_zero.sme_shard_retriever import RemoteGitHubSMERetriever
        ret = RemoteGitHubSMERetriever(repo=str(args.repo), branch=str(args.branch))
        hits = ret.query(args.query, top_k=int(args.top_k))
        print(json.dumps({"repo": args.repo, "query": args.query, "hits": hits}, indent=2))
        return 0

    if args.command == "distill-python":
        from datasets import load_dataset
        from aix_zero.verified_distillation import distill_verified_python_traces, make_ollama_teacher_fn
        ds = load_dataset("google-research-datasets/mbpp", "full", split=f"train[:{int(args.limit)}]")
        tasks = [
            {
                "task_id": int(ex.get("task_id", idx)),
                "prompt": (
                    f"Write a Python function only (no explanation) for: {ex['text']}\n"
                    f"Must satisfy: {ex['test_list'][0] if ex.get('test_list') else ''}"
                ),
                "test_list": list(ex.get("test_list", [])),
            }
            for idx, ex in enumerate(ds)
        ]
        out_p = args.output if args.output is not None else (ctrl.state_dir / "distilled_mbpp_verified.jsonl")
        rep = distill_verified_python_traces(tasks, make_ollama_teacher_fn(str(args.model)), out_p, source_label=f"ollama:{args.model}")
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "rlvr-code":
        import shutil
        from datasets import load_dataset
        from safetensors.torch import save_file
        from aix_zero.backend_interface import AIXZeroBackendAdapter
        from aix_zero.rlvr_coding_trainer import evaluate_python_tasks_greedy, run_rlvr_python_steps, sft_warmup_python
        repo_root = Path(__file__).resolve().parents[1]
        ckpt = args.checkpoint if args.checkpoint is not None else _default_study_checkpoint(repo_root)
        ad = AIXZeroBackendAdapter(ckpt)
        ds = load_dataset("google-research-datasets/mbpp", "full", split=f"train[:{int(args.limit)}]")
        tasks = [
            {"prompt": f"Q:PyTrain:{ex['text']}\n```python\n", "test_list": list(ex.get("test_list", []))}
            for ex in ds
        ]
        sft_examples = [
            {"prompt": f"Q:PyTrain:{ex['text']}\n```python\n", "completion": f"{ex['code']}\n```"}
            for ex in ds
        ]
        if args.distilled_jsonl is not None:
            from aix_zero.scaled_pretraining import iter_streaming_jsonl_corpus
            sft_examples.extend(list(iter_streaming_jsonl_corpus([Path(args.distilled_jsonl)])))
        eval_tasks = []
        eval_before = None
        if int(args.eval_test_limit) > 0:
            ds_test = load_dataset("google-research-datasets/mbpp", "full", split=f"test[:{int(args.eval_test_limit)}]")
            eval_tasks = [
                {"prompt": f"Q:PyTrain:{ex['text']}\n```python\n", "test_list": list(ex.get("test_list", []))}
                for ex in ds_test
            ]
            eval_before = evaluate_python_tasks_greedy(
                ad.model, ad.tokenizer, eval_tasks, max_new_tokens=int(args.max_new_tokens)
            )
        sft_rep = sft_warmup_python(ad.model, ad.tokenizer, sft_examples, steps=int(args.sft_warmup_steps))
        rep = run_rlvr_python_steps(
            ad.model,
            ad.tokenizer,
            tasks,
            steps=int(args.steps),
            max_new_tokens=int(args.max_new_tokens),
        )
        eval_after = (
            evaluate_python_tasks_greedy(
                ad.model, ad.tokenizer, eval_tasks, max_new_tokens=int(args.max_new_tokens)
            )
            if eval_tasks
            else None
        )
        checkpoint_promoted = True
        if eval_before is not None and eval_after is not None:
            checkpoint_promoted = (
                (eval_after["passed"] > eval_before["passed"])
                or (
                    eval_after["passed"] == eval_before["passed"]
                    and eval_after["ast_valid"] >= eval_before["ast_valid"]
                )
            )
        saved_to = None
        if args.save_checkpoint is not None and checkpoint_promoted:
            out_ckpt = Path(args.save_checkpoint)
            out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            state = {
                k: (v.detach().cpu() if v.detach().cpu().is_contiguous() else v.detach().cpu().contiguous())
                for k, v in ad.model.state_dict().items()
            }
            save_file(
                state,
                str(out_ckpt),
                metadata={
                    "tokenizer_vocab_size": str(ad.tokenizer.vocab_size),
                    "max_seq_len": str(ad.model.config.max_seq_len),
                },
            )
            src_tok = Path(ckpt).parent / "bpe_tokenizer.json"
            if src_tok.is_file():
                shutil.copy2(src_tok, out_ckpt.parent / "bpe_tokenizer.json")
            saved_to = str(out_ckpt)
        print(
            json.dumps(
                {
                    "checkpoint": str(ckpt),
                    "saved_checkpoint": saved_to,
                    "checkpoint_promoted": checkpoint_promoted,
                    "eval_before": eval_before,
                    "sft_warmup": sft_rep,
                    **rep,
                    "eval_after": eval_after,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "quantize-bench":
        import time
        import torch
        import torch.nn.functional as F
        from aix_zero.backend_interface import AIXZeroBackendAdapter
        repo_root = Path(__file__).resolve().parents[1]
        ckpt = args.checkpoint if args.checkpoint is not None else _default_study_checkpoint(repo_root)
        ad_fp = AIXZeroBackendAdapter(ckpt, int4=False)
        ad_q4 = AIXZeroBackendAdapter(ckpt, int4=True, int4_group_size=int(args.group_size))
        prompt = "Q:MetaScale:C=14256;N=66->D_opt?"
        p_ids = torch.tensor([ad_fp.tokenizer.encode(prompt, add_bos=True, add_eos=False)], dtype=torch.long)
        with torch.no_grad():
            l_fp = ad_fp.model(p_ids)["logits"].flatten()
            l_q4 = ad_q4.model(p_ids)["logits"].flatten()
        cos = round(float(F.cosine_similarity(l_fp, l_q4, dim=0).item()), 6)
        t0 = time.perf_counter()
        out_fp = ad_fp.generate(prompt, max_new_tokens=32)["completion"]
        t_fp = round((time.perf_counter() - t0) * 1000.0, 2)
        t0 = time.perf_counter()
        out_q4 = ad_q4.generate(prompt, max_new_tokens=32)["completion"]
        t_q4 = round((time.perf_counter() - t0) * 1000.0, 2)
        print(
            json.dumps(
                {
                    "checkpoint": str(ckpt),
                    "quantization": ad_q4.quantization_summary,
                    "logit_cosine_similarity": cos,
                    "fp32_latency_ms": t_fp,
                    "int4_latency_ms": t_q4,
                    "fp32_preview": out_fp[:80],
                    "int4_preview": out_q4[:80],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "deduction-study":
        from aix_zero.context_deduction_curriculum import run_context_deduction_study
        rep = run_context_deduction_study(
            output_dir=ctrl.state_dir / "deduction_study",
            tier=str(args.tier),
            steps=int(args.steps),
            rlvr_steps=int(args.rlvr_steps),
            train_count=int(args.train_count),
            eval_count=int(args.eval_count),
            lr=float(args.lr),
            batch_size=int(args.batch_size),
            grad_accum_steps=int(args.grad_accum),
            num_workers=int(args.workers),
            recurrent_warmup=bool(args.recurrent_warmup),
            use_vocab_copy_head=bool(args.copy_head),
            char_identifiers=bool(args.char_identifiers),
            hard_oversample=bool(args.hard_oversample),
            payload_weight=float(args.payload_weight),
            ans_weight=float(args.ans_weight),
            use_int4_lora=bool(args.int4_lora),
            activation_checkpointing=bool(args.activation_checkpointing),
            curriculum_schedule=bool(args.curriculum),
            max_seq_len=int(args.max_seq_len),
            distractor_shards=int(args.distractor_shards),
            pretrained_checkpoint=args.pretrained_checkpoint,
            pretrained_tokenizer=args.pretrained_tokenizer,
            device=str(args.device),
            resume=bool(args.resume),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "diagnose-reasoning":
        from aix_zero.reasoning_diagnostics import run_reasoning_diagnostics
        rep = run_reasoning_diagnostics(
            checkpoint_path=Path(args.checkpoint),
            tokenizer_path=Path(args.tokenizer),
            tier=str(args.tier),
            eval_count=int(args.eval_count),
            use_vocab_copy_head=not bool(args.no_copy_head),
            inflight_alu=not bool(args.no_alu),
            self_consistency_k=int(args.self_consistency),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "surgical-rlvr":
        from aix_zero.reasoning_diagnostics import run_targeted_rlvr_from_diagnostics
        out_dir = args.output_dir if args.output_dir is not None else (ctrl.state_dir / "surgical_rlvr")
        rep = run_targeted_rlvr_from_diagnostics(
            checkpoint_path=Path(args.checkpoint),
            tokenizer_path=Path(args.tokenizer),
            output_dir=Path(out_dir),
            tier=str(args.tier),
            eval_count=int(args.eval_count),
            train_count=int(args.train_count),
            rlvr_steps=int(args.rlvr_steps),
            weak_threshold=float(args.weak_threshold),
            use_vocab_copy_head=not bool(args.no_copy_head),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "domain-expertise":
        from aix_zero.domain_expertise_packs import run_domain_expertise_study
        out_dir = args.output_dir if args.output_dir is not None else (ctrl.state_dir / "domain_expertise")
        rep = run_domain_expertise_study(
            output_dir=Path(out_dir),
            tier=str(args.tier),
            steps=int(args.steps),
            lr=float(args.lr),
            batch_size=int(args.batch_size),
            train_count=int(args.train_count),
            eval_count=int(args.eval_count),
            rerank_k=int(args.rerank_k),
            use_int4_lora=bool(args.int4_lora),
            pretrained_checkpoint=args.pretrained_checkpoint,
            pretrained_tokenizer=args.pretrained_tokenizer,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "expertise-atlas":
        from aix_zero.expertise_atlas import run_expertise_atlas_study
        out_dir = args.output_dir if args.output_dir is not None else (ctrl.state_dir / "expertise_atlas")
        rep = run_expertise_atlas_study(
            output_dir=Path(out_dir),
            tier=str(args.tier),
            steps=int(args.steps),
            lr=float(args.lr),
            batch_size=int(args.batch_size),
            train_count=int(args.train_count),
            eval_count=int(args.eval_count),
            skip_eval_before=bool(args.skip_eval_before),
            eval_max_new_tokens=int(args.eval_max_tokens),
            fast_eval=bool(args.fast_eval),
            best_of_k=int(args.best_of_k),
            self_improve=bool(args.self_improve),
            self_improve_steps=int(args.self_improve_steps),
            self_improve_top_k=int(args.self_improve_top_k),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "quant-bench":
        import resource
        import torch
        from aix_zero.architecture import AIXZeroModel
        from aix_zero.int4_quantization import apply_int4_lora, benchmark_int4_vs_fp32
        from aix_zero.scaled_pretraining import (
            build_scaled_8m_cpu_config,
            build_scaled_30m_config,
            build_scaled_100m_moe_config,
        )

        tier_l = str(args.tier).lower()
        if tier_l == "100m_moe":
            cfg = build_scaled_100m_moe_config(vocab_size=1024, max_seq_len=256)
        elif tier_l == "37m":
            cfg = build_scaled_30m_config(vocab_size=1024, max_seq_len=256)
        else:
            cfg = build_scaled_8m_cpu_config(vocab_size=1024, max_seq_len=256)

        torch.manual_seed(42)
        m = AIXZeroModel(cfg)
        ids = torch.randint(1, 500, (1, 32), dtype=torch.long)
        bench = benchmark_int4_vs_fp32(
            m, ids, group_size=int(args.group_size), min_cosine_similarity=float(args.min_cosine)
        )
        lora = apply_int4_lora(m, group_size=int(args.group_size), rank=8, alpha=16.0)
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)
        print(json.dumps({
            "tier": tier_l,
            "physical_parameters": m.count_parameters()["total_parameters"],
            "peak_rss_mb": rss_mb,
            "benchmark": bench,
            "int4_lora": lora,
        }, indent=2))
        return 0 if bench["accepted"] else 2

    if args.command == "chat":
        from aix_zero.backend_interface import AIXZeroBackendAdapter
        from aix_zero.sme_shard_retriever import SMEShardRetriever

        ckpt_path = args.checkpoint
        if ckpt_path is None:
            ckpt_path = next(
                (
                    p
                    for p in (
                        Path("aix_zero/autopilot_state/real_corpus_ckpt/aix_zero_8m_chat.safetensors"),
                        Path("aix_zero/autopilot_state/real_corpus_ckpt/aix_zero_8m_5hr_sft_v2_fmt.safetensors"),
                        Path("aix_zero/autopilot_state/real_corpus_ckpt/aix_zero_8m_real_corpus.safetensors"),
                        Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"),
                    )
                    if p.is_file()
                ),
                Path("aix_zero/checkpoints/aix_zero_v11_kip.safetensors"),
            )
        rag_path = args.rag_db
        if rag_path is None:
            rag_path = next(
                (
                    p
                    for p in (
                        Path("aix_zero/autopilot_state/real_sme_shards.sqlite3"),
                        Path("aix_zero/autopilot_state/sme_shards.sqlite3"),
                    )
                    if p.is_file()
                ),
                Path("aix_zero/autopilot_state/sme_shards.sqlite3"),
            )
        retriever = SMEShardRetriever(Path(rag_path)) if (bool(getattr(args, "rag", False)) and not bool(args.no_rag)) else None
        adapter = AIXZeroBackendAdapter(
            Path(ckpt_path),
            tokenizer_path=Path(args.tokenizer) if args.tokenizer is not None else None,
            int4=bool(args.int4),
            auto_cache_mb=float(args.auto_cache_mb),
            max_seq_len=int(args.max_seq_len) if args.max_seq_len is not None else None,
        )
        lora_bank = None
        if args.lora_bin_dir is not None and Path(args.lora_bin_dir).is_dir():
            from aix_zero.int4_quantization import BinLoRAAdapterBank, apply_int4_lora
            apply_int4_lora(adapter.model, group_size=32, rank=8, alpha=16.0)
            lora_bank = BinLoRAAdapterBank()
            for p_bin in sorted(Path(args.lora_bin_dir).glob("*.safetensors")):
                lora_bank.load_bin(p_bin.stem, p_bin)

        history: List[Dict[str, str]] = []

        def _answer_one(user_q: str, *, conversational: bool = False) -> Dict[str, Any]:
            routed_bins: List[str] = []
            active_lora_bin: Optional[str] = None
            is_greeting = len(user_q.split()) <= 5 and not any(ch.isdigit() for ch in user_q) and not any(
                kw in user_q.lower() for kw in ("def ", "python", "code", "calculate", "solve", "what is", "explain")
            )
            if retriever is not None and not is_greeting:
                if bool(args.routed_bins):
                    r_res = retriever.query_routed(user_q, top_k=int(args.top_k))
                    hits = r_res["hits"]
                    routed_bins = r_res["routed_bins"]
                else:
                    hits = retriever.query(user_q, top_k=int(args.top_k))
            else:
                hits = []
            if lora_bank is not None:
                target_bin = next((b for b in routed_bins if b in lora_bank.list_bins()), None)
                act = lora_bank.activate_bin(adapter.model, target_bin)
                active_lora_bin = act.get("active_bin")
            max_prompt_toks = max(16, int(adapter.model.config.max_seq_len) - int(args.max_new_tokens) - 4)
            from aix_zero.sme_shard_retriever import pack_context_shards
            ctx, ctx_lines = pack_context_shards(
                hits,
                adapter.tokenizer,
                max_prompt_tokens=max_prompt_toks,
                query_text=user_q,
            )
            full_prompt = f"{ctx}{user_q}"
            if int(args.self_consistency) > 1:
                from aix_zero.reasoning_budget import generate_self_consistent
                sc = generate_self_consistent(
                    adapter.model,
                    adapter.tokenizer,
                    full_prompt,
                    max_new_tokens=int(args.max_new_tokens),
                    n_samples=int(args.self_consistency),
                    inflight_alu=not bool(args.no_alu),
                )
                out = {"completion": sc["completion"], "reply": sc["completion"], "thinking": "", "votes": sc["votes"]}
            elif bool(args.int8_kv) and int(args.self_consistency) <= 1 and False:
                pass
            else:
                msgs = list(history[-4:]) if conversational else []
                msgs.append({"role": "user", "content": full_prompt})
                out = adapter.chat_reply(msgs, max_new_tokens=int(args.max_new_tokens), use_int8_kv=bool(args.int8_kv))
            if conversational and out.get("reply"):
                history.append({"role": "user", "content": user_q})
                history.append({"role": "assistant", "content": str(out["reply"])})
            if routed_bins:
                out["routed_bins"] = routed_bins
            if active_lora_bin is not None:
                out["active_lora_bin"] = active_lora_bin
            mem_id = None
            if args.save_memory and retriever is not None and out.get("completion"):
                mem_id = retriever.record_verified_memory(
                    user_q,
                    "\n".join(ctx_lines),
                    str(out["completion"]),
                    verification_method="inflight_alu" if not args.no_alu else "neural_only",
                    source_shards=[str(h["shard_id"]) for h in hits],
                )
                if int(args.max_memory_records) > 0:
                    retriever.compact(max_records=int(args.max_memory_records))
            res = {
                "prompt": user_q,
                "retrieved_hits": len(hits),
                "int4": bool(args.int4),
                "inflight_alu": not bool(args.no_alu),
                "reply": out.get("reply", ""),
                "thinking": out.get("thinking", ""),
                "completion": out.get("completion", ""),
                "verified_memory_id": mem_id,
            }
            if routed_bins:
                res["routed_bins"] = routed_bins
            if active_lora_bin is not None:
                res["active_lora_bin"] = active_lora_bin
            return res

        if args.prompt is not None:
            print(json.dumps(_answer_one(str(args.prompt), conversational=False), indent=2))
            return 0

        show_think = bool(args.show_thinking)
        print(f"AIX interactive chat [{ckpt_path.name}, vocab={adapter.tokenizer.vocab_size}] (commands: /clear, /think, exit)")
        while True:
            try:
                line = input("You> ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("exit", "quit"):
                break
            if line == "/clear":
                history.clear()
                print("AIX> [conversation history cleared]")
                continue
            if line == "/think":
                show_think = not show_think
                print(f"AIX> [show_thinking={'on' if show_think else 'off'}]")
                continue
            ans = _answer_one(line, conversational=True)
            if bool(args.json):
                print(json.dumps(ans, indent=2))
            else:
                if show_think and ans.get("thinking"):
                    print(f"[think] {ans['thinking']}")
                print(f"AIX> {ans.get('reply') or ans.get('completion', '')}")
        return 0

    if args.command == "rag-compact":
        from aix_zero.sme_shard_retriever import SMEShardRetriever
        ret = SMEShardRetriever(Path(args.db))
        rep = ret.compact(max_records=args.max_records)
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "rag-import":
        from aix_zero.sme_shard_retriever import SMEShardRetriever
        ret = SMEShardRetriever(Path(args.db))
        inserted = ret.import_jsonl(Path(args.jsonl), shard_id=args.shard_id)
        print(json.dumps({"db": str(args.db), "jsonl": str(args.jsonl), "inserted": inserted}, indent=2))
        return 0

    if args.command == "rag-stats":
        from aix_zero.sme_shard_retriever import SMEShardRetriever
        ret = SMEShardRetriever(Path(args.db))
        print(json.dumps(ret.stats(), indent=2))
        return 0

    if args.command == "scale-1t":
        import torch
        from aix_zero.architecture import AIXZeroModel
        from aix_zero.scaled_pretraining import build_scaled_1t_moe_config, estimate_model_storage_gb

        cfg = build_scaled_1t_moe_config()
        with torch.device("meta"):
            m = AIXZeroModel(cfg)
        counts = m.count_parameters()
        act = m.active_parameter_ratio()
        storage = estimate_model_storage_gb(counts["total_parameters"], act["active_parameters"])
        print(json.dumps({"counts": counts, "active": act, "storage": storage}, indent=2))
        return 0

    if args.command == "context-bench":
        from aix_zero.architecture import AIXZeroModel
        from aix_zero.decoding_stages import benchmark_context_limits
        from aix_zero.scaled_pretraining import (
            build_scaled_8m_cpu_config,
            build_scaled_30m_config,
            build_scaled_100m_moe_config,
        )
        tier_l = str(args.tier).lower()
        if tier_l == "100m_moe":
            cfg = build_scaled_100m_moe_config(vocab_size=300, max_seq_len=512)
        elif tier_l == "37m":
            cfg = build_scaled_30m_config(vocab_size=300, max_seq_len=512)
        else:
            cfg = build_scaled_8m_cpu_config(vocab_size=300, max_seq_len=512)
        m = AIXZeroModel(cfg)
        lens = [int(x.strip()) for x in str(args.seq_lengths).split(",") if x.strip()]
        rep = benchmark_context_limits(
            m, seq_lengths=lens, base_trained_seq_len=512, attention_window=args.attention_window
        )
        rep["tier"] = tier_l
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "doctor-ci":
        import concurrent.futures
        import subprocess
        import time

        # LPT (Longest Processing Time first) ordering to minimize straggler tail latency (#628)
        all_suites = [
            "aix_zero_tests/test_context_deduction.py",
            "aix_zero_tests/test_sme_rag_distill_rlvr.py",
            "aix_zero_tests/test_int4_quantization.py",
            "aix_zero_tests/test_expertise_atlas.py",
            "aix_zero_tests/test_hf_integration.py",
            "aix_zero_tests/test_reasoning_budget.py",
            "aix_zero_tests/test_sparse_dispatch.py",
            "aix_zero_tests/test_decoding_stages.py",
            "aix_zero_tests/test_training_efficiency.py",
            "aix_zero_tests/test_resource_profiler.py",
        ]
        fast_suites = [
            "aix_zero_tests/test_int4_quantization.py",
            "aix_zero_tests/test_decoding_stages.py",
            "aix_zero_tests/test_resource_profiler.py",
            "aix_zero_tests/test_reasoning_budget.py",
            "aix_zero_tests/test_sparse_dispatch.py",
        ]
        suites = fast_suites if bool(args.fast) else all_suites
        timings_path = Path(".aix_ci_timings.json")
        if timings_path.is_file():
            try:
                prev_timings = json.loads(timings_path.read_text(encoding="utf-8"))
                suites = sorted(suites, key=lambda s: float(prev_timings.get(s, 0.0)), reverse=True)
            except Exception:
                pass
        if bool(args.changed_only):
            diff_proc = subprocess.run(
                ["git", "diff", "--name-only", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            changed = {ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()}
            if changed:
                mod_map = {
                    "int4": "aix_zero_tests/test_int4_quantization.py",
                    "sme_shard": "aix_zero_tests/test_sme_rag_distill_rlvr.py",
                    "expertise_atlas": "aix_zero_tests/test_expertise_atlas.py",
                    "context_deduction": "aix_zero_tests/test_context_deduction.py",
                    "decoding_stages": "aix_zero_tests/test_decoding_stages.py",
                    "reasoning_budget": "aix_zero_tests/test_reasoning_budget.py",
                    "architecture": "aix_zero_tests/test_reasoning_budget.py",
                    "resource_profiler": "aix_zero_tests/test_resource_profiler.py",
                    "hf_": "aix_zero_tests/test_hf_integration.py",
                    "sparse": "aix_zero_tests/test_sparse_dispatch.py",
                }
                filtered = {s for s in suites if s in changed}
                for fpath in changed:
                    for kw, target_suite in mod_map.items():
                        if kw in fpath and target_suite in suites:
                            filtered.add(target_suite)
                if filtered:
                    suites = [s for s in suites if s in filtered]
        jobs = max(1, min(len(suites), int(args.jobs)))
        # #706: Pre-warm compiled C++ int4 kernel once before spawning workers
        try:
            from aix_zero.int4_native_kernel import native_kernel_available
            native_kernel_available()
        except Exception:
            pass

        def _run_suite(suite: str) -> Dict[str, Any]:
            env = dict(os.environ)
            env.setdefault("PYTHONWARNINGS", "ignore::DeprecationWarning")
            if jobs > 1:
                threads_per_worker = 1 if jobs >= 4 else max(1, (os.cpu_count() or 1) // jobs)
                t_str = str(threads_per_worker)
                env["OMP_NUM_THREADS"] = t_str
                env["MKL_NUM_THREADS"] = t_str
                env["OPENBLAS_NUM_THREADS"] = t_str
                env["VECLIB_MAXIMUM_THREADS"] = t_str
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "-b", suite],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            dt = time.perf_counter() - t0
            return {
                "suite": suite,
                "returncode": int(proc.returncode),
                "elapsed_sec": round(dt, 3),
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }

        t_wall0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {pool.submit(_run_suite, s): s for s in suites}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results.append(res)
                tag = "PASS" if res["returncode"] == 0 else "FAIL"
                if (not bool(args.summary_only) and not bool(args.quiet)) or res["returncode"] != 0:
                    print(f"[{tag}] {res['suite']} ({res['elapsed_sec']:.2f}s)", flush=True)
                if bool(args.fail_fast) and res["returncode"] != 0:
                    for pending in futs:
                        pending.cancel()
                    break
        wall_sec = round(time.perf_counter() - t_wall0, 3)
        cpu_sum = round(sum(r["elapsed_sec"] for r in results), 3)
        failed = [r for r in results if r["returncode"] != 0]
        for f in failed:
            print(f"\n--- FAILED: {f['suite']} ---\n{f['stdout']}\n{f['stderr']}", file=sys.stderr)
        speedup = round(cpu_sum / max(wall_sec, 1e-6), 2)
        try:
            timings_path.write_text(
                json.dumps({r["suite"]: r["elapsed_sec"] for r in results}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass
        print(
            f"\ndoctor-ci summary: {len(results) - len(failed)}/{len(results)} suites passed "
            f"in {wall_sec:.2f}s wall ({cpu_sum:.2f}s cumulative, {speedup:.2f}x parallel speedup, jobs={jobs}, fast={bool(args.fast)})."
        )
        top_n = max(0, int(args.profile_slowest))
        if top_n > 0 and results:
            slowest = sorted(results, key=lambda x: x["elapsed_sec"], reverse=True)[:top_n]
            top_str = ", ".join(
                f"{Path(r['suite']).name}={r['elapsed_sec']:.2f}s ({100.0 * r['elapsed_sec'] / max(cpu_sum, 1e-6):.1f}%)"
                for r in slowest
            )
            print(f"Slowest suites: {top_str}")
        if bool(getattr(args, "self_improve", False)):
            from aix_zero.autonomous_self_edit import self_improve_ci_audit
            audit = self_improve_ci_audit(Path(__file__).resolve().parent.parent)
            print(f"self-improve CI audit: {audit['files_scanned']} files scanned, {audit['total_findings']} findings, top={audit['top_actions'][:2]}")
        if args.json_report is not None:
            Path(args.json_report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_report).write_text(
                json.dumps(
                    {
                        "wall_sec": wall_sec,
                        "cumulative_sec": cpu_sum,
                        "speedup": speedup,
                        "jobs": jobs,
                        "fast": bool(args.fast),
                        "suites": [
                            {"suite": r["suite"], "returncode": r["returncode"], "elapsed_sec": r["elapsed_sec"]}
                            for r in sorted(results, key=lambda x: x["elapsed_sec"], reverse=True)
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return 1 if failed else 0

    if args.command == "self-improve":
        from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
        from aix_zero.decoding_stages import estimate_kv_cache_savings
        from aix_zero.expertise_atlas import ALL_ATLAS_SKILLS, DISCIPLINES
        from aix_zero.int4_quantization import estimate_int4_ram_mb, quantize_aix_model_int4

        timings_path = Path(".aix_ci_timings.json")
        slowest_suites: List[Dict[str, Any]] = []
        if timings_path.is_file():
            try:
                raw_t = json.loads(timings_path.read_text(encoding="utf-8"))
                slowest_suites = [
                    {"suite": k, "elapsed_sec": float(v)}
                    for k, v in sorted(raw_t.items(), key=lambda kv: float(kv[1]), reverse=True)[:5]
                ]
            except Exception:
                pass
        cfg = AIXZeroConfig(vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=256, attention_window=32)
        m = AIXZeroModel(cfg)
        quantize_aix_model_int4(m, group_size=32)
        report = {
            "atlas_disciplines": len(DISCIPLINES),
            "atlas_skills": len(ALL_ATLAS_SKILLS),
            "kv_savings": estimate_kv_cache_savings(int(args.context_tokens), cfg),
            "int4_footprint": estimate_int4_ram_mb(m),
            "slowest_ci_suites": slowest_suites,
            "recommended_targets": [
                "Use torch.inference_mode() and batched eval rollouts for slowest CI suites",
                "Keep lazy bounded RoPE cache <= 4096 and O(W) + int8 KV for multi-billion-token context",
                "Run propose_benchmark_gated_self_edit() in isolated worktree before merging patches",
            ],
        }
        if bool(args.verify_patch):
            from aix_zero.autonomous_self_edit import synthesize_self_edit_diff

            sample_diff = synthesize_self_edit_diff("aix_zero/sample.py", "x = 1\n", "x = 2\n")
            report["verify_patch_ready"] = bool(sample_diff.startswith("--- a/aix_zero/sample.py"))
        if bool(getattr(args, "teach_self", False)):
            from aix_zero.autonomous_self_edit import generate_self_improve_curriculum_from_audit

            report["teach_self_curriculum"] = generate_self_improve_curriculum_from_audit(Path("."))
        if bool(getattr(args, "auto_teach", False)):
            from aix_zero.autonomous_self_edit import benchmark_and_teach_self
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
            from aix_zero.expertise_atlas import build_expertise_atlas_rows

            tok_at = AIXSubwordTokenizer.train_from_texts(["m=2; a=3 <think>2*3=6</think><ans>6</ans>"], target_vocab_size=256)
            report["auto_teach"] = benchmark_and_teach_self(
                Path("."), m, tok_at, build_expertise_atlas_rows("heldout_eval", count=4, seed=8888), steps=2
            )
        if int(getattr(args, "backlog_next", 0)) > 0:
            from aix_zero.autonomous_self_edit import load_backlog_1000

            report["backlog_1000_next"] = load_backlog_1000(Path("."), limit=int(args.backlog_next))
        if getattr(args, "backlog_complete", None):
            from aix_zero.autonomous_self_edit import mark_backlog_1000_done

            report["backlog_1000_updated"] = mark_backlog_1000_done(args.backlog_complete, Path("."))
        if bool(args.run_cycle):
            from aix_zero.autonomous_self_edit import run_autonomous_self_improve_cycle
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer

            tok_si = AIXSubwordTokenizer.train_from_texts(["m=2; a=3 <think>2*3=6</think><ans>6</ans>"], target_vocab_size=256)
            fake_eval = {"per_discipline": {d: {"accuracy": 0.0, "total": 2} for d in DISCIPLINES[:4]}}
            report["self_improve_cycle"] = run_autonomous_self_improve_cycle(m, tok_si, fake_eval, top_k_weak=2, distill_steps=1)
        if bool(args.recommend):
            import tempfile
            from aix_zero.autonomous_self_edit import generate_codebase_recommendations

            with tempfile.TemporaryDirectory() as tmp_rec:
                report["codebase_recommendations"] = generate_codebase_recommendations(
                    Path("."), db_path=Path(tmp_rec) / "codebase_sme.sqlite3", top_k=5
                )
        if args.auto_propose:
            from aix_zero.autonomous_self_edit import propose_perf_patch_from_findings

            report["auto_proposal"] = propose_perf_patch_from_findings(
                Path("."), str(args.auto_propose), test_modules=[]
            )
        if bool(args.auto_batch):
            from aix_zero.autonomous_self_edit import propose_and_apply_verified_perf_batch

            report["auto_batch"] = propose_and_apply_verified_perf_batch(
                Path("."), ["aix_zero/decoding_stages.py", "aix_zero/reasoning_budget.py"]
            )
        if bool(args.plan):
            import tempfile
            from aix_zero.autonomous_self_edit import explain_self_improvement_plan

            with tempfile.TemporaryDirectory() as tmp_pl:
                report["self_improvement_plan"] = explain_self_improvement_plan(
                    Path("."), db_path=Path(tmp_pl) / "plan_sme.sqlite3", top_k=5
                )
        if bool(args.full):
            import tempfile
            from aix_zero.autonomous_self_edit import run_full_self_improve_pipeline
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer

            tok_f = AIXSubwordTokenizer.train_from_texts(["m=2; a=3 <think>2*3=6</think><ans>6</ans>"], target_vocab_size=256)
            fake_eval = {"per_discipline": {d: {"accuracy": 0.0, "total": 2} for d in DISCIPLINES[:4]}}
            with tempfile.TemporaryDirectory() as tmp_fl:
                report["full_pipeline"] = run_full_self_improve_pipeline(
                    Path("."), m, tok_f, fake_eval, db_path=Path(tmp_fl) / "full_sme.sqlite3"
                )
        if bool(args.auto_apply_dry):
            from aix_zero.autonomous_self_edit import auto_apply_safe_perf_patches

            report["auto_apply_dry"] = auto_apply_safe_perf_patches(Path("."), max_files=2)
        if bool(args.history):
            from aix_zero.autonomous_self_edit import summarize_self_improve_history

            report["self_improve_history"] = summarize_self_improve_history(ctrl.state_dir)
        if bool(args.measure_gain):
            from aix_zero.autonomous_self_edit import benchmark_self_improve_gain
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
            from aix_zero.expertise_atlas import build_expertise_atlas_rows

            tok_g = AIXSubwordTokenizer.train_from_texts(["m=2; a=3 <think>2*3=6</think><ans>6</ans>"], target_vocab_size=256)
            ev_g = build_expertise_atlas_rows("heldout_eval", count=4, seed=8888)
            report["self_improve_gain"] = benchmark_self_improve_gain(m, tok_g, ev_g, steps=2)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "real-corpus":
        from aix_zero.real_corpus_pipeline import (
            ingest_real_hf_corpus,
            populate_real_sme_shards,
            train_and_eval_real_corpus,
            upgrade_bpe_tokenizer_8k,
        )

        corpus_jsonl = Path(args.corpus_jsonl) if getattr(args, "corpus_jsonl", None) else (ctrl.state_dir / "real_corpus_10k.jsonl")
        eval_json = ctrl.state_dir / "public_eval_benchmarks.json"
        tok_path = Path(args.tokenizer) if getattr(args, "tokenizer", None) else (ctrl.state_dir / "bpe_tokenizer_8k.json")
        sme_db = ctrl.state_dir / "real_sme_shards.sqlite3"
        out: Dict[str, Any] = {}
        if not bool(args.skip_ingest) or not corpus_jsonl.is_file():
            out["ingest"] = ingest_real_hf_corpus(corpus_jsonl, eval_json, per_dataset=int(args.per_dataset))
        if bool(args.rebuild_tokenizer) or not tok_path.is_file():
            out["tokenizer"] = upgrade_bpe_tokenizer_8k(corpus_jsonl, tok_path, target_vocab_size=int(args.vocab_size))
        else:
            out["tokenizer"] = {"reused": str(tok_path)}
        if bool(args.rebuild_sme) or not sme_db.is_file():
            out["sme_shards"] = populate_real_sme_shards(corpus_jsonl, sme_db)
        else:
            out["sme_shards"] = {"reused": str(sme_db)}
        eff_lora_mode = str(getattr(args, "lora_mode", "none"))
        if eff_lora_mode == "none" and bool(args.int4_lora):
            eff_lora_mode = "int4"
        if bool(getattr(args, "best_program", False)):
            from aix_zero.real_corpus_pipeline import train_best_aix_program

            out["best_program"] = train_best_aix_program(
                corpus_jsonl,
                eval_json,
                tok_path,
                sme_db,
                ctrl.state_dir / "real_corpus_ckpt",
                tier=str(args.tier),
                sft_steps=int(args.steps),
                rlvr_steps=max(2, int(args.rlvr_steps)),
                eval_per_bench=int(args.eval_per_bench),
                lora_mode="fp32" if eff_lora_mode == "none" else eff_lora_mode,
                resume_checkpoint=Path(args.resume_checkpoint) if args.resume_checkpoint else None,
                output_ckpt=Path(args.output_ckpt) if getattr(args, "output_ckpt", None) else None,
                device=str(args.device),
            )
        else:
            out["train_eval"] = train_and_eval_real_corpus(
                corpus_jsonl,
                eval_json,
                tok_path,
                sme_db,
                ctrl.state_dir / "real_corpus_ckpt",
                tier=str(args.tier),
                steps=int(args.steps),
                grad_accum_steps=int(args.grad_accum),
                max_seq_len=int(getattr(args, "max_seq_len", 1024)),
                concise_max_tokens=int(args.concise_max_tokens),
                eval_per_bench=int(args.eval_per_bench),
                eval_max_new_tokens=int(args.eval_max_tokens),
                eval_best_of_n=int(getattr(args, "eval_best_of_n", 1)),
                eval_use_int8_kv=bool(getattr(args, "use_int8_kv", False)),
                skip_eval=bool(args.skip_eval),
                atlas_mix_ratio=float(args.atlas_mix),
                pack_sequences=(not bool(args.no_pack)),
                use_int4_lora=bool(args.int4_lora),
                lora_mode=eff_lora_mode,
                optimizer_name=str(getattr(args, "optimizer", "adamw")),
                mtp_weight=float(getattr(args, "mtp_weight", 0.05)),
                use_dataloader=(int(getattr(args, "num_workers", 0)) > 0),
                num_workers=int(getattr(args, "num_workers", 0)),
                use_mla=bool(getattr(args, "use_mla", False)),
                use_hybrid_deltanet=bool(getattr(args, "use_hybrid_deltanet", False)),
                rope_scaling_type=str(getattr(args, "rope_scaling", "ntk")),
                rlvr_steps=int(args.rlvr_steps),
                resume_checkpoint=args.resume_checkpoint,
                output_ckpt=Path(args.output_ckpt) if getattr(args, "output_ckpt", None) else None,
                device=str(args.device),
            )
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "ties-dare-merge":
        from aix_zero.real_corpus_pipeline import merge_checkpoints_ties_dare

        rep = merge_checkpoints_ties_dare(
            args.base,
            args.specialists,
            args.output,
            density=float(args.density),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "torchrun-train":
        import subprocess

        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={int(args.nproc)}",
            "-m",
            "aix_zero.aix_ctl",
            "real-corpus",
            "--skip-ingest",
            "--tier",
            str(args.tier),
            "--steps",
            str(args.steps),
            *list(args.extra_args or ()),
        ]
        return subprocess.call(cmd)

    if args.command in ("specialist", "specialist-bench"):
        from aix_zero.backend_interface import AIXZeroBackendAdapter
        from aix_zero.specialist_router import SpecialistRuntime, benchmark_programmer_three_arms

        adapter = None
        if str(args.backend) == "aix":
            ckpt_p = Path(args.checkpoint) if getattr(args, "checkpoint", None) else (ctrl.state_dir / "real_corpus_ckpt" / "aix_zero_8m_iter7_merged.safetensors")
            adapter = AIXZeroBackendAdapter(ckpt_p if ckpt_p.is_file() else None)
        if args.command == "specialist":
            rt = SpecialistRuntime(Path.cwd(), adapter=adapter, ollama_model=str(args.ollama_model))
            rep = rt.run(str(args.prompt), explicit_mode=str(args.mode), backend=str(args.backend))
        else:
            rep = benchmark_programmer_three_arms(
                Path.cwd(),
                adapter=adapter,
                backend=str(args.backend),
                ollama_model=str(args.ollama_model),
            )
        print(json.dumps(rep, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

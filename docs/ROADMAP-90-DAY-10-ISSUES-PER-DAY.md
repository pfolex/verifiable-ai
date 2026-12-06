# AIX 90-Day Engineering Roadmap (10 Issues / Day = 900 Issues)

**Baseline Date:** 2026-12-06 (`main` @ `f5a1db3`)  
**Current Open Issues:** `#486`, `#487`, `#490`, `#508`, `#509`, `#510`, `#540`  
**Target Cadence:** 10 closed issues/day × 90 days = **900 issues** across 3 monthly phases.

---

## 1. Daily 10-Issue Execution Cadence

To sustain 10 meaningful, verified issues/day without regressions, every day follows a fixed 10-slot portfolio:

| Slots | Track | Scope |
|---|---|---|
| **1–3** | **Reasoning & Curriculum** | Copy/induction accuracy, multi-hop deduction, Python AST/execution reasoning, hard-kind curricula |
| **4–5** | **Speed, Kernels & Memory** | C++/SIMD/int4 kernels (`#540`), KV-cache compression, faster CPU/MPS/GPU training steps |
| **6–7** | **RLVR & Symbolic Verification** | Stratified GRPO, AST/test-suite rewards (`#490`), In-Flight ALU & sandboxed Python verifiers |
| **8–9** | **Tests, Diagnostics & Benchmarks** | Failure-mode classifiers, `doctor-ci` expansion, `lm-eval` / HumanEval / GSM8K-style adapters |
| **10** | **Docs, Checkpoints & Release** | Updating `docs/BENCHMARKS.md`, reproducible manifests, champion promotion (`#487`) |

---

## 2. Three-Month Phase Plan

### Month 1 (Days 1–30 · Issues ~300): Lock In `8m` Reasoning & Sub-10-Minute Checks
- **Week 1 (Days 1–7): Close `#588`/`#592` Gaps on 10-Kind Deduction (`0.5000 → ≥ 0.90`)**
  - Combine `batch_size=16` data coverage with `sparse` MoE + `DataParallelCPUTrainer` / C++ `int4` & linear kernels so 800 steps runs in `< 10 min` without losing data throughput.
  - Fix `kind_6` (`0/5`) and `kind_9` (`0/5`) using `VocabCopyHead` + `char_identifiers` + span-copy supervision loss.
  - Fix `kind_1` (`2/5`) and `kind_5`/`kind_8` balance using stratified RLVR + longer Stage-2 SFT (`1,200–1,600` steps).
- **Week 2 (Days 8–14): Native Acceleration (`#540`) & MPS/C++ Kernels**
  - Implement tiled/fused `int4` linear C++/NEON/AVX2 extension (`#540`) to raise `int4` inference from `233 tok/s` (`8m`) / `32 tok/s` (`100m_moe`) toward `fp32` parity or better.
  - Add Apple Silicon MPS / optional CUDA backend parity path in `backend_interface.py` while keeping CPU 8 GB as the CI baseline.
- **Week 3 (Days 15–21): Multi-Shard Distractor & Long-Context Grounding**
  - Train `8m` with `distractor_shards=4..16` and `seq_len=512..2048` using `VocabCopyHead` so accuracy holds when relevant facts are buried in noisy RAG shards.
  - Integrate `int8` KV-cache (`3.76x` compression, `1.0000` cosine at `511` tokens) directly into `generate_verified` and `generate_self_consistent`.
- **Week 4 (Days 22–30): Close `#490` (AI-Coding AST) & `#508` (Held-Out Reproduction)**
  - Expand `rlvr_coding_trainer.py` with sandboxed `unittest`/AST execution rewards for multi-function Python synthesis.
  - Achieve first `capsule=eligible` promotion (`#487`) and update `docs/BENCHMARKS.md`.

### Month 2 (Days 31–60 · Issues ~300): Scale Pretraining to `37m` & `100m_moe`
- **Week 5 (Days 31–37): Pretrain `37m` (`#486`) on High-Density Synthetic + Code Corpora**
  - Lift `37m` from its under-trained 240-step checkpoint (`0.1667` = `4/24`) to `> 0.85` on `deduction-study` via multi-thousand-step staged pretraining + `VocabCopyHead`.
- **Week 6 (Days 38–44): `int4-LoRA` Adaptation on Pretrained `37m` / `100m_moe`**
  - Verify `int4-LoRA` (`367K`–`1.2M` trainable params, `< 750 MB` RSS) on pretrained `37m` and `100m_moe` checkpoints (fixing the random-init `0.0000` limitation documented in Section 7 of `BENCHMARKS.md`).
- **Week 7 (Days 45–51): Scale `100m_moe` (`87.3M` params, `47.46 MB` `int4`)**
  - Train `100m_moe` with `sparse` dispatch (`2.79x`–`5.18x` kernel speedup at higher expert counts), `VocabCopyHead`, and stratified RLVR across `kind_0..kind_9` + Python synthesis.
- **Week 8 (Days 52–60): Standard External Benchmarks (`#509`)**
  - Run reproducible offline evaluations via `lm_eval_integration.py` and `open_benchmark_adapters.py` on GSM8K-subset, MBPP/HumanEval-micro, and multi-hop needle-in-haystack RAG suites.

### Month 3 (Days 61–90 · Issues ~300): Agentic Tool-Use, Long Context (`4k–16k`), & Edge Packaging
- **Week 9 (Days 61–67): Multi-Step Tool & Python-REPL Loop**
  - Extend In-Flight ALU beyond arithmetic (`+`, `-`, `*`, comparisons) to multi-turn sandboxed Python expressions, regex/JSON extraction, and SQLite SME-shard queries.
- **Week 10 (Days 68–74): Long-Context (`4,096–16,384` tokens) Latency & Memory Optimization**
  - Optimize sliding-window (`W=512`) and hybrid full/window attention layers (`#575`, `#579`, `#582`) plus `int8` KV-cache so `8,192`–`16,384` context runs under `500 MB` RSS and `< 5s` prefill.
- **Week 11 (Days 75–81): Continual Learning Without Forgetting (`#510`)**
  - Gate original-model growth and SME cartridge distillation (`knowledge_is_power.py`, `sparse_cartridge_bank.py`) on verified held-out regressions using `reasoning_diagnostics.py`.
- **Week 12 (Days 82–90): Production Capsule, Benchmark Freeze & v1.0 Edge Release**
  - Publish reproducible `int4` (`~4 MB` for `8m`, `~20 MB` for `37m`, `~47 MB` for `100m_moe`) release capsules, freeze 90-day benchmark scorecards in `docs/BENCHMARKS.md`, and audit full `doctor-ci`.

---

## 3. Current Measured Benchmarks (`docs/BENCHMARKS.md`)

- **10-Kind Deduction Curriculum (`8m`, 50 held-out examples):**
  - Baseline 800-step `fp32`: `0.3200` (`16/50`), `2099.48s`
  - `#585` (`payload_weight=2.5` + `self_consistency_k=3`): `0.3600` (`18/50`), `1795.09s`
  - `#588` (`VocabCopyHead` + `payload_weight=2.5` + `rlvr_steps=60`): **`0.5000`** (`25/50` `after_alu`, `final_loss=0.179848`, `kind_0=1.00`, `kind_2=1.00`, `kind_3=0.80`, `kind_4=0.80`, `kind_7=1.00`), `2769.58s`
  - `#592` (fast `bs=8` + `sparse` + `recurrent_warmup` + `char_identifiers` + stratified `RLVR`): `0.3000` (`after_alu=0.2600`, `kind_5=0.80`, `kind_8=0.40`), **`1007.76s`** (**2.75x faster**)
- **6-Kind Deduction (`8m`, 600+600 steps, 24 eval):** `0.7083` (`17/24`), `1.0000` format rate, `< 500 MB` RSS.
- **Quantization & Compression:** `int4` achieves `5.83x–7.00x` compression (`4.06 MB` for `8m`, `20.14 MB` for `37m`, `47.46 MB` for `100m_moe`) with `0.9978–0.9999` cosine similarity; `int8` KV-cache achieves `3.76x` compression with `1.0000` top-1 match at `seq_len=511`.
- **Long Context (`8m`, NTK RoPE):** Tested up to `16,384` tokens (`756.82 MB` RSS, `W=512` `1.61x` faster than full attention at `16k`).
- **CI Suite:** `36/36` `doctor-ci` tests passing (`129.88s`), plus `10/10` DP/diagnostics/CLI tests (`32.52s`).

---

## 4. Project Trajectory & Comparison to Current LLMs

### Where AIX Is Heading
AIX is evolving into a **from-scratch, ultra-compact neuro-symbolic edge reasoning engine** designed to run offline on commodity CPUs (`< 1 GB` RAM, `4–47 MB` `int4` weights) with deterministic symbolic guardrails (In-Flight ALU, AST verification, `VocabCopyHead`, SQLite SME-RAG shards, and RLVR).

### Can AIX Surpass Current LLMs?
- **General Capabilities (Broad Knowledge, Coding, Open-Ended Reasoning): No.**  
  Frontier and open-weight LLMs (e.g., `7B–400B+` parameter models trained on trillions of tokens on GPU clusters) operate at `100x–50,000x` AIX's parameter and compute scale. Within an 8 GB CPU training/inference budget at `7M–87M` parameters, AIX will not surpass `7B+` LLMs on general world knowledge, creative writing, or large-codebase synthesis.
- **Narrow Verifiable Edge Niches: Yes (competitive or superior per-byte/per-watt).**  
  Where unconstrained small models (`0.5B–3B`) hallucinate arithmetic or ignore retrieved context, AIX's **In-Flight ALU**, **explicit `CONFLICT` / `INSUFFICIENT_EVIDENCE` abstention**, **`VocabCopyHead`**, and **`4–47 MB` `int4` footprint** allow it to outperform much larger *unverified* models on deterministic rule-routing, exact shard-grounded lookup/calculation, and strictly offline/embedded verification tasks.

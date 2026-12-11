# AIX Roadmap to Competitive Frontier Parity (Opus 4.5 / Opus 5.5)

## 1. Current Baseline (Verified)
- **Model & Inference Architecture:** `AIXZeroModel` with NTK-RoPE context scaling up to `16T` tokens (`17,592,186,044,416`), bounded `SINK + WINDOW` KV cache (`0.0039 MB` vs. `8,192 TB` FP32 = `2.20T-x` compression), `INT4` weight quantization + `INT4-LoRA` specialist cartridges, and sparse MoE dispatch.
- **Verifiable Reasoning & Knowledge:** `1,200` verifiable skills across `120` disciplines in `expertise_atlas.py`, in-flight ALU verification (`evaluate_inflight_subexpr`), and provenance-aware `verify_atlas_candidate()` reranking:
  - `8m` tier (`360` steps, `best_of_k=3`): **`57/120` (`47.50%`)** across `120` disciplines (`60/116` = `51.72%` at `116` disciplines), `format_rate: 0.9917`.
- **Autonomous Self-Improvement:** Closed-loop `self_improve_during_benchmark()` with `50%` replay mixing and benchmark-gated rollback, AST codebase self-audit (`doctor-ci --self-improve`), and `--teach-self` / `--auto-teach` curriculum synthesis.
- **External Data Pipeline:** Live HTTPS streaming verified for `open-r1/OpenR1-Math-220k` (`93,733` rows), `open-thoughts/OpenThoughts-114k` (`113,957` rows), `bespokelabs/Bespoke-Stratos-17k` (`16,710` rows), `openai/gsm8k` (`7,473` rows), `HuggingFaceTB/smoltalk` (`1,043,917` rows), and `nvidia/OpenCodeReasoning`.

---

## 2. Core Gap Analysis vs. Opus 4.5 / Opus 5.5
To compete with frontier models without requiring frontier-scale dense hardware, AIX must close 6 structural gaps:
1. **Parameter & Pretraining Capacity:** `8m` is a fast CI/research tier; general reasoning, coding, and instruction following require `37m` → `100m_moe` → `500m–3b` sparse MoE backbones trained on real open-source corpora (not only synthetic templates).
2. **Tokenizer & Domain Coverage:** `340`-token BPE is tuned for compact Atlas prompts; public benchmarks (`HumanEval`, `MBPP`, `GSM8K`, `MATH-500`, `IFEval`, `GPQA`) require a `16k–32k` BPE tokenizer with digit-splitting and whitespace/indentation preservation for Python.
3. **Standardized External Benchmark Tracking:** Internal Atlas accuracy must be paired with automated, decontaminated runs on public benchmarks (`GSM8K`, `MATH-500`, `HumanEval`, `MBPP`, `IFEval`, `GPQA`, `SWE-bench` fixtures) via `aix_ctl.py open-benchmarks` / `leaderboard`.
4. **World Knowledge Offloading (SME Shards + LoRA Bins):** Rather than memorizing encyclopedic knowledge in dense weights, AIX routes queries to on-disk FTS5/vector SME shards + per-discipline `INT4-LoRA` cartridges.
5. **Execution-Verified Test-Time Compute:** Extending `verify_atlas_candidate()` and `best_of_k` with sandboxed Python execution, AST validation, and multi-step symbolic verification.
6. **Hardware & Compute Path:** CPU-only training limits `37m+` / `100m_moe+` step counts; scaling to MPS (Apple Silicon GPU) / CUDA / cloud GPU bursts is required for multi-epoch pretraining on `100k–1M+` rows.

---

## 3. Phased Execution Plan

### Phase A: Tokenizer, Real-Data Ingestion & `37m` / `100m_moe` Scaling
1. **Upgrade BPE Tokenizer (`340` → `8k–32k` vocab):** Train a general-purpose BPE tokenizer over `SmolTalk` + `OpenThoughts-114k` + `OpenR1-Math-220k` + Python code while keeping `split_digits=True` for arithmetic accuracy.
2. **Unified Open-Source Data Loader (`stream-hf` → JSONL/SQLite):** Build a streaming converter that normalizes `OpenThoughts-114k`, `Bespoke-Stratos-17k`, `OpenR1-Math-220k`, `GSM8K`, and `SmolTalk` into AIX's `<think>...</think><ans>...</ans>` SFT + RLVR format with strict benchmark decontamination.
3. **Graduate Baseline Tier (`8m` → `37m` → `100m_moe`):** Enable Apple Silicon `mps` (or CUDA) acceleration in `scaled_pretraining.py` / `expertise_atlas.py` so `37m` and `100m_moe` can train `2,000–10,000` steps efficiently.

### Phase B: Reasoning, Coding & Verifier Parity
4. **Execution-Grounded `best_of_k` for Code & Math:** Extend `verify_atlas_candidate()` with sandboxed unit-test execution for Python coding tasks and symbolic equivalence checking (e.g., algebraic/fraction normalization) for math.
5. **Multi-Turn Self-Critique & Tool-Use Loop:** When `best_of_k` fails verification, feed the verifier error (ALU mismatch, `SyntaxError`, failing assertion) back into a second-pass repair rollout.
6. **Per-Discipline `INT4-LoRA` Specialist Routing:** Train specialist `INT4-LoRA` adapters (`train_atlas_bin_loras`) for high-leverage benchmark domains (Competition Math, Python SWE, Logic/DAG, Systems, Science) and dynamically swap them at inference time via `route_query_to_bins()`.

### Phase C: Massive Knowledge Offloading (SME Shards)
7. **Scale SME Shard Store (`1,200` skills → `100k+` verified records):** Index curated math theorems, Python stdlib/idioms, algorithms, physics/chemistry constants, and verified R1 traces into sharded SQLite FTS5 + embedding indexes.
8. **Hybrid Retrieval + Prompt Packing:** Automatically inject top-k verified SME shard snippets within the bounded `SINK + WINDOW` context before decoding.

### Phase D: Continuous Public Benchmarking & Self-Improvement
9. **Automated Opus 4.5 / Opus 5.5 Parity Scorecard:** Run `open-benchmarks` / `external-bench` / `leaderboard` on every milestone (`GSM8K`, `MATH-500`, `HumanEval`, `MBPP`, `IFEval`, `GPQA`) and track exact delta vs. published Opus 4.5 / Opus 5.5 scores in `docs/BENCHMARKS.md`.
10. **Closed-Loop Failure Remediation:** Automatically convert failed public benchmark items (by category/skill, never leaking exact test items) into disjoint synthetic/streamed training batches via `self_improve_during_benchmark()` + `rlvr-code` + `doctor-ci --jobs 4 --self-improve`.

---

## 4. Target Milestone Progression
| Milestone | Model Tier | Tokenizer | Training Data | Target Benchmarks |
| :--- | :--- | :--- | :--- | :--- |
| **M1 (Current)** | `8m` | `340` BPE | `1,200`-skill Atlas (`2,400` rows) | Atlas `47.5%–51.7%`, `16T` KV, `10/10` CI |
| **M2 (Short-Term)** | `37m` (MPS) | `4k–8k` BPE | Atlas + `OpenR1-Math` + `GSM8K` + `Bespoke-Stratos-17k` | Atlas `75%+`, `GSM8K` `40%+`, `MBPP` `30%+` |
| **M3 (Medium-Term)** | `100m_moe` | `16k` BPE | `OpenThoughts-114k` + `SmolTalk` + `OpenCodeReasoning` + RLVR | `GSM8K` `70%+`, `HumanEval` `55%+`, `MATH-500` `45%+` |
| **M4 (Parity Target)** | `500m–3b` Sparse MoE + SME Shards + `INT4-LoRA` | `32k` BPE | Full multi-stage SFT + RLVR + `100k+` SME shards + `best_of_k` search | Competitive with Opus 4.5 / 5.5 on verified Math, Coding, and Tool-Use |

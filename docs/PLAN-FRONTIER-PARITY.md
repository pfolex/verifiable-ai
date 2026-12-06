# Engineering Plan: Scaling AIX Toward Frontier (Opus-Class) Benchmark Parity

**Baseline:** AIX `main` @ `fefa2d3` (`8m` `7.2M`, `37m` `36.8M`, `100m_moe` `87.3M` physical params; CPU 8 GB RAM baseline; `0.5000` on 10-kind `deduction-study` `#588`).

---

## 1. Honest Engineering Baseline & Constraints

Before laying out the roadmap, two physical constraints must be stated plainly:

1. **A `7M–87M` model on an 8 GB CPU cannot match frontier Opus-class models on general benchmarks.**  
   Frontier Opus-class models rely on orders-of-magnitude larger parameter counts, trillions of pretraining tokens, massive post-training RL clusters, and high-throughput GPU inference. Even with perfect SME-shard retrieval, `8m`–`100m_moe` lacks the representational capacity for deep multi-file software engineering, graduate-level science, or complex open-ended synthesis.
2. **Where AIX's architecture *can* scale toward frontier parity:**  
   AIX's core design — **Recurrent Latent Reasoning + Sparse MoE + `VocabCopyHead` + In-Flight Symbolic ALU/AST Verifiers + SME-Shard Retrieval + RLVR** — is the right neuro-symbolic blueprint. To reach Opus-class benchmark scores, AIX must scale **along four axes simultaneously**:
   - **Scale 1:** Compute & Parameter Capacity (`100m_moe` → `1B–3B` → `7B–32B` sparse MoE on multi-GPU/TPU)
   - **Scale 2:** Agentic Multi-Hop SME Retrieval & Tool Execution
   - **Scale 3:** Real-World Verifiable RLVR (SWE-bench / Math / Formal Verifiers)
   - **Scale 4:** Test-Time Search & Process-Verified Distillation

---

## 2. Five-Stage Plan to Frontier Benchmark Parity

### Stage 1: Perfect the Compact Neuro-Symbolic Core (`8m` & `100m_moe`, Local CPU/MPS)
*Goal: Prove 95%+ accuracy on all verifiable context-grounded deduction, arithmetic, and Python synthesis tasks before scaling compute.*
- Achieve `≥ 0.95` on the 10-kind `deduction-study` (`kind_0..kind_9`) and `distractor_shards=16` by completing `VocabCopyHead` span-copy supervision, `char_identifiers`, and stratified RLVR.
- Close `#540` (native C++/NEON/AVX2 `int4` kernels) and `#490` (AST + `unittest` RLVR for multi-function Python).
- **Exit Gate:** `100m_moe` hits `≥ 0.90` on 10-kind deduction, `≥ 0.85` on `distractor_shards=16`, and passes `lm_eval_integration.py` baselines on GSM8K-micro and MBPP-micro.

### Stage 2: Move Beyond 8 GB CPU to GPU/Accelerator Distributed Training (`1B–3B` Active / `7B–16B` Total MoE)
*Goal: Unlock general language fluency, code comprehension, and multi-hop planning capacity.*
- Extend `backend_interface.py` and `data_parallel_trainer.py` to PyTorch `DDP`/`FSDP` + `bfloat16`/`fp8` on multi-GPU nodes while preserving `int4` edge export.
- Introduce two new `AIXZeroConfig` tiers: `1.5b_moe` (`d_model=1536`, `E=16`, `top_k=2`, `VocabCopyHead`) and `7b_moe` (`d_model=2560`, `E=32`, `top_k=2`, `VocabCopyHead`, `32k–128k` NTK/YaRN context).
- Pretrain on high-signal curated corpora (code repositories, mathematical proofs, textbooks, multi-hop QA, tool-use traces).
- **Exit Gate:** Competitive with strong open-weight `3B–7B` models on MMLU-Pro, GSM8K, and HumanEval+.

### Stage 3: Agentic Multi-Hop SME-Shard Retrieval & Tool Loop
*Goal: Turn SME shards into an unbounded, zero-hallucination external world-knowledge engine.*
- Upgrade `sme_shard_retriever.py` from single-turn `top_k` lookup to **iterative query-reformulation + hybrid dense/BM25/graph retrieval** over million-shard SQLite/FAISS/LanceDB stores.
- Embed an **Agentic Tool Loop** inside `generate_verified`:
  - `<search>query</search>` → fetch SME shards
  - `<py>code</py>` → execute in sandboxed Python/SymPy/shell verifier
  - `<think>...</think>` → latent + explicit reasoning with In-Flight ALU
  - `<ans>...</ans>` → verified final output or `INSUFFICIENT_EVIDENCE` / `CONFLICT`
- **Exit Gate:** Outperforms parametric-only larger models on multi-hop RAG benchmarks (HotpotQA, MuSiQue, internal codebase Q&A).

### Stage 4: Large-Scale RLVR + Verified Teacher Distillation
*Goal: Align the model on hard reasoning chains where answers are objectively verifiable.*
- **Verified Teacher Distillation (`verified_distillation.py`):** Sample reasoning + tool traces from frontier teachers, **reject any trace that fails unit tests / SymPy / ground-truth checks**, and train AIX on verified trajectories only.
- **Large-Scale GRPO/RLVR:** Train on tens of thousands of verifiable tasks across:
  - Software engineering patches (SWE-bench / `patch_dataset.py` with real `pytest`/`unittest` sandboxes)
  - Competition math (AIME/MATH with SymPy/Lean symbolic equivalence checks)
  - Multi-hop evidence synthesis with contradictory/missing shards
- **Exit Gate:** Verified pass@1 matches strong `32B–70B` open reasoning models on MATH, LiveCodeBench, and SWE-bench-Lite.

### Stage 5: Inference-Time Compute Scaling (Tree Search + Verifier Reranking)
*Goal: Close the final gap to frontier Opus-class benchmarks via test-time search.*
- Scale `generate_self_consistent` (`#584`, `#590`) from `K=3` majority vote to **Verifier-Guided Tree Search (MCTS / Best-of-N with `ValueVerificationHead` + execution feedback)** (`K=16..64` rollouts on hard problems, `K=1` via `reasoning_budget.py` on easy ones).
- Prune invalid branches mid-generation using In-Flight ALU, syntax/type checkers, and unit tests.
- Benchmark continuously via `open_benchmark_adapters.py` against SWE-bench Verified, GPQA Diamond, AIME/MATH, LiveCodeBench, and MMLU-Pro.

---

## 3. Summary Assessment

- **Can AIX reach Opus-class benchmark parity while staying `7M–87M` on an 8 GB CPU?** **No** — parameter capacity and training compute are hard physical limits.
- **Can AIX's architecture (`Recurrent MoE + VocabCopyHead + SME Shards + In-Flight ALU/AST + RLVR + Test-Time Search`) reach Opus-class benchmarks if scaled to `7B–32B` MoE with GPU clusters, real-world RLVR, and multi-hop tool loops?** **Yes, in verifiable reasoning, coding, math, and grounded RAG**, where symbolic verifiers + iterative retrieval + test-time search act as a massive force multiplier over pure parametric models.

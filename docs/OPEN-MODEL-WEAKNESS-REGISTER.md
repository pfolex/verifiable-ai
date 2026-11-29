# AIX Open-Model Weakness Investigations Register (`#450`)

This register tracks reproducible investigations into open-model and AIX-Zero behavior, separating **implementation defects** from **architecture tradeoffs** and **training/data limitations**.

## 1. `AIX-ZERO-ROPE-PREFIX-LENGTH-01` (`architecture_tradeoff`)
- **Target:** `pfolex/verifiable-ai` (`AIXZeroModel` 817K MoE, MIT)
- **Symptom:** Training a single 49,152-parameter FFN specialist cartridge across mixed discovered-subject prefixes (`len(prefix)` in `12..41`) yielded `1.34%` (`2/149`) unassisted neural accuracy.
- **Root Cause:** Rotary Position Embeddings (RoPE) shift `num=...;den=...->ratio?` across 22 distinct token offsets depending on prefix length.
- **Bounded Remedy:** Group discovered-subject training and inheritance by exact RoPE prefix length `len(prefix)` in [routed_specialist_training.py](file:///Users/alexpfeil/.gemini/antigravity/scratch/verifiable-ai/aix_zero/routed_specialist_training.py) and [meta_ai_autopilot.py](file:///Users/alexpfeil/.gemini/antigravity/scratch/verifiable-ai/aix_zero/meta_ai_autopilot.py).
- **Measured Outcome:** `L=33` unseen test accuracy jumped to `100.0%` (`3/3`), and overall `Discovered SME` climbed from `1.34%` to `24.7%` (`44/178` at Cycle `#273`).

## 2. `AIX-ZERO-SHA256-DTYPE-MISMATCH-02` (`implementation_defect`)
- **Target:** `pfolex/verifiable-ai` (`SparseExpertCartridgeBank`, MIT)
- **Symptom:** Routed arena evaluation silently fell back to the unrouted base model (`4.39%` neural-only) despite passing cartridge validation.
- **Root Cause:** `compute_model_state_sha256` hashed `str(val.dtype)` (`'torch.float32'`) while `run_frontier_arena_evaluation` hashed `value.dtype` (`torch.float32`).
- **Bounded Remedy:** Aligned `compute_model_state_sha256` to hash `val.dtype`.
- **Measured Outcome:** Unassisted Raw Neural Arena jumped from `4.39%` to `44.74%` (`51/114` at Cycle `#243`).

## 3. `AIX-ZERO-DISJOINT-GENERALIZATION-03` (`training_data_limitation`)
- **Target:** `pfolex/verifiable-ai` (`AIXZeroModel` scratch-initialized `d_model=64`, MoE vs. Dense)
- **Symptom:** Random-initialized models memorize in-distribution training examples (`16/16` / `100%` at `100` steps, `lr=4e-3`, `4.9041 -> 0.0059` loss) but score `0/4` (`0.0%`, Wilson 95% CI `[0.0, 0.3244]`) on disjoint task families.
- **Preregistered MoE vs. Dense Comparison (`steps=40`, `lr=3e-3`, `seeds=(101, 202)`):**
  - `moe_reasoning` (`180,034` params, `80.02B` est. FLOPs, `27.066s`): `8/16` (`50.0%`) & `3/16` (`18.75%`) train fit; `0/4` development, `0/4` retention.
  - `dense_transformer` (`204,354` params, `90.83B` est. FLOPs, `19.401s`): `4/16` (`25.0%`) & `0/16` (`0.0%`) train fit; `0/4` development, `0/4` retention.
- **Conclusion:** Sparse MoE optimizes training loss faster per FLOP than Dense, but zero-shot transfer to unseen task families requires multi-family pretraining diversity rather than longer single-family optimization.

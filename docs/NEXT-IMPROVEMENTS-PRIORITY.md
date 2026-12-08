# Prioritized Next Improvements for AIX

**Baseline:** `main` @ `4c58424` (`38/38` `doctor-ci` passing).

---

## 1. Improve Testing Results & Output Correctness (`#613`, `#614`, `#486`, `#508`)

1. **`#613` — Auxiliary `VocabCopyHead` Copy-Alignment Loss + 2-Step ALU Guard + Surgical RLVR:**
   - **Observed gap:** `diagnose-reasoning` identifies `operand_or_key_copy_error` as the top failure mode on `kind_6` (`0/5`), `kind_9` (`0/5`), `kind_1` (`0/5`–`2/5`), and `code_repair` (`0.60`–`0.70`), while `finance_ops` (`0/10` on `expertise-atlas`) stopped after step 1 (`15*12=180</think>`) instead of completing `;rev-cost=`.
   - **Fix:** Supervise `VocabCopyHead` attention weights (`alpha`) directly onto matching prompt token positions during SFT; mask `</think>` for 1–2 tokens when `evaluate_inflight_subexpr` returns `is_final=False` on multi-step prompts; run `aix_ctl.py surgical-rlvr` on weak kinds.
2. **`#614` — Connect `BinLoRAAdapterBank` (`#611`) + `SMEShardRetriever.query_routed` (`#607`):**
   - **Observed gap:** `8m` pretrained `int4-LoRA` reached `0.7750` (`31/40`, `regex_match: 0.00 -> 1.00`, `json_extract: 0.60 -> 1.00`) using only `379K` trainable params, while multi-task full-model runs suffer cross-kind interference (`kind_5`/`kind_8` vs. `kind_0..4`).
   - **Fix:** Automatically activate the matching `~1.5 MB` LoRA adapter for `routed_bins[0]` in `aix_ctl.py chat` on a single frozen `4 MB` `int4` base.
3. **`#486`, `#508` — Train `37m` & `100m_moe` Past Under-Training:**
   - **Observed gap:** `37m` (`0.1667` at 240 steps) and `100m_moe` (`0.1250` at 80 steps) remain severely under-trained relative to `8m`.

---

## 2. Increase Max Tokens (`4k → 16k–32k+`) (`#615`)

1. **`#615` — Bound `PromptPointerAttention` KV-Cache to `O(W)` & Auto-Chunk Prefill:**
   - **Observed gap:** `GroupedQueryAttention` (`#608`) and `VocabCopyHead` (`#612`) truncate `present_kv` to `attention_window` (`44.07 MB -> 7.45 MB` at `4k`, `5.91x` reduction), **but** `PromptPointerAttention` in `RecurrentReasoningBlock` (`aix_zero/architecture.py`) still concatenates `k, v` across all `T` tokens, and `generate_verified` does not yet auto-call `chunked_prefill_cached`.
   - **Fix:** Truncate `PromptPointerAttention` `present_kv` to `attention_window` and auto-dispatch `chunked_prefill_cached(..., chunk_size=512)` in `generate_verified` when `len(prompt_ids) > 512`.

---

## 3. Decrease Resources While Increasing Correctness (`#616`, `#510`)

1. **`#616` — `T_q=1` Direct Top-2 MoE Fast Path + Compiled C++/`Accelerate` `int4` Kernel:**
   - **Observed gap:** In `quant-bench --tier 8m`, uncached `int4` is `255.2 ms` vs. `106.7 ms` `fp32`, and `MixtureOfReasoningExperts._dispatch_sparse` runs `torch.where` + `index_select` + `index_copy` across all experts even when decoding `1` token (`T_q=1`).
   - **Fix:** Add a direct top-2 fast path when `flat_x.shape[0] == 1` and a compiled C++/`cblas_sgemm` `int4` tile kernel to close the `2.4x` uncached `int4` gap without `fp32` weight caching in RAM.
2. **Budget-Gated Reranking (`route_reasoning_budget` + `generate_verified_reranked`):**
   - **Fix:** Use `K=1` on easy lookups and trigger batched prefix-KV `K=4..8` ALU/AST reranking (`4.30x` faster at `K=16`) only on hard multi-hop/code queries.

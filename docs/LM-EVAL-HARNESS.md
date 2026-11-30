# LM Evaluation Harness Integration (`#464`)

- **Pinned Harness Reference:** `EleutherAI/lm-evaluation-harness@v0.4.5`
- **Adapter:** [`aix_zero/lm_eval_integration.py`](file:///Users/alexpfeil/.gemini/antigravity/scratch/verifiable-ai/aix_zero/lm_eval_integration.py) (`AIXLMEvalBackend` implementing `generate_until` and `loglikelihood`, plus `run_paired_lm_eval_comparison`).
- **Track Separation:** Reports `neural_only`, `routed`, `retrieved`, `alu`, and `peer_assisted` tracks separately under identical prompts, tokenizer, decoding (`greedy`), and dataset SHA-256 checks.

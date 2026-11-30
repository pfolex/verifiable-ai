"""LM Evaluation Harness compatible AIX backend adapter and paired comparison runner (#464)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.external_benchmark_adapter import (
    evaluate_backend_on_pinned_external_benchmark,
    load_pinned_external_benchmark,
)


PINNED_LM_EVAL_HARNESS_REV = "EleutherAI/lm-evaluation-harness@v0.4.5"


class AIXLMEvalBackend:
    """LM-Eval-Harness compatible wrapper around AIXZeroBackendAdapter (`generate_until` & `loglikelihood`)."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        state_dict_override_path: Optional[Path] = None,
        assistance_mode: str = "neural_only",
    ) -> None:
        if assistance_mode not in ("neural_only", "routed", "retrieved", "alu", "peer_assisted"):
            raise ValueError(f"Unsupported assistance_mode: {assistance_mode}")
        self.assistance_mode = assistance_mode
        self.adapter = AIXZeroBackendAdapter(
            checkpoint_path,
            state_dict_override_path=state_dict_override_path,
        )

    def generate_until(self, requests: Sequence[Dict[str, Any]]) -> List[str]:
        """Execute `generate_until` requests with fixed decoding budget."""
        outputs: List[str] = []
        for req in requests:
            prompt = str(req["prompt"])
            max_toks = int(req.get("max_gen_toks", 36))
            res = self.adapter.generate(prompt, max_new_tokens=max_toks)
            outputs.append(str(res["completion"]))
        return outputs

    def loglikelihood(self, requests: Sequence[Dict[str, Any]]) -> List[tuple[float, bool]]:
        """Compute exact sequence log-likelihood and greedy-match flag on `(context, continuation)`."""
        tok = self.adapter.tokenizer
        model = self.adapter.model
        results: List[tuple[float, bool]] = []
        for req in requests:
            ctx = str(req["context"])
            cont = str(req["continuation"])
            ctx_ids = tok.encode(ctx)
            cont_ids = tok.encode(cont)
            if not cont_ids:
                results.append((0.0, True))
                continue
            full_ids = (ctx_ids + cont_ids)[: self.adapter.model.config.max_seq_len]
            x = torch.tensor([full_ids[:-1]], dtype=torch.long)
            y = torch.tensor([full_ids[1:]], dtype=torch.long)
            with torch.no_grad():
                logits = model(x)["logits"]
                log_probs = torch.log_softmax(logits, dim=-1)
                start_idx = max(0, len(ctx_ids) - 1)
                total_ll = 0.0
                all_greedy = True
                for pos in range(start_idx, y.shape[1]):
                    tgt = int(y[0, pos].item())
                    total_ll += float(log_probs[0, pos, tgt].item())
                    if int(logits[0, pos].argmax(dim=-1).item()) != tgt:
                        all_greedy = False
                results.append((round(total_ll, 6), all_greedy))
        return results


def run_paired_lm_eval_comparison(
    *,
    baseline_ckpt: Path,
    candidate_ckpt: Path,
    benchmark_jsonl: Path,
    output_dir: Path,
    candidate_state_override: Optional[Path] = None,
    max_new_tokens: int = 36,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare baseline and candidate under identical prompt, tokenizer, decoding, and dataset hashes."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    bundle = load_pinned_external_benchmark(benchmark_jsonl)
    if limit is not None:
        bundle["rows"] = list(bundle["rows"])[: int(limit)]
    base_backend = AIXLMEvalBackend(baseline_ckpt, assistance_mode="neural_only")
    cand_backend = AIXLMEvalBackend(
        candidate_ckpt,
        state_dict_override_path=candidate_state_override,
        assistance_mode="neural_only",
    )
    base_rep = evaluate_backend_on_pinned_external_benchmark(
        base_backend.adapter,
        bundle,
        max_new_tokens=max_new_tokens,
    )
    cand_rep = evaluate_backend_on_pinned_external_benchmark(
        cand_backend.adapter,
        bundle,
        max_new_tokens=max_new_tokens,
    )

    if base_rep["benchmark_sha256"] != cand_rep["benchmark_sha256"]:
        raise RuntimeError("Dataset SHA-256 mismatch between baseline and candidate")

    report = {
        "schema_version": "1.0.0",
        "lm_eval_harness_pinned_revision": PINNED_LM_EVAL_HARNESS_REV,
        "assistance_track": "neural_only",
        "dataset_path": str(benchmark_jsonl),
        "dataset_sha256": base_rep["benchmark_sha256"],
        "identical_eval_conditions": {
            "max_new_tokens": int(max_new_tokens),
            "few_shot": 0,
            "decoding": "greedy",
            "quantization": "none_fp32",
        },
        "baseline": {
            "model_sha256": base_rep["model_identity"]["state_sha256"],
            "accuracy": base_rep["accuracy"],
            "correct": base_rep["correct"],
            "total": base_rep["tested_samples"],
            "wilson_95_ci": base_rep["wilson_95_ci"],
        },
        "candidate": {
            "model_sha256": cand_rep["model_identity"]["state_sha256"],
            "accuracy": cand_rep["accuracy"],
            "correct": cand_rep["correct"],
            "total": cand_rep["tested_samples"],
            "wilson_95_ci": cand_rep["wilson_95_ci"],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scope_note": "Measures exact pinned benchmark split only; not an overall intelligence ranking.",
    }
    (out / "lm_eval_paired_comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report

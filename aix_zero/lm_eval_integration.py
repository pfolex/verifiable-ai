"""Real EleutherAI lm-evaluation-harness integration, adapter semantics, and paired comparison (#464, #474-#476)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.external_benchmark_adapter import (
    evaluate_backend_on_pinned_external_benchmark,
    load_pinned_external_benchmark,
)

try:
    from lm_eval.api.model import LM as _LMEvalBase  # type: ignore
except ImportError:
    _LMEvalBase = object  # type: ignore


PINNED_LM_EVAL_HARNESS_REV = "EleutherAI/lm-evaluation-harness@v0.4.5"


def get_installed_lm_eval_version() -> Optional[str]:
    """Return the actual installed `lm-eval` package version, or None if unavailable."""
    try:
        import lm_eval  # noqa: F401
        return importlib.metadata.version("lm-eval")
    except Exception:
        return None


def _extract_req_args(req: Any, kind: str) -> Any:
    """Support both `lm_eval.api.instance.Instance` objects and dict requests."""
    if hasattr(req, "args"):
        return req.args
    if isinstance(req, dict):
        if kind == "generate_until":
            return (req["prompt"], {"until": req.get("until"), "max_gen_toks": req.get("max_gen_toks", 36)})
        if kind == "loglikelihood":
            return (req["context"], req["continuation"])
        if kind == "loglikelihood_rolling":
            return (req["context"],)
    raise TypeError(f"Unsupported request object for {kind}: {type(req).__name__}")


class AIXLMEvalBackend(_LMEvalBase):  # type: ignore[misc]
    """LM-Eval-Harness compatible wrapper around AIXZeroBackendAdapter (`#474`, `#475`)."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        state_dict_override_path: Optional[Path] = None,
        assistance_mode: str = "neural_only",
        raise_on_overlength: bool = True,
        max_seq_len: Optional[int] = None,
        rope_scaling_type: str = "ntk",
        preloaded_model: Optional[Any] = None,
        preloaded_tokenizer: Optional[Any] = None,
    ) -> None:
        if _LMEvalBase is not object:
            super().__init__()
        if assistance_mode != "neural_only":
            raise NotImplementedError(
                f"AIXLMEvalBackend currently supports 'neural_only' only; {assistance_mode!r} is unavailable (never relabeled)."
            )
        self.assistance_mode = assistance_mode
        self.raise_on_overlength = bool(raise_on_overlength)
        self.overlength_records: List[Dict[str, Any]] = []
        if preloaded_model is not None and preloaded_tokenizer is not None:
            from types import SimpleNamespace
            self.adapter = SimpleNamespace(model=preloaded_model, tokenizer=preloaded_tokenizer)
        else:
            self.adapter = AIXZeroBackendAdapter(
                checkpoint_path,
                state_dict_override_path=state_dict_override_path,
                max_seq_len=max_seq_len,
                rope_scaling_type=rope_scaling_type,
            )
        self._rank = 0
        self._world_size = 1

    @property
    def eot_token_id(self) -> int:
        return int(self.adapter.tokenizer.eos_id)

    @property
    def max_length(self) -> int:
        return int(self.adapter.model.config.max_seq_len)

    @property
    def max_gen_toks(self) -> int:
        return 36

    @property
    def batch_size(self) -> int:
        return 1

    @property
    def device(self) -> str:
        return "cpu"

    def tok_encode(self, string: str, **kwargs: Any) -> List[int]:
        add_bos = bool(kwargs.get("add_bos", False))
        return self.adapter.tokenizer.encode(string, add_bos=add_bos, add_eos=False)

    def tok_decode(self, tokens: Sequence[int]) -> str:
        return self.adapter.tokenizer.decode(list(tokens), skip_special=True)

    def generate_until(self, requests: Sequence[Any]) -> List[str]:
        """Execute `generate_until` requests honoring stop sequences, deterministic decoding, and context bounds."""
        outputs: List[str] = []
        tok = self.adapter.tokenizer
        for req in requests:
            prompt, gen_kwargs = _extract_req_args(req, "generate_until")
            prompt_str = str(prompt)
            p_ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
            max_toks = int((gen_kwargs or {}).get("max_gen_toks", self.max_gen_toks))
            if len(p_ids) + max_toks > self.max_length:
                msg = f"Input + generation ({len(p_ids)}+{max_toks}) exceeds native max_seq_len={self.max_length}"
                if self.raise_on_overlength:
                    raise ValueError(msg)
                self.overlength_records.append({"input_tokens": len(p_ids), "max_gen_toks": max_toks, "reason": msg})
                outputs.append("")
                continue
            res = self.adapter.generate(prompt_str, max_new_tokens=max_toks)
            comp = str(res["completion"])
            if comp.startswith(prompt_str):
                comp = comp[len(prompt_str) :]
            until = (gen_kwargs or {}).get("until") or []
            if isinstance(until, str):
                until = [until]
            for stop_seq in until:
                if stop_seq and stop_seq in comp:
                    comp = comp.split(stop_seq, 1)[0]
            outputs.append(comp)
        return outputs

    def loglikelihood(self, requests: Sequence[Any]) -> List[Tuple[float, bool]]:
        """Compute exact sequence log-likelihood and greedy-match flag with strict BOS/context boundaries."""
        tok = self.adapter.tokenizer
        model = self.adapter.model
        results: List[Tuple[float, bool]] = []
        for req in requests:
            ctx, cont = _extract_req_args(req, "loglikelihood")
            ctx_str, cont_str = str(ctx), str(cont)
            if not cont_str:
                results.append((0.0, True))
                continue
            ctx_ids = tok.encode(ctx_str, add_bos=True, add_eos=False)
            cont_ids = tok.encode(cont_str, add_bos=False, add_eos=False)
            if not cont_ids:
                results.append((0.0, True))
                continue
            if len(ctx_ids) + len(cont_ids) > self.max_length:
                raise ValueError(
                    f"Context + continuation ({len(ctx_ids)}+{len(cont_ids)}) exceeds native max_seq_len={self.max_length}"
                )
            full_ids = ctx_ids + cont_ids
            x = torch.tensor([full_ids[:-1]], dtype=torch.long)
            y = torch.tensor([full_ids[1:]], dtype=torch.long)
            with torch.no_grad():
                logits = model(x)["logits"]
                log_probs = torch.log_softmax(logits, dim=-1)
                start_idx = len(ctx_ids) - 1
                total_ll = 0.0
                all_greedy = True
                for pos in range(start_idx, y.shape[1]):
                    tgt = int(y[0, pos].item())
                    total_ll += float(log_probs[0, pos, tgt].item())
                    if int(logits[0, pos].argmax(dim=-1).item()) != tgt:
                        all_greedy = False
                results.append((round(total_ll, 6), all_greedy))
        return results

    def loglikelihood_rolling(self, requests: Sequence[Any]) -> List[float]:
        """Compute rolling log-likelihood over full strings within `max_length`."""
        totals: List[float] = []
        for req in requests:
            (text,) = _extract_req_args(req, "loglikelihood_rolling")
            ll, _ = self.loglikelihood([("", str(text))])[0] if False else self.loglikelihood([{"context": "", "continuation": str(text)}])[0]
            totals.append(ll)
        return totals


def run_real_lm_eval_harness(
    *,
    lm_model: Any,
    tasks: Sequence[str],
    output_dir: Path,
    limit: Optional[int] = 4,
    num_fewshot: int = 0,
    task_manager: Any = None,
) -> Dict[str, Any]:
    """Invoke actual `lm_eval.simple_evaluate` and preserve native results JSON + checksums (`#474`)."""
    ver = get_installed_lm_eval_version()
    if ver is None:
        raise ImportError("lm-eval is not installed in this Python environment; cannot execute real harness")
    import lm_eval  # type: ignore

    t0 = time.perf_counter()
    raw = lm_eval.simple_evaluate(
        model=lm_model,
        tasks=list(tasks),
        num_fewshot=int(num_fewshot),
        limit=limit,
        task_manager=task_manager,
        log_samples=True,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    native_path = out / "lm_eval_native_results.json"
    serializable = {
        "results": raw.get("results", {}),
        "configs": raw.get("configs", {}),
        "versions": raw.get("versions", {}),
        "n-samples": raw.get("n-samples", {}),
    }
    native_path.write_text(json.dumps(serializable, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "1.0.0",
        "report_origin": "eleutherai_lm_eval_harness_actual",
        "installed_lm_eval_version": ver,
        "tasks": list(tasks),
        "limit": limit,
        "num_fewshot": int(num_fewshot),
        "results": serializable["results"],
        "native_results_path": str(native_path),
        "native_results_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    (out / "lm_eval_harness_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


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
    """Compare baseline and candidate on a pinned external JSONL under identical conditions."""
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
        "report_origin": "aix_pinned_external_jsonl_evaluator",
        "lm_eval_harness_pinned_revision": PINNED_LM_EVAL_HARNESS_REV,
        "installed_lm_eval_version": get_installed_lm_eval_version(),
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

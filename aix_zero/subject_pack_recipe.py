"""Immutable subject-pack training recipe runner (#468)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from aix_zero.backend_interface import AIXZeroBackendAdapter
from aix_zero.evaluation_exposure import EvaluationExposureLedger
from aix_zero.pack_selector import verify_pack_directory
from aix_zero.task_contracts import score_task_completion, validate_task_contract


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_immutable_subject_pack_recipe(
    *,
    recipe_id: str,
    pack_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    contract_id: str,
    retention_examples: Sequence[Dict[str, str]],
    steps: int = 3,
    lr: float = 1e-3,
    seed: int = 20261130,
    max_tokens_budget: int = 16384,
) -> Dict[str, Any]:
    """Execute baseline -> isolated train -> fresh reload -> dev/retention eval for a verified subject pack."""
    t0 = time.perf_counter()
    contract = validate_task_contract(contract_id)
    pack_manifest = verify_pack_directory(pack_dir)
    if not retention_examples:
        raise ValueError("Recipe requires non-empty explicit retention_examples")
    ckpt = Path(checkpoint_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {ckpt}")

    base_sha_before = _file_sha256(ckpt)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    pdir = Path(pack_dir)
    train_rows = [json.loads(line) for line in (pdir / pack_manifest["split_files"]["train"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_rows = [json.loads(line) for line in (pdir / pack_manifest["split_files"]["development"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not train_rows or not dev_rows:
        raise ValueError("Subject pack must have non-empty train and development splits")

    base_backend = AIXZeroBackendAdapter(ckpt)
    base_state_sha = base_backend.inspect_model()["state_sha256"]
    max_new = int(contract["max_new_tokens"])

    def _eval_split(backend: AIXZeroBackendAdapter, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        correct = 0
        cases = []
        for r in rows:
            prompt = str(r["prompt"])
            gold = str(r.get("target", r.get("gold", "")))
            gen = backend.generate(prompt, max_new_tokens=max_new)
            sc = score_task_completion(contract_id=contract_id, completion=gen["completion"], gold=gold)
            if sc["correct"]:
                correct += 1
            cases.append({"prompt": prompt, "correct": sc["correct"], "extracted": sc.get("extracted_answer")})
        return {"correct": correct, "total": len(rows), "accuracy": round(correct / max(1, len(rows)), 4), "cases": cases}

    base_dev = _eval_split(base_backend, dev_rows)
    base_ret = _eval_split(base_backend, retention_examples)

    cand_trainer = AIXZeroBackendAdapter(ckpt)
    train_examples = [{"prompt": r["prompt"], "completion": f"<ans>{r['target']}</ans>"} for r in train_rows]
    tokens_per_epoch = sum(cand_trainer.count_example_tokens(ex["prompt"], ex["completion"]) for ex in train_examples)
    est_tokens = tokens_per_epoch * int(steps)
    if est_tokens > int(max_tokens_budget):
        raise ValueError(f"Recipe token budget exceeded before training: {est_tokens} > {max_tokens_budget}")

    tr_res = cand_trainer.train_step(train_examples, lr=float(lr), steps=int(steps))
    cand_ckpt_path = out / "candidate_state.pt"
    torch.save(cand_trainer.model.state_dict(), cand_ckpt_path)

    # Fresh-process/instance reload
    cand_reloaded = AIXZeroBackendAdapter(ckpt)
    reload_info = cand_reloaded.reload_artifact(cand_ckpt_path)
    cand_dev = _eval_split(cand_reloaded, dev_rows)
    cand_ret = _eval_split(cand_reloaded, retention_examples)

    base_sha_after = _file_sha256(ckpt)
    base_preserved = base_sha_before == base_sha_after

    ledger = EvaluationExposureLedger(out / "exposure_ledger.json")
    for r in dev_rows:
        ledger.record_exposure(
            model_sha256=reload_info["state_sha256"],
            task_id=str(r.get("example_id", r["prompt"])),
            task_family=str(r.get("task_family", "unknown")),
            split_role="development_tuning",
            source=pack_manifest["subject_id"],
        )

    result = {
        "schema_version": "1.0.0",
        "recipe_id": recipe_id,
        "subject_id": pack_manifest["subject_id"],
        "contract_id": contract_id,
        "scorer_id": contract["scorer_id"],
        "pack_manifest_sha256": _file_sha256(pdir / "manifest.json"),
        "base_checkpoint_sha256_before": base_sha_before,
        "base_checkpoint_sha256_after": base_sha_after,
        "base_preserved": base_preserved,
        "base_state_sha256": base_state_sha,
        "candidate_artifact_path": str(cand_ckpt_path),
        "candidate_state_sha256": reload_info["state_sha256"],
        "reload_verified": bool(reload_info.get("reloaded", False)),
        "assistance_mode": "neural_only",
        "training": tr_res,
        "tokens_used": est_tokens,
        "baseline_dev": base_dev,
        "candidate_dev": cand_dev,
        "baseline_retention": base_ret,
        "candidate_retention": cand_ret,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "auto_adopted_live": False,
    }
    (out / "recipe_run_report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result

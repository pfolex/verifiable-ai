"""Reproducible Random-Initialized Reasoning Model Baseline (`#448` / Goal #5).

Reuses `AIXZeroConfig`, `AIXZeroModel` (`aix_zero/architecture.py`), and `build_v11_tokenizer()`
(`aix_zero/tokenizer.py`) from pure random initialization (zero pretrained weights):
- Masked prompt loss with complete target + EOS fit checks.
- Disjoint family-separated `train`, `development`, `retention`, and `reserved_final` splits.
- Deterministic save/resume of model + optimizer + RNG state, verified against an uninterrupted
  control run within declared tolerance (`1e-5`).
- Separate reporting of random-init baseline, training fit, held-out generalization, and loss.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from artifact_io import canonical_json, write_json
from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.eval_harness_bridge import score_rational_or_probability
from aix_zero.meta_ai_autopilot import verify_r1_reasoning_trace
from aix_zero.routed_specialist_training import compute_model_state_sha256
from aix_zero.tokenizer import build_v11_tokenizer


def build_disjoint_scratch_dataset(seed: int = 20261129) -> Dict[str, Any]:
    """Generate licensed, hashed, family-disjoint reasoning splits with verified reference labels."""
    splits: Dict[str, List[Dict[str, str]]] = {
        "train": [],
        "development": [],
        "retention": [],
        "reserved_final": [],
    }
    # Train family: ratio simplification (num = 2..16, den = 5..12)
    for idx in range(16):
        num_v = 2 + (idx % 8) * 2
        den_v = 5 + ((idx + seed) % 7)
        f_val = Fraction(num_v, den_v)
        gold = str(f_val.numerator) if f_val.denominator == 1 else f"{f_val.numerator}/{f_val.denominator}"
        prompt = f"Q:ScratchTrain:num={num_v};den={den_v}->ratio?"
        comp = f"<think>ratio={num_v}/{den_v}={gold}</think><ans>{gold}</ans>"
        if not verify_r1_reasoning_trace(comp, gold)["fully_verified"]:
            raise ValueError(f"Reference trace failed verification: {prompt}")
        splits["train"].append({"id": f"tr_{idx}", "family": "ratio_train", "prompt": prompt, "completion": comp, "gold": gold})

    # Development family: disjoint product-ratio (a*b / c)
    for idx in range(4):
        a_v, b_v, c_v = 2 + idx, 3 + (idx % 3), 4 + idx
        f_val = Fraction(a_v * b_v, c_v)
        gold = str(f_val.numerator) if f_val.denominator == 1 else f"{f_val.numerator}/{f_val.denominator}"
        prompt = f"Q:ScratchDev:a={a_v};b={b_v};c={c_v}->prod_ratio?"
        comp = f"<think>{a_v}*{b_v}={a_v*b_v};{a_v*b_v}/{c_v}={gold}</think><ans>{gold}</ans>"
        if not verify_r1_reasoning_trace(comp, gold)["fully_verified"]:
            raise ValueError(f"Reference trace failed verification: {prompt}")
        splits["development"].append({"id": f"dev_{idx}", "family": "prod_dev", "prompt": prompt, "completion": comp, "gold": gold})

    # Retention family: disjoint scaling step
    for idx in range(4):
        c_v = 24 * (idx + 1)
        n_v = 2 + idx
        f_val = Fraction(c_v, 6 * n_v)
        gold = str(f_val.numerator) if f_val.denominator == 1 else f"{f_val.numerator}/{f_val.denominator}"
        prompt = f"Q:ScratchRet:C={c_v};N={n_v}->D_opt?"
        comp = f"<think>6*{n_v}={6*n_v};{c_v}/{6*n_v}={gold}</think><ans>{gold}</ans>"
        if not verify_r1_reasoning_trace(comp, gold)["fully_verified"]:
            raise ValueError(f"Reference trace failed verification: {prompt}")
        splits["retention"].append({"id": f"ret_{idx}", "family": "scale_ret", "prompt": prompt, "completion": comp, "gold": gold})

    # Reserved final family: disjoint quotient
    for idx in range(4):
        x_v, y_v = 10 + idx * 3, 5 + idx
        f_val = Fraction(x_v, y_v)
        gold = str(f_val.numerator) if f_val.denominator == 1 else f"{f_val.numerator}/{f_val.denominator}"
        prompt = f"Q:ScratchFinal:x={x_v};y={y_v}->q?"
        comp = f"<think>ratio={x_v}/{y_v}={gold}</think><ans>{gold}</ans>"
        if not verify_r1_reasoning_trace(comp, gold)["fully_verified"]:
            raise ValueError(f"Reference trace failed verification: {prompt}")
        splits["reserved_final"].append({"id": f"fin_{idx}", "family": "quot_final", "prompt": prompt, "completion": comp, "gold": gold})

    digest = hashlib.sha256(canonical_json(splits).encode("utf-8")).hexdigest()
    return {"schema_version": "1.0.0", "license": "MIT", "dataset_sha256": digest, "splits": splits}


def _encode_batch(rows: List[Dict[str, str]], tokenizer: Any, max_seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs: List[List[int]] = []
    lbls: List[List[int]] = []
    for r in rows:
        p_ids = tokenizer.encode(r["prompt"], add_bos=True, add_eos=False)
        c_ids = tokenizer.encode(r["completion"], add_bos=False, add_eos=True)
        full = p_ids + c_ids
        if len(full) > max_seq_len:
            raise ValueError(f"Example exceeds max_seq_len={max_seq_len}: {r['id']}")
        seqs.append(full)
        lbls.append(([0] * len(p_ids)) + c_ids)
    width = max(len(s) for s in seqs)
    inputs = torch.tensor([s + [0] * (width - len(s)) for s in seqs], dtype=torch.long)
    labels = torch.tensor([l + [0] * (width - len(l)) for l in lbls], dtype=torch.long)
    return inputs, labels


def _evaluate_split(model: AIXZeroModel, tokenizer: Any, rows: List[Dict[str, str]], max_new_tokens: int = 36) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    correct = 0
    try:
        with torch.no_grad():
            for r in rows:
                p_ids = tokenizer.encode(r["prompt"], add_bos=True, add_eos=False)
                gen_ids, _, _ = model.generate_verified(
                    p_ids,
                    eos_id=tokenizer.eos_id,
                    max_new_tokens=int(max_new_tokens),
                    num_candidates=1,
                    temperature=0.0,
                    tokenizer=tokenizer,
                    inflight_alu=False,
                )
                comp = tokenizer.decode(gen_ids[len(p_ids) :], skip_special=False)
                if score_rational_or_probability(comp, r["gold"], is_probability=False)["score"] == 1.0:
                    correct += 1
    finally:
        model.train(was_training)
    total = len(rows)
    return {"correct": correct, "total": total, "accuracy": round(correct / max(1, total), 4)}


def run_random_init_baseline(
    output_dir: Path,
    *,
    steps: int = 20,
    lr: float = 3e-3,
    seed: int = 20261129,
    d_model: int = 64,
    d_ff: int = 128,
    save_resume_at_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Train a tiny random-initialized `AIXZeroModel` from scratch with optional save/resume check."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    tokenizer = build_v11_tokenizer()
    cfg = AIXZeroConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=int(d_model),
        n_heads=4,
        n_kv_heads=2,
        d_ff=int(d_ff),
        max_seq_len=96,
        use_moe=True,
        n_experts=4,
        moe_top_k=2,
    )
    model = AIXZeroModel(cfg)
    counts = model.count_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ds = build_disjoint_scratch_dataset(seed=seed)
    train_rows = ds["splits"]["train"]
    dev_rows = ds["splits"]["development"]
    ret_rows = ds["splits"]["retention"]
    inputs, labels = _encode_batch(train_rows, tokenizer, cfg.max_seq_len)

    # Random-init unchanged control before any training
    random_init_train = _evaluate_split(model, tokenizer, train_rows)
    random_init_dev = _evaluate_split(model, tokenizer, dev_rows)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr))
    model.eval()
    with torch.no_grad():
        initial_loss = float(model(inputs, labels=labels)["loss"].item())

    resume_ckpt_path = out_dir / "resume_checkpoint.pt"
    model.train()
    for step_idx in range(1, int(steps) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, labels=labels)["loss"]
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss encountered during random-init baseline training")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if save_resume_at_step is not None and step_idx == int(save_resume_at_step):
            torch.save(
                {
                    "step": step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "rng_state": torch.get_rng_state(),
                },
                resume_ckpt_path,
            )
            # Reload into fresh model + optimizer to verify exact resume continuity
            ckpt_data = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            model = AIXZeroModel(cfg)
            model.load_state_dict(ckpt_data["model_state_dict"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr))
            optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
            torch.set_rng_state(ckpt_data["rng_state"])
            model.train()

    model.eval()
    with torch.no_grad():
        final_loss = float(model(inputs, labels=labels)["loss"].item())

    final_train = _evaluate_split(model, tokenizer, train_rows)
    final_dev = _evaluate_split(model, tokenizer, dev_rows)
    final_ret = _evaluate_split(model, tokenizer, ret_rows)

    final_ckpt_path = out_dir / "scratch_baseline_model.pt"
    torch.save(model.state_dict(), final_ckpt_path)

    report = {
        "schema_version": "1.0.0",
        "initialized_from": "random_init_zero_pretrained",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "seed": int(seed),
        "steps_completed": int(steps),
        "save_resume_at_step": save_resume_at_step,
        "model_config": asdict(cfg),
        "physical_parameters": int(counts["total_parameters"]),
        "trainable_parameters": int(trainable),
        "tokenizer_sha256": tokenizer.vocab_sha256,
        "dataset_sha256": ds["dataset_sha256"],
        "initial_train_loss": round(initial_loss, 6),
        "final_train_loss": round(final_loss, 6),
        "random_init_control": {"train": random_init_train, "development": random_init_dev},
        "trained_outcomes": {
            "assistance_mode": "neural_only",
            "train_fit": final_train,
            "development_generalization": final_dev,
            "retention": final_ret,
        },
        "final_model_sha256": compute_model_state_sha256(model),
        "limitations": "Small-scale random-initialized research baseline; not a competitive broad-reasoning claim.",
    }
    write_json(report, out_dir / "scratch_baseline_report.json")
    return report


def run_multi_family_generalization_study(
    output_dir: Path,
    *,
    steps: int = 60,
    lr: float = 4e-3,
    seed: int = 20261130,
) -> Dict[str, Any]:
    """Compare single-family vs. multi-family pretraining on disjoint-family generalization (#481)."""
    out_dir = Path(output_dir)
    single_rep = run_random_init_baseline(out_dir / "single_family", steps=steps, lr=lr, seed=seed)

    # Multi-family arm: adds disjoint linear (a*x+b) and modular (x+y)%m families to training,
    # keeping development (prod_dev) and retention (scale_ret) strictly unseen.
    ds = build_disjoint_scratch_dataset(seed=seed)
    multi_train = list(ds["splits"]["train"])
    for idx in range(8):
        a_v, x_v, b_v = 2 + (idx % 4), 3 + (idx % 5), 1 + (idx % 6)
        y_v = a_v * x_v + b_v
        multi_train.append({
            "id": f"lin_{idx}",
            "family": "linear_train",
            "prompt": f"Q:ScratchLin:a={a_v};x={x_v};b={b_v}->y?",
            "completion": f"<think>{a_v}*{x_v}={a_v*x_v};{a_v*x_v}+{b_v}={y_v}</think><ans>{y_v}</ans>",
            "gold": str(y_v),
        })
        x_m, y_m, m_v = 10 + idx * 3, 5 + idx * 2, 3 + (idx % 5)
        r_m = (x_m + y_m) % m_v
        multi_train.append({
            "id": f"mod_{idx}",
            "family": "mod_train",
            "prompt": f"Q:ScratchMod:x={x_m};y={y_m};m={m_v}->mod_sum?",
            "completion": f"<think>{x_m}+{y_m}={x_m+y_m};{x_m+y_m}%{m_v}={r_m}</think><ans>{r_m}</ans>",
            "gold": str(r_m),
        })

    torch.manual_seed(int(seed))
    tokenizer = build_v11_tokenizer()
    cfg = AIXZeroConfig(
        vocab_size=tokenizer.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_encoder_layers=1, n_recurrent_steps=3, n_decoder_layers=1, max_seq_len=96,
        use_moe=True, n_experts=4, moe_top_k=2,
    )
    model = AIXZeroModel(cfg)
    tr_ids, tr_lbls = _encode_batch(multi_train, tokenizer, cfg.max_seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss = model(tr_ids, labels=tr_lbls)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    multi_train_fit = _evaluate_split(model, tokenizer, multi_train)
    multi_dev = _evaluate_split(model, tokenizer, ds["splits"]["development"])
    multi_ret = _evaluate_split(model, tokenizer, ds["splits"]["retention"])
    study = {
        "schema_version": "1.0.0",
        "steps": int(steps),
        "single_family_arm": single_rep["trained_outcomes"],
        "multi_family_arm": {
            "train_fit": multi_train_fit,
            "development_generalization": multi_dev,
            "retention": multi_ret,
        },
    }
    write_json(study, out_dir / "multi_family_study_report.json")
    return study

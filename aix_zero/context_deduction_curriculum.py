"""Context-Grounded Deduction Curriculum & RAG-SFT Study (#532).

Trains and evaluates AIXZeroModel specifically on:
  1. Reading retrieved `[SME_SHARD_CONTEXT]` entries (with distractors)
  2. Applying deduction rules / arithmetic / Python specs
  3. Emitting `<think>...</think><ans>...</ans>` without relying on memorized facts.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from aix_zero.architecture import AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.scaled_pretraining import build_scaled_8m_cpu_config, build_scaled_100m_moe_config, build_scaled_30m_config


def build_context_deduction_rows(
    split: str,
    *,
    count: int = 80,
    seed: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Generate disjoint `train` or `heldout_eval` context-grounded deduction rows."""
    if split not in ("train", "heldout_eval"):
        raise ValueError(f"Unsupported split={split!r}")
    rng = random.Random(int(seed) if seed is not None else (42 if split == "train" else 9999))
    heldout_keys = ["zeta", "theta", "sigma", "lambda", "tau", "rho"]
    heldout_set = set(heldout_keys)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    rows: List[Dict[str, str]] = []
    for idx in range(int(count)):
        if split == "train":
            picked: List[str] = []
            while len(picked) < 3:
                cand = "".join(rng.choice(alphabet) for _ in range(rng.choice((4, 5))))
                if cand not in heldout_set and cand not in picked:
                    picked.append(cand)
            keys = picked
        else:
            keys = heldout_keys
        kind = idx % 4
        if kind == 0:
            # Direct lookup with distractors
            k1, k2, k3 = rng.sample(keys, 3)
            v1, v2, v3 = rng.randint(10, 99), rng.randint(10, 99), rng.randint(10, 99)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (SHARD_1): {k1}={v1}\n"
                f"- (SHARD_2): {k2}={v2}\n"
                f"- (SHARD_3): {k3}={v3}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Lookup: Value of {k2}?"
            comp = f"<think>{k2}={v2}</think><ans>{v2}</ans>"
            gold = str(v2)
        elif kind == 1:
            # Two-hop sum rule with distractor
            k1, k2, k3 = rng.sample(keys, 3)
            v1, v2, v3 = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 30)
            ans = v1 + v2
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (RULE): total={k1}+{k2}\n"
                f"- (DATA): {k1}={v1}; {k3}={v3}; {k2}={v2}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Deduce: Compute total?"
            comp = f"<think>{v1}+{v2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)
        elif kind == 2:
            # Conditional threshold routing
            k1 = rng.choice(keys)
            limit = rng.randint(20, 60)
            load = limit + rng.randint(1, 25) if (idx % 8 < 4) else max(1, limit - rng.randint(1, 15))
            ans = "SCALE_UP" if load > limit else "OK"
            op = ">" if load > limit else "<="
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (POLICY): if {k1}>limit then SCALE_UP else OK\n"
                f"- (METRICS): limit={limit}; {k1}={load}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Route: Decision for {k1}?"
            comp = f"<think>{load}{op}{limit}</think><ans>{ans}</ans>"
            gold = ans
        else:
            # Python function spec lookup + evaluation
            offset = rng.randint(1, 20)
            x_val = rng.randint(2, 25)
            ans = x_val + offset
            d_off = rng.randint(21, 40)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (PY_SPEC): def g(x): return x+{d_off}\n"
                f"- (PY_SPEC): def f(x): return x+{offset}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:PyEval: f({x_val})=?"
            comp = f"<think>{x_val}+{offset}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        rows.append({"prompt": prompt, "completion": comp, "gold": gold, "kind": f"kind_{kind}"})
    return rows


def _extract_ans(text: str) -> str:
    if "<ans>" in text and "</ans>" in text:
        return text.split("<ans>", 1)[1].split("</ans>", 1)[0].strip()
    return text.strip()


def evaluate_context_deduction(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, str]],
    *,
    max_new_tokens: int = 40,
    inflight_alu: bool = False,
) -> Dict[str, Any]:
    """Evaluate exact `<ans>` match on context-grounded deduction tasks."""
    model.eval()
    correct = 0
    format_ok = 0
    samples: List[Dict[str, Any]] = []
    with torch.no_grad():
        for row in rows:
            p_ids = tokenizer.encode(row["prompt"], add_bos=True, add_eos=False)
            if len(p_ids) >= model.config.max_seq_len:
                samples.append({"gold": row["gold"], "pred": "", "correct": False})
                continue
            gen_ids, _, _ = model.generate_verified(
                p_ids,
                eos_id=tokenizer.eos_id,
                max_new_tokens=int(max_new_tokens),
                temperature=0.0,
                tokenizer=tokenizer,
                inflight_alu=bool(inflight_alu),
                use_cache=True,
            )
            comp = tokenizer.decode(gen_ids[len(p_ids) :], skip_special=False)
            if "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp:
                format_ok += 1
            pred = _extract_ans(comp)
            ok = pred == str(row["gold"])
            if ok:
                correct += 1
            if len(samples) < 4:
                samples.append({"kind": row["kind"], "gold": row["gold"], "pred": pred, "raw": comp[:100], "correct": ok})
    total = len(rows)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / max(1, total), 4),
        "format_rate": round(format_ok / max(1, total), 4),
        "samples": samples,
    }


def run_context_deduction_study(
    *,
    output_dir: Path,
    tier: str = "8m",
    steps: int = 80,
    lr: float = 1e-3,
    batch_size: int = 8,
    train_count: int = 120,
    eval_count: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a single-digit BPE model on Context-Grounded Deduction and measure held-out accuracy (#532)."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    train_rows = build_context_deduction_rows("train", count=int(train_count), seed=int(seed))
    eval_rows = build_context_deduction_rows("heldout_eval", count=int(eval_count), seed=9999)

    tok = AIXSubwordTokenizer.train_from_texts(
        [r["prompt"] + " " + r["completion"] for r in train_rows],
        target_vocab_size=300,
        split_digits=True,
    )
    tok.save(out_dir / "bpe_tokenizer.json")

    tier_l = str(tier).lower()
    if tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=512)
    elif tier_l == "37m":
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=512)
    else:
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=512)

    model = AIXZeroModel(cfg)
    eval_before = evaluate_context_deduction(model, tok, eval_rows)

    encoded = []
    for r in train_rows:
        p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)
        c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)
        full = p_ids + c_ids
        if len(full) <= cfg.max_seq_len:
            encoded.append((full, [0] * len(p_ids) + c_ids))

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    n_ex = len(encoded)
    mb = max(1, min(int(batch_size), n_ex))
    model.train()
    losses: List[float] = []
    perm = torch.randperm(n_ex).tolist()
    cursor = 0
    total_steps = max(1, int(steps))
    warmup_steps = max(1, int(0.10 * total_steps))
    min_lr = float(lr) * 0.05
    for step_idx in range(total_steps):
        if step_idx < warmup_steps:
            cur_lr = float(lr) * float(step_idx + 1) / float(warmup_steps)
        else:
            progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cur_lr = min_lr + 0.5 * (float(lr) - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = []
        for _ in range(mb):
            if cursor >= n_ex:
                perm = torch.randperm(n_ex).tolist()
                cursor = 0
            batch.append(encoded[perm[cursor]])
            cursor += 1
        w = max(len(x) for x, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _ in batch], dtype=torch.long)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y in batch], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 6))

    eval_after = evaluate_context_deduction(model, tok, eval_rows)
    eval_after_alu = evaluate_context_deduction(model, tok, eval_rows, inflight_alu=True)

    from safetensors.torch import save_file
    ckpt_path = out_dir / "aix_zero_30m_pretrained.safetensors"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(
        state,
        str(ckpt_path),
        metadata={
            "tokenizer_vocab_size": str(tok.vocab_size),
            "max_seq_len": str(cfg.max_seq_len),
        },
    )

    return {
        "schema_version": "1.1.0",
        "checkpoint_path": str(ckpt_path),
        "tier": tier_l,
        "physical_parameters": model.count_parameters()["total_parameters"],
        "vocab_size": tok.vocab_size,
        "steps": int(steps),
        "train_count": len(encoded),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "eval_after_alu": eval_after_alu,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

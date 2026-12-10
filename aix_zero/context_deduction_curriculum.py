"""Context-Grounded Deduction Curriculum & RAG-SFT Study (#532).

Trains and evaluates AIXZeroModel specifically on:
  1. Reading retrieved `[SME_SHARD_CONTEXT]` entries (with distractors)
  2. Applying deduction rules / arithmetic / Python specs
  3. Emitting `<think>...</think><ans>...</ans>` without relying on memorized facts.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from aix_zero.architecture import AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.scaled_pretraining import (
    build_scaled_8m_cpu_config,
    build_scaled_100m_moe_config,
    build_scaled_30m_config,
    build_tiny_ci_config,
)


def build_context_deduction_rows(
    split: str,
    *,
    count: int = 80,
    seed: Optional[int] = None,
    distractor_shards: int = 0,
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
        kind = idx % 10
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
            load = limit + rng.randint(1, 25) if (idx % 12 < 6) else max(1, limit - rng.randint(1, 15))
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
        elif kind == 3:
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
        elif kind == 4:
            # Two-hop transitive lookup across shards with distractor (#536)
            k1, k2, k3 = rng.sample(keys, 3)
            v2, v3 = rng.randint(10, 99), rng.randint(10, 99)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (SHARD_1): {k1}->{k2}\n"
                f"- (SHARD_2): {k3}={v3}\n"
                f"- (SHARD_3): {k2}={v2}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Deduce: Follow {k1}?"
            comp = f"<think>{k1}->{k2}={v2}</think><ans>{v2}</ans>"
            gold = str(v2)
        elif kind == 5:
            # Missing-evidence abstain task (#536)
            k1, k2, k3 = rng.sample(keys, 3)
            v1, v2 = rng.randint(10, 99), rng.randint(10, 99)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (SHARD_1): {k1}={v1}\n"
                f"- (SHARD_2): {k2}={v2}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Lookup: Value of {k3}?"
            comp = "<think>not_in_context</think><ans>INSUFFICIENT_EVIDENCE</ans>"
            gold = "INSUFFICIENT_EVIDENCE"
        elif kind == 6:
            # Mini-grammar / syntax rule application (#543)
            k1, k2 = rng.sample(keys, 2)
            v1 = rng.randint(10, 99)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (SYNTAX): FMT(a,b) => [{k2}:a=b]\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Apply: FMT({k1},{v1})=?"
            comp = f"<think>FMT({k1},{v1})=[{k2}:{k1}={v1}]</think><ans>[{k2}:{k1}={v1}]</ans>"
            gold = f"[{k2}:{k1}={v1}]"
        elif kind == 7:
            # Multi-constraint boolean policy deduction (#552)
            k1, k2 = rng.sample(keys, 2)
            lim1, lim2 = rng.randint(20, 50), rng.randint(20, 50)
            v1 = lim1 + rng.randint(1, 15) if (idx % 2 == 0) else max(1, lim1 - rng.randint(1, 15))
            v2 = max(1, lim2 - rng.randint(1, 15)) if (idx % 3 != 0) else lim2 + rng.randint(1, 15)
            cond = (v1 > lim1) and (v2 <= lim2)
            ans = "ALERT" if cond else "OK"
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (POLICY): if {k1}>lim1 and {k2}<=lim2 then ALERT else OK\n"
                f"- (METRICS): lim1={lim1}; lim2={lim2}; {k1}={v1}; {k2}={v2}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Policy: Status?"
            comp = f"<think>{v1}>{lim1}&{v2}<={lim2}</think><ans>{ans}</ans>"
            gold = ans
        elif kind == 8:
            # Contradictory shard conflict detection (#553)
            k1, k2 = rng.sample(keys, 2)
            v1 = rng.randint(10, 50)
            v2 = v1 + rng.randint(1, 30)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (SHARD_1): {k1}={v1}\n"
                f"- (SHARD_2): {k1}={v2}\n"
                f"- (SHARD_3): {k2}={v1}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Lookup: Value of {k1}?"
            comp = f"<think>conflict:{v1}!={v2}</think><ans>CONFLICT</ans>"
            gold = "CONFLICT"
        else:
            # AST-verified Python helper synthesis (#559)
            k1 = rng.choice(keys)
            c1, c2 = rng.randint(1, 9), rng.randint(2, 5)
            expr = f"mul(inc({k1}))"
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (PY_LIB): def inc(x): return x+{c1}\n"
                f"- (PY_LIB): def mul(x): return x*{c2}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:PySynth: Apply inc then mul to {k1}?"
            comp = f"<think>compose=mul(inc({k1}))</think><ans>{expr}</ans>"
            gold = expr

        if int(distractor_shards) > 0:
            noise_lines = [
                f"- (NOISE_{d_i}): n_{d_i}_{rng.randint(100, 999)}={rng.randint(100, 999)}"
                for d_i in range(int(distractor_shards))
            ]
            prompt = prompt.replace("[/SME_SHARD_CONTEXT]", "\n".join(noise_lines) + "\n[/SME_SHARD_CONTEXT]")

        rows.append({"prompt": prompt, "completion": comp, "gold": gold, "kind": f"kind_{kind}"})
    return rows


def _extract_ans(text: str) -> str:
    if "<ans>" in text and "</ans>" in text:
        return text.split("<ans>", 1)[1].split("</ans>", 1)[0].strip()
    return text.strip()


@torch.inference_mode()
def evaluate_context_deduction(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, str]],
    *,
    max_new_tokens: int = 40,
    inflight_alu: bool = False,
    self_consistency_k: int = 1,
) -> Dict[str, Any]:
    """Evaluate exact `<ans>` match on context-grounded deduction tasks."""
    model.eval()
    correct = 0
    format_ok = 0
    per_kind_counts: Dict[str, int] = {}
    per_kind_correct: Dict[str, int] = {}
    samples: List[Dict[str, Any]] = []
    sc_fn = None
    if int(self_consistency_k) > 1:
        from aix_zero.reasoning_budget import generate_self_consistent
        sc_fn = generate_self_consistent
    with torch.no_grad():
        for row in rows:
            kind = str(row.get("kind", "unknown"))
            per_kind_counts[kind] = per_kind_counts.get(kind, 0) + 1
            p_ids = tokenizer.encode(row["prompt"], add_bos=True, add_eos=False)
            if len(p_ids) >= model.config.max_seq_len:
                samples.append({"gold": row["gold"], "pred": "", "correct": False})
                continue
            if sc_fn is not None:
                sc = sc_fn(
                    model,
                    tokenizer,
                    row["prompt"],
                    max_new_tokens=int(max_new_tokens),
                    n_samples=int(self_consistency_k),
                    inflight_alu=bool(inflight_alu),
                )
                comp = sc["completion"]
            else:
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
                per_kind_correct[kind] = per_kind_correct.get(kind, 0) + 1
            if len(samples) < 4:
                samples.append({"kind": kind, "gold": row["gold"], "pred": pred, "raw": comp[:100], "correct": ok})
    total = len(rows)
    per_kind = {
        k: {
            "correct": per_kind_correct.get(k, 0),
            "total": c,
            "accuracy": round(per_kind_correct.get(k, 0) / max(1, c), 4),
        }
        for k, c in sorted(per_kind_counts.items())
    }
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / max(1, total), 4),
        "format_rate": round(format_ok / max(1, total), 4),
        "per_kind": per_kind,
        "samples": samples,
    }


@torch.inference_mode()
def _sample_rollout(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    temperature: float,
    inflight_alu: bool = True,
) -> List[int]:
    """Sample one completion (with KV-cache + optional in-flight ALU) for RLVR."""
    from aix_zero.architecture import evaluate_inflight_subexpr

    if temperature <= 0.0:
        g_ids, _, _ = model.generate_verified(
            list(prompt_ids),
            eos_id=tokenizer.eos_id,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
            tokenizer=tokenizer,
            inflight_alu=inflight_alu,
            use_cache=True,
        )
        return g_ids

    device = next(model.parameters()).device
    seq = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    past_kv = None
    last_alu_result: Optional[str] = None
    trigger_ids = (
        {tid for tok_s, tid in tokenizer.token_to_id.items() if "=" in tok_s or ">" in tok_s}
        if inflight_alu
        else set()
    )
    steps_taken = 0
    while steps_taken < int(max_new_tokens) and seq.shape[1] < model.config.max_seq_len:
        step_in = seq if past_kv is None else seq[:, -1:]
        res, past_kv = model.forward_step_cached(step_in, past_key_values=past_kv)
        logits = res["logits"][:, -1, :] / float(temperature)
        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        next_tid = int(next_tok.item())
        seq = torch.cat([seq, next_tok], dim=1)
        steps_taken += 1
        if next_tid == tokenizer.eos_id:
            break
        if inflight_alu and next_tid in trigger_ids:
            decoded_so_far = tokenizer.decode(seq[0].tolist(), skip_special=False)
            for sp in ("<bos>", "<pad>", "<eos>"):
                decoded_so_far = decoded_so_far.replace(sp, "")
            if "<think>" in decoded_so_far and "</think>" not in decoded_so_far:
                if decoded_so_far.endswith("=") or decoded_so_far.endswith("->"):
                    alu_out = evaluate_inflight_subexpr(decoded_so_far, last_alu_result)
                    if alu_out is not None:
                        repaired_str, alu_val, is_final = alu_out
                        last_alu_result = alu_val
                        repaired_clean = repaired_str.replace("<bos>", "").replace("<pad>", "")
                        new_ids = tokenizer.encode(repaired_clean, add_bos=True, add_eos=is_final)
                        seq = torch.tensor([new_ids], dtype=torch.long, device=device)
                        past_kv = None
                        if is_final:
                            break
    return seq[0].tolist()


def run_context_deduction_rlvr(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    train_rows: Sequence[Dict[str, str]],
    *,
    rlvr_steps: int = 60,
    group_size: int = 4,
    lr: float = 2e-4,
    max_new_tokens: int = 32,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """GRPO-style RLVR refinement using exact-match + format rewards (#533)."""
    import torch.nn.functional as F

    if int(rlvr_steps) <= 0 or not train_rows:
        return {"rlvr_steps": 0, "updates": 0, "mean_reward": None}

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    # Stratified sampling across kind_0..kind_9 so rare classes (kind_5, kind_8) get equal RLVR turns (#590)
    by_kind: Dict[str, List[Dict[str, str]]] = {}
    for r in train_rows:
        by_kind.setdefault(str(r.get("kind", "unknown")), []).append(r)
    kind_keys = sorted(by_kind.keys())
    kind_cursors = {k: 0 for k in kind_keys}
    for k in kind_keys:
        perm_k = torch.randperm(len(by_kind[k])).tolist()
        by_kind[k] = [by_kind[k][i] for i in perm_k]
    rewards_log: List[float] = []
    updates = 0

    for step_i in range(int(rlvr_steps)):
        k_name = kind_keys[step_i % len(kind_keys)]
        bucket = by_kind[k_name]
        if kind_cursors[k_name] >= len(bucket):
            perm_k = torch.randperm(len(bucket)).tolist()
            by_kind[k_name] = [bucket[i] for i in perm_k]
            bucket = by_kind[k_name]
            kind_cursors[k_name] = 0
        row = bucket[kind_cursors[k_name]]
        kind_cursors[k_name] += 1
        p_ids = tokenizer.encode(row["prompt"], add_bos=True, add_eos=False)
        if len(p_ids) + int(max_new_tokens) >= model.config.max_seq_len:
            continue

        model.eval()
        rollouts: List[List[int]] = []
        rewards: List[float] = []
        with torch.no_grad():
            for g_idx in range(max(2, int(group_size))):
                g_ids = _sample_rollout(
                    model,
                    tokenizer,
                    p_ids,
                    max_new_tokens=int(max_new_tokens),
                    temperature=0.0 if g_idx == 0 else float(temperature),
                    inflight_alu=True,
                )
                comp = tokenizer.decode(g_ids[len(p_ids) :], skip_special=False)
                pred = _extract_ans(comp)
                gold_s = str(row["gold"])
                if pred == gold_s:
                    rew = 1.0
                elif "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp:
                    rew = 0.2
                    think_body = comp.split("<think>", 1)[1].split("</think>", 1)[0]
                    if "=" in think_body:
                        from aix_zero.architecture import evaluate_inflight_subexpr
                        lhs = think_body.split("=", 1)[0] + "="
                        rhs = think_body.split("=", 1)[1].strip()
                        alu_chk = evaluate_inflight_subexpr(f"<think>{lhs}", None)
                        if alu_chk is not None and str(alu_chk[1]) == rhs:
                            rew = 0.35
                else:
                    rew = 0.0
                rollouts.append(g_ids)
                rewards.append(rew)

        r_t = torch.tensor(rewards, dtype=torch.float32)
        rewards_log.append(float(r_t.mean().item()))
        if float(r_t.std(unbiased=False).item()) < 1e-6:
            continue

        adv = (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-6)
        w = max(len(x) for x in rollouts)
        xb = torch.tensor([x + [0] * (w - len(x)) for x in rollouts], dtype=torch.long)

        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(xb)["logits"]
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = xb[:, 1:]
        tok_lp = torch.gather(log_probs, -1, targets.unsqueeze(-1)).squeeze(-1)

        p_len = len(p_ids)
        mask = torch.zeros_like(tok_lp)
        for i, seq in enumerate(rollouts):
            end = min(len(seq) - 1, mask.shape[1])
            if end >= p_len - 1:
                mask[i, p_len - 1 : end] = 1.0
        seq_lp = (tok_lp * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        pg_loss = -(adv * seq_lp).mean()

        # Small gold SFT anchor to prevent format drift
        c_ids = tokenizer.encode(row["completion"], add_bos=False, add_eos=True)
        full = p_ids + c_ids
        if len(full) <= model.config.max_seq_len:
            sx = torch.tensor([full], dtype=torch.long)
            sy = torch.tensor([[0] * len(p_ids) + c_ids], dtype=torch.long)
            sft_loss = model(sx, labels=sy)["loss"]
            total_loss = pg_loss + 0.1 * sft_loss
        else:
            total_loss = pg_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        updates += 1

    return {
        "rlvr_steps": int(rlvr_steps),
        "updates": updates,
        "mean_reward": round(sum(rewards_log) / max(1, len(rewards_log)), 4) if rewards_log else None,
    }


def _build_run_manifest(seed: int, hyperparams: Dict[str, Any]) -> Dict[str, Any]:
    import os
    import platform
    import subprocess
    import sys

    git_sha = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0:
            git_sha = proc.stdout.strip()
    except Exception:
        pass

    return {
        "git_sha": git_sha,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "seed": int(seed),
        "hyperparameters": hyperparams,
    }


def run_context_deduction_study(
    *,
    output_dir: Path,
    tier: str = "8m",
    steps: int = 80,
    rlvr_steps: int = 0,
    lr: float = 1e-3,
    batch_size: int = 8,
    grad_accum_steps: int = 1,
    train_count: int = 120,
    eval_count: int = 24,
    seed: int = 42,
    resume: bool = False,
    curriculum_schedule: bool = False,
    use_int4_lora: bool = False,
    bucket_by_length: bool = True,
    activation_checkpointing: bool = False,
    max_seq_len: int = 512,
    distractor_shards: int = 0,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
    use_vocab_copy_head: bool = False,
    char_identifiers: bool = False,
    dispatch_mode: str = "sparse",
    recurrent_warmup: bool = False,
    num_workers: int = 1,
    hard_oversample: bool = False,
    pretrained_checkpoint: Optional[Path] = None,
    pretrained_tokenizer: Optional[Path] = None,
    device: str = "cpu",
    skip_eval_before: bool = False,
) -> Dict[str, Any]:
    """Train a single-digit BPE model on Context-Grounded Deduction and measure held-out accuracy (#532, #547, #550)."""
    from aix_zero.scaled_pretraining import select_training_device

    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))
    target_device = select_training_device(str(device))

    train_rows = build_context_deduction_rows("train", count=int(train_count), seed=int(seed), distractor_shards=int(distractor_shards))
    eval_rows = build_context_deduction_rows("heldout_eval", count=int(eval_count), seed=9999, distractor_shards=int(distractor_shards))

    tok_path = out_dir / "bpe_tokenizer.json"
    ckpt_path = out_dir / "aix_zero_30m_pretrained.safetensors"
    best_ckpt_path = out_dir / "aix_zero_best_eval.safetensors"
    opt_path = out_dir / "optimizer_state.pt"

    if pretrained_tokenizer is not None and Path(pretrained_tokenizer).exists():
        tok = AIXSubwordTokenizer.load(Path(pretrained_tokenizer))
        tok.save(tok_path)
    elif resume and tok_path.exists():
        tok = AIXSubwordTokenizer.load(tok_path)
    else:
        cache_tok = Path.home() / ".cache" / "aix_zero" / f"bpe_cd_tiny_300_{int(bool(char_identifiers))}.json"
        if str(tier).lower() == "tiny" and cache_tok.is_file():
            tok = AIXSubwordTokenizer.load(cache_tok)
            tok.save(tok_path)
        else:
            tok = AIXSubwordTokenizer.train_from_texts(
                [r["prompt"] + " " + r["completion"] for r in train_rows],
                target_vocab_size=300,
                split_digits=True,
                char_identifiers=bool(char_identifiers),
            )
            tok.save(tok_path)
            if str(tier).lower() == "tiny":
                try:
                    cache_tok.parent.mkdir(parents=True, exist_ok=True)
                    tok.save(cache_tok)
                except OSError:
                    pass

    tier_l = str(tier).lower()
    msl = max(64, int(max_seq_len))
    if tier_l == "tiny":
        cfg = build_tiny_ci_config(tok.vocab_size, max_seq_len=msl)
    elif tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=msl)
    elif tier_l == "37m":
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=msl)
    else:
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=msl)
    cfg.use_vocab_copy_head = bool(use_vocab_copy_head)

    model = AIXZeroModel(cfg)
    model.set_expert_dispatch(str(dispatch_mode))
    resumed_from = None
    if pretrained_checkpoint is not None and Path(pretrained_checkpoint).exists():
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(pretrained_checkpoint)), strict=False)
        resumed_from = str(pretrained_checkpoint)
    elif resume and ckpt_path.exists():
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(ckpt_path)), strict=False)
        resumed_from = str(ckpt_path)

    if target_device.type != "cpu" and not cfg.use_moe:
        model.to(target_device)
    else:
        target_device = torch.device("cpu")

    eval_before = (
        {"accuracy": 0.0, "correct": 0, "total": len(eval_rows), "skipped": True}
        if skip_eval_before
        else evaluate_context_deduction(model, tok, eval_rows)
    )

    int4_lora_rep = None
    if use_int4_lora:
        from aix_zero.int4_quantization import apply_int4_lora
        int4_lora_rep = apply_int4_lora(model, group_size=32, rank=8, alpha=16.0)

    tag_ids = set(
        tok.encode("<think></think><ans></ans>", add_bos=False, add_eos=True)
    )
    ans_open_id = tok.token_to_id.get("<ans>")
    ans_close_id = tok.token_to_id.get("</ans>")
    hard_kinds = {"kind_1", "kind_5", "kind_6", "kind_8", "kind_9"}
    encoded = []
    easy_encoded = []
    for r in train_rows:
        p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)
        c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)
        full = p_ids + c_ids
        if len(full) <= cfg.max_seq_len:
            c_w: List[float] = []
            in_ans = False
            for tid in c_ids:
                if tid == ans_open_id:
                    in_ans = True
                    c_w.append(1.0)
                elif tid == ans_close_id:
                    in_ans = False
                    c_w.append(1.0)
                elif tid in tag_ids:
                    c_w.append(1.0)
                elif in_ans:
                    c_w.append(float(ans_weight))
                else:
                    c_w.append(float(payload_weight))
            item = (full, [0] * len(p_ids) + c_ids, [0.0] * len(p_ids) + c_w)
            encoded.append(item)
            if hard_oversample and r["kind"] in hard_kinds:
                encoded.append(item)
            if r["kind"] in ("kind_0", "kind_1", "kind_2", "kind_3"):
                easy_encoded.append(item)
    if not easy_encoded:
        easy_encoded = list(encoded)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
    if resume and opt_path.exists():
        try:
            opt.load_state_dict(torch.load(str(opt_path), map_location="cpu", weights_only=True))
        except Exception:
            pass
    n_ex = len(encoded)
    mb = max(1, min(int(batch_size), n_ex))
    accum = max(1, int(grad_accum_steps))

    def _make_batches(pool: Sequence[Any]) -> List[List[Any]]:
        ordered = sorted(pool, key=lambda it: len(it[0])) if bucket_by_length else list(pool)
        chunks = [ordered[i : i + mb] for i in range(0, len(ordered), mb)]
        if chunks:
            order = torch.randperm(len(chunks)).tolist()
            chunks = [chunks[i] for i in order]
        return chunks

    model.train()
    losses: List[float] = []
    total_steps = max(1, int(steps))
    warmup_steps = max(1, int(0.10 * total_steps))
    min_lr = float(lr) * 0.05
    stage2_unlock_step = int(0.40 * total_steps) if curriculum_schedule else 0
    unlocked = not bool(curriculum_schedule)
    from aix_zero.data_parallel_trainer import (
        DataParallelCPUTrainer,
        compute_recurrent_warmup_steps,
    )

    full_batches = _make_batches(encoded)
    easy_batches = _make_batches(easy_encoded)
    b_idx = 0
    e_idx = 0
    use_dp = int(num_workers) > 1 and not activation_checkpointing and not use_int4_lora
    dp_trainer = (
        DataParallelCPUTrainer(
            model,
            cfg,
            dispatch_mode=str(dispatch_mode),
            num_workers=int(num_workers),
            threads_per_worker=2,
            lr=float(lr),
            weight_decay=0.01,
            grad_clip=1.0,
        )
        if use_dp
        else None
    )
    if dp_trainer is not None:
        dp_trainer.start()

    try:
        for step_idx in range(total_steps):
            if step_idx < warmup_steps:
                cur_lr = float(lr) * float(step_idx + 1) / float(warmup_steps)
            else:
                progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
                cur_lr = min_lr + 0.5 * (float(lr) - min_lr) * (1.0 + math.cos(math.pi * progress))

            if not unlocked and (step_idx >= stage2_unlock_step or (losses and losses[-1] < 1.0 and step_idx >= warmup_steps)):
                unlocked = True
                stage2_unlock_step = step_idx

            active_rec = compute_recurrent_warmup_steps(
                step_idx,
                total_steps,
                cfg.n_recurrent_steps,
                enabled=bool(recurrent_warmup),
            )

            micro_batches = []
            for _ in range(accum):
                if unlocked:
                    if b_idx >= len(full_batches):
                        full_batches = _make_batches(encoded)
                        b_idx = 0
                    batch = full_batches[b_idx]
                    b_idx += 1
                else:
                    if e_idx >= len(easy_batches):
                        easy_batches = _make_batches(easy_encoded)
                        e_idx = 0
                    batch = easy_batches[e_idx]
                    e_idx += 1
                w = max(len(x) for x, _, _ in batch)
                xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long, device=target_device)
                yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long, device=target_device)
                wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32, device=target_device)
                micro_batches.append((xb, yb, wb))

            if dp_trainer is not None:
                step_loss = dp_trainer.step(
                    micro_batches,
                    lr=cur_lr,
                    active_recurrent_steps=active_rec,
                )
            else:
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for xb, yb, wb in micro_batches:
                    if activation_checkpointing:
                        from aix_zero.training_efficiency import forward_with_activation_checkpointing
                        loss = forward_with_activation_checkpointing(model, xb, labels=yb)["loss"] / float(accum)
                    else:
                        loss = model(
                            xb,
                            labels=yb,
                            token_weights=wb,
                            active_recurrent_steps=active_rec,
                        )["loss"] / float(accum)
                    loss.backward()
                    step_loss += float(loss.detach().item())
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
            losses.append(round(step_loss, 6))
    finally:
        if dp_trainer is not None:
            dp_trainer.sync_to_model()
            dp_trainer.stop()

    rlvr_rep = run_context_deduction_rlvr(model, tok, train_rows, rlvr_steps=int(rlvr_steps))

    eval_after = evaluate_context_deduction(model, tok, eval_rows)
    eval_after_alu = evaluate_context_deduction(model, tok, eval_rows, inflight_alu=True)

    from safetensors.torch import save_file
    if use_int4_lora:
        import copy
        from aix_zero.int4_quantization import merge_int4_lora_to_linear
        save_model = copy.deepcopy(model)
        merge_int4_lora_to_linear(save_model)
        state = {k: v.detach().cpu().contiguous() for k, v in save_model.state_dict().items()}
    else:
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    meta = {
        "tokenizer_vocab_size": str(tok.vocab_size),
        "max_seq_len": str(cfg.max_seq_len),
    }
    save_file(state, str(ckpt_path), metadata=meta)
    torch.save(opt.state_dict(), str(opt_path))

    best_promoted = eval_after_alu["accuracy"] >= eval_before["accuracy"]
    if best_promoted or not best_ckpt_path.exists():
        save_file(state, str(best_ckpt_path), metadata=meta)

    return {
        "schema_version": "1.2.0",
        "run_manifest": _build_run_manifest(
            int(seed),
            {
                "tier": tier_l,
                "steps": int(steps),
                "rlvr_steps": int(rlvr_steps),
                "lr": float(lr),
                "batch_size": int(batch_size),
                "train_count": int(train_count),
                "eval_count": int(eval_count),
                "resume": bool(resume),
            },
        ),
        "checkpoint_path": str(ckpt_path),
        "best_eval_checkpoint_path": str(best_ckpt_path),
        "best_eval_promoted": best_promoted,
        "resumed_from": resumed_from,
        "curriculum_schedule": {"enabled": bool(curriculum_schedule), "stage2_unlock_step": stage2_unlock_step},
        "grad_accum_steps": accum,
        "bucket_by_length": bool(bucket_by_length),
        "activation_checkpointing": bool(activation_checkpointing),
        "int4_lora": int4_lora_rep,
        "tier": tier_l,
        "physical_parameters": model.count_parameters()["total_parameters"],
        "vocab_size": tok.vocab_size,
        "steps": int(steps),
        "rlvr": rlvr_rep,
        "train_count": len(encoded),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "eval_after_alu": eval_after_alu,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def run_multiseed_deduction_eval(
    *,
    output_dir: Path,
    seeds: Sequence[int] = (42, 7),
    tier: str = "8m",
    steps: int = 80,
    lr: float = 2e-3,
    batch_size: int = 16,
    train_count: int = 120,
    eval_count: int = 50,
    curriculum_schedule: bool = True,
) -> Dict[str, Any]:
    """Run multi-seed deduction-study and aggregate mean/min/max held-out accuracy (#576)."""
    reports: List[Dict[str, Any]] = []
    for s in seeds:
        rep = run_context_deduction_study(
            output_dir=Path(output_dir) / f"seed_{int(s)}",
            tier=tier,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            train_count=train_count,
            eval_count=eval_count,
            seed=int(s),
            curriculum_schedule=curriculum_schedule,
        )
        reports.append(rep)
    accs = [float(r["eval_after"]["accuracy"]) for r in reports]
    accs_alu = [float(r["eval_after_alu"]["accuracy"]) for r in reports]
    return {
        "seeds": [int(s) for s in seeds],
        "tier": tier,
        "eval_count": int(eval_count),
        "mean_accuracy": round(sum(accs) / max(1, len(accs)), 4),
        "min_accuracy": round(min(accs), 4) if accs else 0.0,
        "max_accuracy": round(max(accs), 4) if accs else 0.0,
        "mean_accuracy_alu": round(sum(accs_alu) / max(1, len(accs_alu)), 4),
        "runs": reports,
    }

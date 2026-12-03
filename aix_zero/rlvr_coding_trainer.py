"""Outcome-Verified RLVR / GRPO Policy Gradient Trainer for Python Coding.

Rewards completions strictly on verifiable outcomes:
  - +0.25 if `ast.parse` succeeds
  - +0.75 (total 1.0) if isolated subprocess `test_list` assertions pass
and updates `AIXZeroModel` via group-relative advantage (GRPO-style) + optional CE anchor.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
import torch
import torch.nn.functional as F

from aix_zero.verified_distillation import verify_python_snippet


def compute_python_outcome_reward(
    completion: str,
    test_list: Sequence[str],
    *,
    timeout_sec: float = 3.0,
) -> Dict[str, Any]:
    """Score generated Python code with shaped AST + unit-test outcome reward in [0.0, 1.0]."""
    ver = verify_python_snippet(completion, test_list, timeout_sec=timeout_sec)
    if ver["tests_passed"]:
        reward = 1.0
    elif ver["ast_valid"]:
        reward = 0.25
    else:
        reward = 0.0
    return {
        "reward": float(reward),
        "ast_valid": bool(ver["ast_valid"]),
        "tests_passed": bool(ver["tests_passed"]),
        "reason": str(ver["reason"]),
    }


def _sample_completion_ids(
    model,
    prompt_ids: List[int],
    eos_id: int,
    *,
    max_new_tokens: int,
    temperature: float,
) -> List[int]:
    device = next(model.parameters()).device
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    past_kv = None
    gen_ids: List[int] = []
    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            if seq.shape[1] >= model.config.max_seq_len:
                break
            step_in = seq if past_kv is None else seq[:, -1:]
            res, past_kv = model.forward_step_cached(step_in, past_key_values=past_kv)
            logits = res["logits"][0, -1, :]
            if temperature <= 0.0:
                tok = int(logits.argmax().item())
            else:
                probs = F.softmax(logits / float(temperature), dim=-1)
                tok = int(torch.multinomial(probs, num_samples=1).item())
            gen_ids.append(tok)
            seq = torch.cat([seq, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)
            if tok == eos_id:
                break
    return gen_ids


def sft_warmup_python(
    model,
    tokenizer,
    examples: Sequence[Dict[str, str]],
    *,
    steps: int = 20,
    lr: float = 1e-3,
    batch_size: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run mini-batch supervised warm-start on valid Python `(prompt, completion)` pairs before RLVR."""
    if not examples or int(steps) <= 0:
        return {"sft_steps": 0, "examples_used": 0, "pre_loss": None, "post_loss": None}
    torch.manual_seed(int(seed))
    device = next(model.parameters()).device
    encoded = []
    for ex in examples:
        p_ids = tokenizer.encode(str(ex["prompt"]), add_bos=True, add_eos=False)
        c_ids = tokenizer.encode(str(ex["completion"]), add_bos=False, add_eos=True)
        full = p_ids + c_ids
        if len(full) <= model.config.max_seq_len:
            encoded.append((full, [0] * len(p_ids) + c_ids))
    if not encoded:
        return {"sft_steps": 0, "examples_used": 0, "pre_loss": None, "post_loss": None}

    eval_slice = encoded[: min(16, len(encoded))]
    ew = max(len(x) for x, _ in eval_slice)
    ex_x = torch.tensor([x + [0] * (ew - len(x)) for x, _ in eval_slice], dtype=torch.long, device=device)
    ex_y = torch.tensor([y + [0] * (ew - len(y)) for _, y in eval_slice], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        pre_loss = round(float(model(ex_x, labels=ex_y)["loss"].item()), 6)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    n_ex = len(encoded)
    mb = max(1, min(int(batch_size), n_ex))
    model.train()
    for step_idx in range(int(steps)):
        start_i = (step_idx * mb) % n_ex
        batch = [encoded[(start_i + j) % n_ex] for j in range(mb)]
        bw = max(len(x) for x, _ in batch)
        xb = torch.tensor([x + [0] * (bw - len(x)) for x, _ in batch], dtype=torch.long, device=device)
        yb = torch.tensor([y + [0] * (bw - len(y)) for _, y in batch], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        post_loss = round(float(model(ex_x, labels=ex_y)["loss"].item()), 6)
    return {"sft_steps": int(steps), "examples_used": n_ex, "pre_loss": pre_loss, "post_loss": post_loss}


def run_rlvr_python_steps(
    model,
    tokenizer,
    tasks: Sequence[Dict[str, Any]],
    *,
    steps: int = 2,
    lr: float = 5e-4,
    group_size: int = 2,
    temperature: float = 0.7,
    max_new_tokens: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run GRPO-style outcome-verified RLVR updates over Python coding tasks."""
    if not tasks or int(steps) < 1 or int(group_size) < 1:
        raise ValueError("tasks must be non-empty and steps/group_size >= 1")

    torch.manual_seed(int(seed))
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))

    all_rewards: List[float] = []
    ast_hits = 0
    pass_hits = 0
    total_rollouts = 0
    losses: List[float] = []

    for step_idx in range(int(steps)):
        task = tasks[step_idx % len(tasks)]
        prompt = str(task["prompt"])
        tests = list(task.get("test_list", []))
        p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(p_ids) >= model.config.max_seq_len - 2:
            continue

        model.eval()
        rollouts: List[tuple[List[int], float]] = []
        for _ in range(int(group_size)):
            comp_ids = _sample_completion_ids(
                model,
                p_ids,
                tokenizer.eos_id,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
            )
            comp_str = tokenizer.decode(comp_ids, skip_special=True)
            scored = compute_python_outcome_reward(comp_str, tests)
            r = float(scored["reward"])
            all_rewards.append(r)
            total_rollouts += 1
            if scored["ast_valid"]:
                ast_hits += 1
            if scored["tests_passed"]:
                pass_hits += 1
            if comp_ids:
                rollouts.append((comp_ids, r))

        if not rollouts:
            continue
        rewards_t = torch.tensor([r for _, r in rollouts], dtype=torch.float32)
        mean_r = rewards_t.mean()
        std_r = rewards_t.std(unbiased=False)
        advantages = [(r - float(mean_r.item())) / (float(std_r.item()) + 1e-6) for _, r in rollouts]
        # If all rollouts in the group had identical non-zero reward, encourage them mildly
        if all(abs(a) < 1e-6 for a in advantages) and float(mean_r.item()) > 0.0:
            advantages = [float(mean_r.item()) for _ in rollouts]

        model.train()
        opt.zero_grad(set_to_none=True)
        total_pg_loss = torch.tensor(0.0, device=device)
        active = 0
        for (comp_ids, _), adv in zip(rollouts, advantages):
            if abs(adv) < 1e-8:
                continue
            full_ids = (p_ids + comp_ids)[: model.config.max_seq_len]
            if len(full_ids) <= len(p_ids):
                continue
            x = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(x)["logits"][0]
            p_len = len(p_ids)
            shift_logits = logits[p_len - 1 : len(full_ids) - 1]
            target_ids = torch.tensor(full_ids[p_len:], dtype=torch.long, device=device)
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1).mean()
            total_pg_loss = total_pg_loss - float(adv) * tok_lp
            active += 1

        if active > 0:
            pg_loss = total_pg_loss / float(active)
            pg_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(round(float(pg_loss.detach().item()), 6))

    model.eval()
    return {
        "steps_completed": int(steps),
        "total_rollouts": total_rollouts,
        "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "ast_valid_rate": round(ast_hits / max(1, total_rollouts), 4),
        "pass_rate": round(pass_hits / max(1, total_rollouts), 4),
        "pg_losses": losses,
    }


def evaluate_python_tasks_greedy(
    model,
    tokenizer,
    tasks: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """Greedily evaluate `model` on Python tasks with `ast.parse` + unit-test verification."""
    model.eval()
    ast_valid = 0
    passed = 0
    total = 0
    for task in tasks:
        p_ids = tokenizer.encode(str(task["prompt"]), add_bos=True, add_eos=False)
        if len(p_ids) >= model.config.max_seq_len:
            total += 1
            continue
        comp_ids = _sample_completion_ids(
            model, p_ids, tokenizer.eos_id, max_new_tokens=int(max_new_tokens), temperature=0.0
        )
        comp_str = tokenizer.decode(comp_ids, skip_special=True)
        scored = compute_python_outcome_reward(comp_str, list(task.get("test_list", [])))
        total += 1
        if scored["ast_valid"]:
            ast_valid += 1
        if scored["tests_passed"]:
            passed += 1
    return {
        "total": total,
        "ast_valid": ast_valid,
        "passed": passed,
        "ast_valid_rate": round(ast_valid / max(1, total), 4),
        "pass_rate": round(passed / max(1, total), 4),
    }

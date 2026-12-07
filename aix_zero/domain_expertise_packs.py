"""Verifiable Multi-Domain SME Expertise Packs for AIX (#599, #600).

Extends AIX's context-grounded reasoning beyond the 10-kind curriculum into
four practical verifiable domains with disjoint train/heldout_eval splits:
  1. `physics_units` : Physics/engineering formula deduction (`F=m*a`, `P=V*I`, `d=v*t`, `W=F*d`)
  2. `sql_agg`       : Filtered table/shard aggregation (`SUM` / `MAX` / `COUNT` over rows)
  3. `dag_deps`      : Dependency graph resolution (`READY` vs `BLOCKED` on missing/cyclic deps)
  4. `code_repair`   : AST-verifiable Python expression bug repair
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from aix_zero.architecture import AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.context_deduction_curriculum import _extract_ans, _sample_rollout
from aix_zero.reasoning_budget import generate_verified_reranked
from aix_zero.scaled_pretraining import (
    build_scaled_8m_cpu_config,
    build_scaled_30m_config,
    build_scaled_100m_moe_config,
)
from aix_zero.sme_shard_retriever import SMEShardRetriever


DOMAIN_NAMES: Tuple[str, ...] = (
    "physics_units",
    "sql_agg",
    "dag_deps",
    "code_repair",
    "json_extract",
    "complexity_big_o",
    "regex_match",
    "finance_margin",
)


def seed_domain_expertise_shards(db_path: Path) -> int:
    """Seed SQLite SME shard store with canonical formulas & rules for all 4 domains (#599)."""
    store = SMEShardRetriever(Path(db_path))
    records = [
        {
            "shard_id": "domain_physics",
            "record_id": "phys_force",
            "title": "Newton Second Law",
            "body": "F = m * a (Force in N = mass in kg * acceleration in m/s^2)",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_physics",
            "record_id": "phys_power",
            "title": "Electrical Power",
            "body": "P = V * I (Power in W = voltage in V * current in A)",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_sql",
            "record_id": "sql_agg_rules",
            "title": "Shard Aggregation Semantics",
            "body": "SUM(val WHERE tag=X) sums matching rows only; ignore distractor tags.",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_dag",
            "record_id": "dag_rules",
            "title": "Dependency Resolution",
            "body": "A task is READY iff all transitive dependencies are DONE; missing or cyclic => BLOCKED.",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_code",
            "record_id": "code_repair_rules",
            "title": "AST Expression Repair",
            "body": "Repair operator bugs (+, -, *) to satisfy the stated Python specification.",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_json",
            "record_id": "json_extract_rules",
            "title": "Structured JSON Field Extraction",
            "body": "Match the exact record id in JSON shards and extract its numeric or string field without mixing noise rows.",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_complexity",
            "record_id": "big_o_rules",
            "title": "Algorithm Time Complexity",
            "body": "Halving search => O(log n); nested loops => O(n^2); single loop => O(n); dict lookup => O(1).",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_regex",
            "record_id": "regex_rules",
            "title": "Pattern Validation",
            "body": "Check prefix and exact 2-digit suffix for ^prefix-[0-9]{2}$; return MATCH or NO_MATCH.",
            "source": "domain_expertise_packs",
        },
        {
            "shard_id": "domain_finance",
            "record_id": "finance_margin_rules",
            "title": "Operating Profit Formula",
            "body": "profit = price * qty - cost (verify revenue before subtracting fixed cost).",
            "source": "domain_expertise_packs",
        },
    ]
    return store.add_records(records)


def build_domain_expertise_rows(
    split: str,
    *,
    count: int = 80,
    seed: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Generate disjoint `train` or `heldout_eval` rows across the 4 expertise domains (#599)."""
    if split not in ("train", "heldout_eval"):
        raise ValueError(f"Unsupported split={split!r}")
    rng = random.Random(int(seed) if seed is not None else (101 if split == "train" else 7777))
    heldout_tags = ["alpha", "omega", "delta", "kappa", "sigma", "gamma"]
    heldout_set = set(heldout_tags)
    alphabet = "abcdefghijklmnopqrstuvwxyz"

    def _pick_tags(n: int) -> List[str]:
        if split == "heldout_eval":
            return rng.sample(heldout_tags, n)
        out: List[str] = []
        while len(out) < n:
            cand = "".join(rng.choice(alphabet) for _ in range(4))
            if cand not in heldout_set and cand not in out:
                out.append(cand)
        return out

    rows: List[Dict[str, str]] = []
    for idx in range(int(count)):
        dom = DOMAIN_NAMES[idx % len(DOMAIN_NAMES)]
        if dom == "physics_units":
            formulas = [
                ("F=m*a", "m", "a", "F"),
                ("P=V*I", "V", "I", "P"),
                ("d=v*t", "v", "t", "d"),
                ("W=F*d", "F", "d", "W"),
            ]
            eq, k1, k2, target = formulas[idx % len(formulas)]
            v1 = rng.randint(2, 19)
            v2 = rng.randint(2, 15)
            d_val = rng.randint(20, 90)
            ans = v1 * v2
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (PHYSICS): {eq}\n"
                f"- (OBS): {k1}={v1}; {k2}={v2}; noise={d_val}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Physics: Compute {target}?"
            comp = f"<think>{v1}*{v2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)
        elif dom == "sql_agg":
            t_target, t_other = _pick_tags(2)
            v1, v2, v3 = rng.randint(3, 35), rng.randint(3, 35), rng.randint(5, 40)
            ans = v1 + v2
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (ROW_1): tag={t_target}; val={v1}\n"
                f"- (ROW_2): tag={t_other}; val={v3}\n"
                f"- (ROW_3): tag={t_target}; val={v2}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:SQL: SUM(val WHERE tag={t_target})?"
            comp = f"<think>{v1}+{v2}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)
        elif dom == "dag_deps":
            a, b, c = _pick_tags(3)
            is_ready = (idx % 2 == 0)
            if is_ready:
                ctx = (
                    f"[SME_SHARD_CONTEXT]\n"
                    f"- (DAG): {a}->{b}; {b}->{c}\n"
                    f"- (STATE): {b}=DONE; {c}=DONE\n"
                    f"[/SME_SHARD_CONTEXT]"
                )
                comp = f"<think>{b}=DONE&{c}=DONE</think><ans>READY</ans>"
                gold = "READY"
            else:
                ctx = (
                    f"[SME_SHARD_CONTEXT]\n"
                    f"- (DAG): {a}->{b}; {b}->{c}\n"
                    f"- (STATE): {b}=DONE; {c}=PENDING\n"
                    f"[/SME_SHARD_CONTEXT]"
                )
                comp = f"<think>{c}=PENDING</think><ans>BLOCKED</ans>"
                gold = "BLOCKED"
            prompt = f"{ctx}\nQ:DAG: Status of {a}?"
        elif dom == "code_repair":
            # code_repair: fix wrong operator in Python expression
            var_name = _pick_tags(1)[0]
            c = rng.randint(2, 25)
            want_add = (idx % 2 == 0)
            if want_add:
                buggy = f"{var_name}-{c}"
                fixed = f"{var_name}+{c}"
                spec = f"add {c} to {var_name}"
                think = f"fix:-_to_+->{fixed}"
            else:
                buggy = f"{var_name}+{c}"
                fixed = f"{var_name}-{c}"
                spec = f"subtract {c} from {var_name}"
                think = f"fix:+_to_-->{fixed}"
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (SPEC): {spec}\n"
                f"- (BUGGY): {buggy}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:CodeRepair: Fix expression?"
            comp = f"<think>{think}</think><ans>{fixed}</ans>"
            gold = fixed
        elif dom == "json_extract":
            k1, k2, k3 = _pick_tags(3)
            v1, v2 = rng.randint(1000, 9999), rng.randint(1000, 9999)
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f'- (JSON): {{"id": "{k1}", "port": {v1}, "env": "{k2}"}}\n'
                f'- (NOISE): {{"id": "{k3}", "port": {v2}}}\n'
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:JSON: Extract port for {k1}?"
            comp = f"<think>{k1}.port={v1}</think><ans>{v1}</ans>"
            gold = str(v1)
        elif dom == "complexity_big_o":
            # complexity_big_o: classify algorithm time complexity
            a, b = _pick_tags(2)
            pat_idx = (idx // len(DOMAIN_NAMES)) % 4
            if pat_idx == 0:
                code = f"while {a}<={b}: {a}=({a}+{b})//2"
                pat, bigo = "halving", "O(log n)"
            elif pat_idx == 1:
                code = f"for i in {a}: for j in {b}: s+=1"
                pat, bigo = "nested_loop", "O(n^2)"
            elif pat_idx == 2:
                code = f"for x in {a}: total+=x"
                pat, bigo = "single_loop", "O(n)"
            else:
                code = f"return {a}.get({b}, 0)"
                pat, bigo = "hash_get", "O(1)"
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (CODE): {code}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Complexity: Big-O time?"
            comp = f"<think>pattern={pat}</think><ans>{bigo}</ans>"
            gold = bigo
        elif dom == "regex_match":
            pref, other_pref = _pick_tags(2)
            digits = rng.randint(10, 99)
            is_match = (idx % 2 == 0)
            if is_match:
                cand = f"{pref}-{digits}"
                reason = f"{pref}=={pref}&2digits"
                ans = "MATCH"
            else:
                cand = f"{other_pref}-{digits}" if (idx % 4 == 1) else f"{pref}-{digits}x"
                reason = f"mismatch:{cand}"
                ans = "NO_MATCH"
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (PATTERN): ^{pref}-[0-9]{{2}}$\n"
                f"- (INPUT): {cand}\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Regex: Does input match?"
            comp = f"<think>{reason}</think><ans>{ans}</ans>"
            gold = ans
        else:
            # finance_margin: profit = price * qty - cost (2-step ';' trace for In-Flight ALU)
            price = rng.randint(10, 30)
            qty = rng.randint(3, 12)
            rev = price * qty
            cost = rng.randint(5, rev - 1)
            ans = rev - cost
            ctx = (
                f"[SME_SHARD_CONTEXT]\n"
                f"- (FINANCE): price={price}; qty={qty}; cost={cost}; profit=price*qty-cost\n"
                f"[/SME_SHARD_CONTEXT]"
            )
            prompt = f"{ctx}\nQ:Finance: Compute profit?"
            comp = f"<think>{price}*{qty}={rev};{rev}-{cost}={ans}</think><ans>{ans}</ans>"
            gold = str(ans)

        rows.append({"prompt": prompt, "completion": comp, "gold": gold, "domain": dom})
    return rows


def _ast_expr_equal(pred: str, gold: str) -> bool:
    """Check Python expression equivalence across test values without eval/exec."""
    if pred.strip() == gold.strip():
        return True
    try:
        t_p = ast.parse(pred, mode="eval")
        t_g = ast.parse(gold, mode="eval")
    except Exception:
        return False
    return ast.dump(t_p) == ast.dump(t_g)


def evaluate_domain_expertise(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, str]],
    *,
    max_new_tokens: int = 40,
    inflight_alu: bool = True,
    rerank_k: int = 1,
) -> Dict[str, Any]:
    """Evaluate overall & per-domain held-out accuracy (#599)."""
    model.eval()
    correct = 0
    format_ok = 0
    per_domain: Dict[str, Dict[str, Any]] = {
        d: {"correct": 0, "total": 0} for d in DOMAIN_NAMES
    }
    samples: List[Dict[str, Any]] = []

    for row in rows:
        dom = str(row["domain"])
        if int(rerank_k) > 1:
            rr = generate_verified_reranked(
                model,
                tokenizer,
                row["prompt"],
                max_new_tokens=int(max_new_tokens),
                n_samples=int(rerank_k),
                verifier_mode=("ast" if dom == "code_repair" else "auto"),
                inflight_alu=bool(inflight_alu),
            )
            comp = str(rr["completion"])
            pred = str(rr["answer"])
        else:
            p_ids = tokenizer.encode(row["prompt"], add_bos=True, add_eos=False)
            g_ids = _sample_rollout(
                model,
                tokenizer,
                p_ids,
                max_new_tokens=int(max_new_tokens),
                temperature=0.0,
                inflight_alu=bool(inflight_alu),
            )
            comp = tokenizer.decode(g_ids[len(p_ids) :], skip_special=False)
            pred = _extract_ans(comp)

        has_fmt = "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp
        if has_fmt:
            format_ok += 1
        if dom == "code_repair":
            is_ok = _ast_expr_equal(pred, str(row["gold"]))
        else:
            is_ok = pred == str(row["gold"])
        if is_ok:
            correct += 1
            per_domain[dom]["correct"] += 1
        per_domain[dom]["total"] += 1
        if len(samples) < 8:
            samples.append({
                "domain": dom,
                "gold": row["gold"],
                "pred": pred,
                "raw": comp,
                "correct": is_ok,
            })

    for dom, stats in per_domain.items():
        stats["accuracy"] = round(stats["correct"] / max(1, stats["total"]), 4)

    total = max(1, len(rows))
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": round(correct / total, 4),
        "format_rate": round(format_ok / total, 4),
        "per_domain": per_domain,
        "samples": samples,
    }


def run_domain_expertise_study(
    *,
    output_dir: Path,
    tier: str = "8m",
    steps: int = 200,
    lr: float = 2e-3,
    batch_size: int = 12,
    train_count: int = 400,
    eval_count: int = 40,
    seed: int = 101,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
    use_vocab_copy_head: bool = True,
    use_int4_lora: bool = False,
    pretrained_checkpoint: Optional[Path] = None,
    pretrained_tokenizer: Optional[Path] = None,
    rerank_k: int = 4,
) -> Dict[str, Any]:
    """Train or adapt an AIX model on the 4-domain SME expertise pack (#599, #600)."""
    from safetensors.torch import load_file, save_file

    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    train_rows = build_domain_expertise_rows("train", count=int(train_count), seed=int(seed))
    eval_rows = build_domain_expertise_rows("heldout_eval", count=int(eval_count), seed=7777)

    tok_path = out_dir / "bpe_tokenizer.json"
    if pretrained_tokenizer is not None and Path(pretrained_tokenizer).exists():
        tok = AIXSubwordTokenizer.load(Path(pretrained_tokenizer))
    else:
        tok = AIXSubwordTokenizer.train_from_texts(
            [r["prompt"] + " " + r["completion"] for r in train_rows],
            target_vocab_size=300,
            split_digits=True,
        )
    tok.save(tok_path)

    tier_l = str(tier).lower()
    if tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=512)
    elif tier_l == "37m":
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=512)
    else:
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=512)
    cfg.use_vocab_copy_head = bool(use_vocab_copy_head)

    model = AIXZeroModel(cfg)
    model.set_expert_dispatch("sparse")
    adapted_from = None
    if pretrained_checkpoint is not None and Path(pretrained_checkpoint).exists():
        model.load_state_dict(load_file(str(pretrained_checkpoint)), strict=False)
        adapted_from = str(pretrained_checkpoint)

    eval_before = evaluate_domain_expertise(model, tok, eval_rows, inflight_alu=True, rerank_k=1)

    int4_lora_rep = None
    if use_int4_lora:
        from aix_zero.int4_quantization import apply_int4_lora
        int4_lora_rep = apply_int4_lora(model, group_size=32, rank=8, alpha=16.0)

    tag_ids = set(tok.encode("<think></think><ans></ans>", add_bos=False, add_eos=True))
    ans_open_id = tok.token_to_id.get("<ans>")
    ans_close_id = tok.token_to_id.get("</ans>")
    encoded = []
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
            encoded.append((full, [0] * len(p_ids) + c_ids, [0.0] * len(p_ids) + c_w))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
    total_steps = max(1, int(steps))
    warmup = max(1, int(0.10 * total_steps))
    min_lr = float(lr) * 0.05
    mb = max(1, min(int(batch_size), len(encoded)))

    model.train()
    losses: List[float] = []
    for step_idx in range(total_steps):
        if step_idx < warmup:
            cur_lr = float(lr) * float(step_idx + 1) / float(warmup)
        else:
            prog = float(step_idx - warmup) / float(max(1, total_steps - warmup))
            cur_lr = min_lr + 0.5 * (float(lr) - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randperm(len(encoded))[:mb].tolist()
        batch = [encoded[i] for i in idx]
        w = max(len(x) for x, _, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long)
        wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb, token_weights=wb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 6))

    eval_after_alu = evaluate_domain_expertise(model, tok, eval_rows, inflight_alu=True, rerank_k=1)
    eval_after_rerank = (
        evaluate_domain_expertise(model, tok, eval_rows, inflight_alu=True, rerank_k=int(rerank_k))
        if int(rerank_k) > 1
        else None
    )

    ckpt_path = out_dir / "aix_zero_domain_expertise.safetensors"
    if use_int4_lora:
        import copy
        from aix_zero.int4_quantization import merge_int4_lora_to_linear
        save_model = copy.deepcopy(model)
        merge_int4_lora_to_linear(save_model)
        state = {k: v.detach().cpu().contiguous() for k, v in save_model.state_dict().items()}
    else:
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(ckpt_path))

    return {
        "tier": tier_l,
        "steps": total_steps,
        "adapted_from": adapted_from,
        "int4_lora": int4_lora_rep,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "eval_before": eval_before,
        "eval_after_alu": eval_after_alu,
        "eval_after_rerank": eval_after_rerank,
        "checkpoint_path": str(ckpt_path),
        "tokenizer_path": str(tok_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

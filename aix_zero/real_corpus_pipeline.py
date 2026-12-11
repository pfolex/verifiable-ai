"""Real Hugging Face corpus ingestion, decontamination, 8k BPE upgrade, SME knowledge population, and 37m/100m_moe benchmark evaluation."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from aix_zero.architecture import AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.expertise_atlas import _extract_ans, verify_python_code_execution
from aix_zero.scaled_pretraining import build_scaled_30m_config, build_scaled_100m_moe_config
from aix_zero.sme_shard_retriever import SMEShardRetriever

_RE_ALNUM = re.compile(r"[^a-z0-9]+")
_RE_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")
_RE_GSM_ANS = re.compile(r"####\s*([^\n]+)")
_RE_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _norm_fp(text: str) -> str:
    return _RE_ALNUM.sub("", str(text).lower())


def _extract_final_answer(text: str) -> str:
    s = str(text)
    m_gsm = _RE_GSM_ANS.search(s)
    if m_gsm:
        return m_gsm.group(1).strip().replace(",", "")
    m_box = _RE_BOXED.findall(s)
    if m_box:
        return m_box[-1].strip()
    if "<ans>" in s and "</ans>" in s:
        return _extract_ans(s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1][:120] if lines else ""


def _normalize_to_aix_row(prompt: str, response: str, gold: str, source: str, domain: str) -> Optional[Dict[str, str]]:
    p = str(prompt).strip()
    r = str(response).strip()
    g = str(gold).strip() or _extract_final_answer(r)
    if not p or not r or not g:
        return None
    m_think = _RE_THINK_BLOCK.search(r)
    think_body = m_think.group(1).strip() if m_think else r
    think_body = think_body[:700].replace("<think>", "").replace("</think>", "").strip()
    g_clean = g[:160].replace("<ans>", "").replace("</ans>", "").strip()
    if not think_body or not g_clean:
        return None
    return {
        "prompt": p[:700],
        "completion": f"<think>{think_body}</think><ans>{g_clean}</ans>",
        "gold": g_clean,
        "source": source,
        "domain": domain,
    }


def decontaminate_rows(
    train_rows: Sequence[Dict[str, str]],
    eval_rows: Sequence[Dict[str, str]],
) -> Tuple[List[Dict[str, str]], int]:
    """Remove any training row overlapping held-out eval prompts or 40-char fingerprints."""
    eval_fps: Set[str] = set()
    eval_substrings: List[str] = []
    for er in eval_rows:
        fp = _norm_fp(er.get("prompt", ""))
        if fp:
            eval_fps.add(fp)
            if len(fp) >= 40:
                eval_substrings.append(fp[:40])
    kept: List[Dict[str, str]] = []
    removed = 0
    for tr in train_rows:
        fp = _norm_fp(tr.get("prompt", ""))
        if not fp or fp in eval_fps or any(sub in fp for sub in eval_substrings):
            removed += 1
            continue
        kept.append(dict(tr))
    return kept, removed


def fetch_public_eval_benchmarks(
    out_path: Path,
    *,
    gsm8k_n: int = 40,
    math500_n: int = 40,
    humaneval_n: int = 25,
    mbpp_n: int = 25,
) -> Dict[str, List[Dict[str, Any]]]:
    """Stream held-out public test splits (GSM8K, MATH-500, HumanEval, MBPP) via HF datasets."""
    from datasets import load_dataset

    benchmarks: Dict[str, List[Dict[str, Any]]] = {"gsm8k": [], "math500": [], "humaneval": [], "mbpp": []}
    try:
        ds = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
        for i, r in enumerate(ds):
            if i >= gsm8k_n:
                break
            benchmarks["gsm8k"].append({"prompt": str(r["question"]).strip(), "gold": _extract_final_answer(r["answer"])})
    except Exception:
        pass
    try:
        ds = load_dataset("HuggingFaceH4/MATH-500", "default", split="test", streaming=True)
        for i, r in enumerate(ds):
            if i >= math500_n:
                break
            benchmarks["math500"].append({"prompt": str(r["problem"]).strip(), "gold": str(r["answer"]).strip()})
    except Exception:
        pass
    try:
        ds = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test", streaming=True)
        for i, r in enumerate(ds):
            if i >= humaneval_n:
                break
            benchmarks["humaneval"].append({
                "prompt": str(r["prompt"]).strip(),
                "gold": str(r["canonical_solution"]).strip(),
                "entry_point": str(r.get("entry_point", "")),
                "test": str(r.get("test", "")),
            })
    except Exception:
        pass
    try:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test", streaming=True)
        for i, r in enumerate(ds):
            if i >= mbpp_n:
                break
            benchmarks["mbpp"].append({
                "prompt": str(r["prompt"]).strip(),
                "gold": str(r["code"]).strip(),
                "test_list": list(r.get("test_list", [])),
            })
    except Exception:
        pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    return benchmarks


def ingest_real_hf_corpus(
    corpus_jsonl: Path,
    eval_json: Path,
    *,
    per_dataset: int = 2000,
) -> Dict[str, Any]:
    """Stream, normalize, and decontaminate 10k+ real rows from 6 Hugging Face datasets."""
    from datasets import load_dataset

    eval_bench = fetch_public_eval_benchmarks(eval_json)
    all_eval_rows = [item for lst in eval_bench.values() for item in lst]
    raw_rows: List[Dict[str, str]] = []
    source_counts: Dict[str, int] = {}

    specs = [
        ("open-r1/OpenR1-Math-220k", "default", "train", "real_math_r1"),
        ("open-thoughts/OpenThoughts-114k", "default", "train", "real_openthoughts"),
        ("bespokelabs/Bespoke-Stratos-17k", "default", "train", "real_stratos_code"),
        ("openai/gsm8k", "main", "train", "real_gsm8k_worked"),
        ("HuggingFaceTB/smoltalk", "all", "train", "real_smoltalk_sft"),
        ("nvidia/OpenCodeReasoning", "split_0", "split_0", "real_opencode_python"),
    ]

    for slug, cfg, split, domain in specs:
        cnt = 0
        try:
            ds = load_dataset(slug, cfg, split=split, streaming=True)
            for row in ds:
                if cnt >= int(per_dataset):
                    break
                norm: Optional[Dict[str, str]] = None
                if slug == "open-r1/OpenR1-Math-220k":
                    norm = _normalize_to_aix_row(row.get("problem", ""), row.get("solution", ""), row.get("answer", ""), slug, domain)
                elif slug in ("open-thoughts/OpenThoughts-114k", "bespokelabs/Bespoke-Stratos-17k"):
                    convs = row.get("conversations") or []
                    if len(convs) >= 2:
                        norm = _normalize_to_aix_row(convs[0].get("value", ""), convs[1].get("value", ""), "", slug, domain)
                elif slug == "openai/gsm8k":
                    norm = _normalize_to_aix_row(row.get("question", ""), row.get("answer", ""), "", slug, domain)
                elif slug == "HuggingFaceTB/smoltalk":
                    msgs = row.get("messages") or []
                    if len(msgs) >= 2:
                        norm = _normalize_to_aix_row(msgs[0].get("content", ""), msgs[1].get("content", ""), "", slug, domain)
                elif slug == "nvidia/OpenCodeReasoning":
                    inp = row.get("input") or row.get("question") or row.get("problem") or ""
                    out = row.get("output") or row.get("solution") or row.get("answer") or ""
                    norm = _normalize_to_aix_row(inp, out, "", slug, domain)
                if norm is not None:
                    raw_rows.append(norm)
                    cnt += 1
        except Exception:
            pass
        source_counts[slug] = cnt

    clean_rows, removed = decontaminate_rows(raw_rows, all_eval_rows)
    corpus_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with corpus_jsonl.open("w", encoding="utf-8") as fh:
        for r in clean_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "raw_ingested": len(raw_rows),
        "decontaminated_removed": removed,
        "retained_rows": len(clean_rows),
        "source_counts": source_counts,
        "eval_counts": {k: len(v) for k, v in eval_bench.items()},
        "corpus_jsonl": str(corpus_jsonl),
        "eval_json": str(eval_json),
    }


def upgrade_bpe_tokenizer_8k(
    corpus_jsonl: Path,
    out_path: Path,
    *,
    target_vocab_size: int = 8192,
    sample_limit: int = 12000,
) -> Dict[str, Any]:
    """Train an 8k-16k BPE tokenizer on the real mixed corpus with split_digits=True."""
    t0 = time.perf_counter()
    texts: List[str] = ["<think> </think> <ans> </ans> [SME_SHARD_CONTEXT] [/SME_SHARD_CONTEXT]"]
    with corpus_jsonl.open("r", encoding="utf-8") as fh:
        for i, ln in enumerate(fh):
            if i >= int(sample_limit):
                break
            r = json.loads(ln)
            texts.append(r["prompt"] + " " + r["completion"])
    tok = AIXSubwordTokenizer.train_from_texts(
        texts,
        target_vocab_size=int(target_vocab_size),
        split_digits=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)
    return {
        "vocab_size": tok.vocab_size,
        "merges": len(tok.merges),
        "texts_used": len(texts),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tokenizer_path": str(out_path),
    }


def populate_real_sme_shards(
    corpus_jsonl: Path,
    db_path: Path,
    *,
    max_records: int = 3000,
) -> Dict[str, Any]:
    """Populate SQLite FTS5 SME shards with stratified real worked examples across all domains."""
    from collections import defaultdict

    store = SMEShardRetriever(Path(db_path))
    by_domain: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    with corpus_jsonl.open("r", encoding="utf-8") as fh:
        for idx, ln in enumerate(fh):
            r = json.loads(ln)
            dom = str(r.get("domain", "real_general"))
            by_domain[dom].append({
                "shard_id": dom,
                "record_id": f"real_{idx}",
                "title": str(r["prompt"])[:140],
                "body": f"Q: {r['prompt'][:240]}\nWorked: {r['completion'][:420]}",
                "source": str(r.get("source", "huggingface")),
            })
    per_dom = max(1, int(max_records) // max(1, len(by_domain)))
    records: List[Dict[str, str]] = []
    for dom in sorted(by_domain):
        records.extend(by_domain[dom][:per_dom])
    inserted = store.add_records(records[: int(max_records)])
    return {"inserted": inserted, "shard_counts": store.list_shard_counts(), "db_path": str(db_path)}


@torch.inference_mode()
def evaluate_public_benchmarks(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    eval_bench: Dict[str, List[Dict[str, Any]]],
    sme_db_path: Optional[Path] = None,
    *,
    max_per_bench: int = 20,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Evaluate trained AIX model on held-out GSM8K, MATH-500, HumanEval, and MBPP."""
    model.eval()
    store = SMEShardRetriever(Path(sme_db_path)) if sme_db_path and Path(sme_db_path).exists() else None
    summary: Dict[str, Any] = {}
    tot_ok = 0
    tot_n = 0
    fmt_ok = 0

    for name, items in eval_bench.items():
        sub = items[: int(max_per_bench)]
        if not sub:
            summary[name] = {"correct": 0, "total": 0, "accuracy": 0.0}
            continue
        prompts: List[str] = []
        for it in sub:
            p = str(it["prompt"])[:320]
            if store is not None:
                hits = store.query(p[:120], top_k=1)
                if hits:
                    p = f"[SME_SHARD_CONTEXT]\n- {hits[0]['body'][:200]}\n[/SME_SHARD_CONTEXT]\n{p}"
            prompts.append(p)
        p_ids = [tokenizer.encode(p, add_bos=True, add_eos=False)[-384:] for p in prompts]
        outs = model.generate_batch_greedy(p_ids, eos_id=tokenizer.eos_id, max_new_tokens=int(max_new_tokens))
        ok_n = 0
        for item, g_ids in zip(sub, outs):
            comp = tokenizer.decode(g_ids, skip_special=False)
            if "<think>" in comp and "<ans>" in comp:
                fmt_ok += 1
            pred = _extract_ans(comp) if "<ans>" in comp else comp.strip()
            if name in ("gsm8k", "math500"):
                if pred.strip() == str(item["gold"]).strip():
                    ok_n += 1
            else:
                if verify_python_code_execution(pred, item.get("test_list", ())[:1]):
                    ok_n += 1
        tot_ok += ok_n
        tot_n += len(sub)
        summary[name] = {"correct": ok_n, "total": len(sub), "accuracy": round(ok_n / len(sub), 4)}

    return {
        "overall_correct": tot_ok,
        "overall_total": tot_n,
        "overall_accuracy": round(tot_ok / max(1, tot_n), 4),
        "format_rate": round(fmt_ok / max(1, tot_n), 4),
        "by_benchmark": summary,
    }


def train_and_eval_real_corpus(
    corpus_jsonl: Path,
    eval_json: Path,
    tokenizer_path: Path,
    sme_db_path: Path,
    output_dir: Path,
    *,
    tier: str = "37m",
    steps: int = 40,
    batch_size: int = 4,
    lr: float = 1e-3,
    train_limit: int = 2000,
    eval_per_bench: int = 16,
) -> Dict[str, Any]:
    """Train 37m or 100m_moe on the decontaminated real corpus and evaluate on public benchmarks."""
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    tok = AIXSubwordTokenizer.load(tokenizer_path)
    tier_l = str(tier).lower()
    cfg = (
        build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=512)
        if tier_l == "100m_moe"
        else build_scaled_30m_config(tok.vocab_size, max_seq_len=512)
    )
    cfg.use_vocab_copy_head = True
    model = AIXZeroModel(cfg)
    model.set_expert_dispatch("sparse")

    import random

    with corpus_jsonl.open("r", encoding="utf-8") as fh:
        all_rows = [json.loads(ln) for ln in fh]
    rng = random.Random(42)
    rng.shuffle(all_rows)
    rows = all_rows[: int(train_limit)]

    encoded: List[Tuple[List[int], List[int]]] = []
    for r in rows:
        p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)[:256]
        c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)[:256]
        encoded.append((p_ids + c_ids, [0] * len(p_ids) + c_ids))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01)
    n_steps = max(1, int(steps))
    mb = max(1, min(int(batch_size), len(encoded)))
    model.train()
    losses: List[float] = []
    for s_i in range(n_steps):
        idx = torch.randperm(len(encoded))[:mb].tolist()
        batch = [encoded[i] for i in idx]
        w = max(len(x) for x, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _ in batch], dtype=torch.long)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y in batch], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = model(xb, labels=yb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 6))

    eval_bench = json.loads(eval_json.read_text(encoding="utf-8"))
    eval_rep = evaluate_public_benchmarks(model, tok, eval_bench, sme_db_path, max_per_bench=eval_per_bench)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"aix_zero_{tier_l}_real_corpus.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_path))
    return {
        "tier": tier_l,
        "vocab_size": tok.vocab_size,
        "train_rows_used": len(encoded),
        "steps": n_steps,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "eval_public": eval_rep,
        "checkpoint_path": str(ckpt_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

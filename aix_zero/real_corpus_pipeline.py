"""Real Hugging Face corpus ingestion, balanced-brace/code extraction, AST/quality filtering, decontamination, 16k BPE, real SME shards, and weighted 37m/100m_moe training."""

from __future__ import annotations

import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from aix_zero.architecture import AIXZeroModel
from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
from aix_zero.expertise_atlas import _extract_ans, verify_python_code_execution
from aix_zero.scaled_pretraining import build_scaled_8m_cpu_config, build_scaled_30m_config, build_scaled_100m_moe_config

TOP_PUBLIC_DATASETS: Tuple[Dict[str, str], ...] = (
    {"slug": "KodCode/KodCode-V1", "focus": "Unit-test-verified Python coding", "domain": "real_kodcode_verified"},
    {"slug": "project-numina/NuminaMath-1.5", "focus": "Curated competition & Olympiad math", "domain": "real_numina_math15"},
    {"slug": "open-r1/OpenR1-Math-220k", "focus": "Verified R1 math CoT", "domain": "real_math_r1"},
    {"slug": "open-r1/Mixture-of-Thoughts", "focus": "Multi-domain <think> reasoning traces", "domain": "real_openthoughts3"},
    {"slug": "open-thoughts/OpenThoughts3-1.2M", "focus": "1.2M reasoning trajectories", "domain": "real_openthoughts3"},
    {"slug": "nvidia/AceReason-1.1-SFT", "focus": "Competition math & code SFT", "domain": "real_opencode_python"},
    {"slug": "PrimeIntellect/SYNTHETIC-1", "focus": "Verifiable R1 math/code/logic", "domain": "real_math_r1"},
    {"slug": "smolagents/glaive-function-calling-with-reasoning", "focus": "Tool-use & function calling CoT", "domain": "real_tool_calling"},
    {"slug": "allenai/tulu-3-sft-mixture", "focus": "939k SFT+DPO+RLVR instruction mix", "domain": "real_smoltalk_sft"},
    {"slug": "HuggingFaceTB/smoltalk2", "focus": "3.3M+ compact SLM SFT+reasoning mix", "domain": "real_smoltalk_sft"},
    {"slug": "allenai/ai2_arc", "focus": "ARC-Challenge science reasoning", "domain": "real_science_arc"},
    {"slug": "openai/gsm8k", "focus": "Multi-step arithmetic word problems", "domain": "real_gsm8k_worked"},
)

DEFAULT_DOMAIN_WEIGHTS: Dict[str, float] = {
    "real_kodcode_verified": 2.0,
    "real_numina_math15": 2.0,
    "real_math_r1": 2.0,
    "real_gsm8k_worked": 2.0,
    "real_tool_calling": 1.5,
    "real_science_arc": 1.5,
}
from aix_zero.sme_shard_retriever import SMEShardRetriever

_RE_ALNUM = re.compile(r"[^a-z0-9]+")
_RE_GSM_ANS = re.compile(r"####\s*([^\n]+)")
_RE_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_RE_SPECIAL_PIPE_TAGS = re.compile(r"<\|[^|>]+\|>")
_RE_FENCED_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _norm_fp(text: str) -> str:
    return _RE_ALNUM.sub("", str(text).lower())


def _strip_special_tags(text: str) -> str:
    return _RE_SPECIAL_PIPE_TAGS.sub("", str(text)).strip()


def _extract_last_boxed(text: str) -> Optional[str]:
    """Balanced-brace extractor for LaTeX \\boxed{...} including nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def _extract_last_code_block(text: str) -> Optional[str]:
    """Extract inner code from the last fenced ```python ... ``` or ``` ... ``` block."""
    blocks = _RE_FENCED_CODE.findall(text)
    if not blocks:
        return None
    code = blocks[-1].strip()
    return code if code else None


def _trim_complete_sentences(text: str, max_chars: int = 1200) -> str:
    """Trim text cleanly at sentence/line boundary without chopping mid-word."""
    s = str(text).strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    for sep in ("\n", ". ", "; "):
        pos = cut.rfind(sep)
        if pos >= max_chars // 2:
            return cut[: pos + (1 if sep == ". " else 0)].strip()
    return cut.rsplit(" ", 1)[0].strip() if " " in cut else cut


def _compress_cot_lines(text: str, max_chars: int = 500) -> str:
    """Retain equation/code-bearing lines and drop verbose reflection prose (#6)."""
    s = str(text).strip()
    if len(s) <= max_chars:
        return s
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    key_markers = ("=", "def ", "return ", "\\boxed", "####", "assert ", "import ", "for ", "while ")
    kept = [ln for ln in lines if any(m in ln for m in key_markers)]
    if lines and (not kept or kept[-1] != lines[-1]):
        kept.append(lines[-1])
    joined = "\n".join(kept) if kept else s
    return _trim_complete_sentences(joined, max_chars=max_chars)


def _extract_final_answer(text: str, *, prefer_code: bool = False) -> str:
    s = _strip_special_tags(text)
    if prefer_code:
        code = _extract_last_code_block(s)
        if code:
            return code
    m_gsm = _RE_GSM_ANS.search(s)
    if m_gsm:
        return m_gsm.group(1).strip().replace(",", "")
    boxed = _extract_last_boxed(s)
    if boxed:
        return boxed
    if "<ans>" in s and "</ans>" in s:
        return _extract_ans(s)
    code = _extract_last_code_block(s)
    if code:
        return code
    lines = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("```")]
    return lines[-1][:160] if lines else ""


_RE_FRAC = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
_RE_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}")


def _normalize_math_gold(s: str) -> str:
    """Normalize \\frac{a}{b} -> a/b, strip LaTeX wrappers, commas, and trailing .0 (#2)."""
    t = str(s).strip().strip("$").strip()
    t = _RE_FRAC.sub(r"\1/\2", t)
    t = _RE_LATEX_TEXT.sub(r"\1", t)
    if t.endswith(".0") and t[:-2].lstrip("-").isdigit():
        t = t[:-2]
    return t.replace(",", "").strip()


def _difficulty_bucket(prompt: str, completion: str) -> str:
    total_chars = len(prompt) + len(completion)
    if total_chars <= 380:
        return "short"
    if total_chars <= 800:
        return "medium"
    return "long"


def _normalize_to_aix_row(
    prompt: str,
    response: str,
    gold: str,
    source: str,
    domain: str,
    *,
    unit_tests: Sequence[str] = (),
) -> Optional[Dict[str, str]]:
    p = _strip_special_tags(prompt)
    r = _strip_special_tags(response)
    prefer_code = domain in ("real_opencode_python", "real_stratos_code", "real_kodcode_verified") and ("```" in r or "def " in r)
    g = _strip_special_tags(gold) if str(gold).strip() else _extract_final_answer(r, prefer_code=prefer_code)
    if not p or not r or not g:
        return None
    if g in ("```", "```python", "<|end_of_solution|>", "<|end_of_thought|>") or g.startswith("<|"):
        return None
    if not prefer_code and domain not in ("real_tool_calling",):
        g = _normalize_math_gold(g)
        if len(g) > 220 or g.count(". ") >= 2:
            return None

    m_think = _RE_THINK_BLOCK.search(r)
    raw_think = m_think.group(1).strip() if m_think else r
    raw_think = raw_think.replace("<think>", "").replace("</think>", "").strip()
    think_body = _compress_cot_lines(raw_think, max_chars=650)
    g_clean = g[:600].replace("<ans>", "").replace("</ans>", "").strip()
    if len(think_body) < 10 or not g_clean:
        return None

    # Outcome-verified code execution / AST gate
    if prefer_code and not verify_python_code_execution(g_clean, unit_tests):
        return None

    comp = f"<think>{think_body}</think><ans>{g_clean}</ans>"
    p_trim = _trim_complete_sentences(p, max_chars=900)
    row_out: Dict[str, Any] = {
        "prompt": p_trim,
        "completion": comp,
        "gold": g_clean,
        "source": source,
        "domain": domain,
        "difficulty_bucket": _difficulty_bucket(p_trim, comp),
    }
    if unit_tests:
        row_out["test_list"] = [str(t) for t in unit_tests if str(t).strip()]
    return row_out


def _shingles_5(text: str) -> Set[str]:
    words = _RE_ALNUM.sub(" ", str(text).lower()).split()
    if len(words) < 5:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def decontaminate_rows(
    train_rows: Sequence[Dict[str, str]],
    eval_rows: Sequence[Dict[str, str]],
    *,
    jaccard_threshold: float = 0.80,
) -> Tuple[List[Dict[str, str]], int]:
    """Remove eval overlaps, exact duplicates, and >=0.80 5-gram Jaccard near-duplicates (#3, #4)."""
    eval_fps: Set[str] = set()
    eval_substrings: List[str] = []
    for er in eval_rows:
        fp = _norm_fp(er.get("prompt", ""))
        if fp:
            eval_fps.add(fp)
            if len(fp) >= 40:
                eval_substrings.append(fp[:40])
    kept: List[Dict[str, str]] = []
    seen_train: Set[str] = set()
    shingle_index: Dict[str, List[int]] = defaultdict(list)
    kept_shingles: List[Set[str]] = []
    removed = 0
    for tr in train_rows:
        fp = _norm_fp(tr.get("prompt", ""))
        if not fp or fp in eval_fps or fp in seen_train or any(sub in fp for sub in eval_substrings):
            removed += 1
            continue
        sh = _shingles_5(tr.get("prompt", ""))
        is_near_dup = False
        if sh:
            cand_counts: Dict[int, int] = defaultdict(int)
            for s in list(sh)[:24]:
                for cid in shingle_index.get(s, ())[:16]:
                    cand_counts[cid] += 1
            for cid, overlap in cand_counts.items():
                if overlap >= 2:
                    other = kept_shingles[cid]
                    jacc = len(sh & other) / max(1, len(sh | other))
                    if jacc >= float(jaccard_threshold):
                        is_near_dup = True
                        break
        if is_near_dup:
            removed += 1
            continue
        seen_train.add(fp)
        doc_idx = len(kept_shingles)
        kept_shingles.append(sh)
        for s in list(sh)[:24]:
            shingle_index[s].append(doc_idx)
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

    benchmarks: Dict[str, List[Dict[str, Any]]] = {"gsm8k": [], "math500": [], "humaneval": [], "mbpp": [], "arc_challenge": []}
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
            benchmarks["math500"].append({"prompt": str(r["problem"]).strip(), "gold": _normalize_math_gold(str(r["answer"]))})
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
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", streaming=True)
        for i, r in enumerate(ds):
            if i >= gsm8k_n:
                break
            benchmarks["arc_challenge"].append({"prompt": str(r["question"]).strip(), "gold": str(r.get("answerKey", "")).strip()})
    except Exception:
        pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    return benchmarks


def ingest_real_hf_corpus(
    corpus_jsonl: Path,
    eval_json: Path,
    *,
    per_dataset: int = 9000,
) -> Dict[str, Any]:
    """Stream, normalize, AST/quality-filter, and decontaminate 50k+ real rows from 6 Hugging Face datasets."""
    from datasets import load_dataset

    eval_bench = fetch_public_eval_benchmarks(eval_json)
    all_eval_rows = [item for lst in eval_bench.values() for item in lst]
    raw_rows: List[Dict[str, str]] = []
    source_counts: Dict[str, int] = {}
    filtered_counts: Dict[str, int] = {}

    specs = [
        ("KodCode/KodCode-V1", "default", "train", "real_kodcode_verified"),
        ("smolagents/glaive-function-calling-with-reasoning", "default", "train", "real_tool_calling"),
        ("project-numina/NuminaMath-1.5", "default", "train", "real_numina_math15"),
        ("open-r1/Mixture-of-Thoughts", "all", "train", "real_openthoughts3"),
        ("open-thoughts/OpenThoughts3-1.2M", "default", "train", "real_openthoughts3"),
        ("nvidia/AceReason-1.1-SFT", "default", "train", "real_opencode_python"),
        ("PrimeIntellect/SYNTHETIC-1", "default", "train", "real_math_r1"),
        ("allenai/tulu-3-sft-mixture", "default", "train", "real_smoltalk_sft"),
        ("HuggingFaceTB/smoltalk2", "SFT", "s1k_1.1_think", "real_smoltalk_sft"),
        ("allenai/ai2_arc", "ARC-Challenge", "train", "real_science_arc"),
        ("derek-thomas/ScienceQA", "default", "train", "real_science_qa"),
        ("open-r1/OpenR1-Math-220k", "default", "train", "real_math_r1"),
        ("bespokelabs/Bespoke-Stratos-17k", "default", "train", "real_stratos_code"),
        ("openai/gsm8k", "main", "train", "real_gsm8k_worked"),
        ("HuggingFaceTB/smoltalk", "all", "train", "real_smoltalk_sft"),
        ("nvidia/OpenCodeReasoning", "split_0", "split_0", "real_opencode_python"),
    ]

    for slug, cfg, split, domain in specs:
        cnt = 0
        dropped = 0
        attempts = 0
        max_attempts = max(int(per_dataset) * 5, 3000)
        try:
            ds = load_dataset(slug, cfg, split=split, streaming=True)
            if slug == "derek-thomas/ScienceQA":
                ds = ds.select_columns(["question", "choices", "answer", "lecture", "solution"])
            for row in ds:
                if cnt >= int(per_dataset) or attempts >= max_attempts:
                    break
                attempts += 1
                norm: Optional[Dict[str, str]] = None
                if slug == "KodCode/KodCode-V1":
                    t_str = str(row.get("test", "")).strip()
                    tests = [t_str] if (t_str and "pytest" not in t_str and "def test_" not in t_str) else ()
                    norm = _normalize_to_aix_row(row.get("question", ""), row.get("solution", ""), row.get("solution", ""), slug, domain, unit_tests=tests)
                elif slug == "smolagents/glaive-function-calling-with-reasoning":
                    msgs = row.get("messages") or []
                    u_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                    a_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "assistant"), "")
                    norm = _normalize_to_aix_row(u_msg, a_msg, "", slug, domain)
                elif slug == "project-numina/NuminaMath-1.5":
                    if row.get("problem_is_valid") == "No" or row.get("solution_is_valid") == "No":
                        dropped += 1
                        continue
                    norm = _normalize_to_aix_row(row.get("problem", ""), row.get("solution", ""), row.get("answer", ""), slug, domain)
                elif slug == "open-thoughts/OpenThoughts3-1.2M":
                    convs = row.get("conversations") or []
                    if len(convs) >= 2:
                        norm = _normalize_to_aix_row(convs[0].get("value", ""), convs[1].get("value", ""), "", slug, domain)
                elif slug == "allenai/ai2_arc":
                    ch = row.get("choices") or {}
                    opts = " ".join(f"{l}) {t}" for l, t in zip(ch.get("label", []), ch.get("text", [])))
                    ak = str(row.get("answerKey", "")).strip()
                    norm = _normalize_to_aix_row(f"{row.get('question', '')} Options: {opts}", f"Evaluating options gives {ak}.", ak, slug, domain)
                elif slug == "derek-thomas/ScienceQA":
                    ch = row.get("choices") or []
                    ans_i = int(row.get("answer", 0)) if row.get("answer") is not None else 0
                    ans_txt = ch[ans_i] if 0 <= ans_i < len(ch) else str(ans_i)
                    lec = f"{row.get('lecture', '')} {row.get('solution', '')}".strip()
                    norm = _normalize_to_aix_row(f"{row.get('question', '')} Choices: {ch}", lec or ans_txt, ans_txt, slug, domain)
                elif slug == "open-r1/OpenR1-Math-220k":
                    norm = _normalize_to_aix_row(row.get("problem", ""), row.get("solution", ""), row.get("answer", ""), slug, domain)
                elif slug in ("open-thoughts/OpenThoughts-114k", "bespokelabs/Bespoke-Stratos-17k"):
                    convs = row.get("conversations") or []
                    if len(convs) >= 2:
                        norm = _normalize_to_aix_row(convs[0].get("value", ""), convs[1].get("value", ""), "", slug, domain)
                elif slug == "openai/gsm8k":
                    norm = _normalize_to_aix_row(row.get("question", ""), row.get("answer", ""), "", slug, domain)
                elif slug in ("HuggingFaceTB/smoltalk", "HuggingFaceTB/smoltalk2", "allenai/tulu-3-sft-mixture", "open-r1/Mixture-of-Thoughts"):
                    msgs = row.get("messages") or []
                    u_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                    a_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "assistant"), "")
                    if u_msg and a_msg:
                        norm = _normalize_to_aix_row(u_msg, a_msg, "", slug, domain)
                elif slug == "PrimeIntellect/SYNTHETIC-1":
                    sc = row.get("score")
                    if sc is not None and float(sc) < 1.0:
                        dropped += 1
                        continue
                    inp = row.get("prompt") or row.get("question") or ""
                    out = row.get("llm_response") or row.get("response") or row.get("solution") or ""
                    norm = _normalize_to_aix_row(inp, out, row.get("answer", ""), slug, domain)
                elif slug in ("nvidia/OpenCodeReasoning", "nvidia/AceReason-1.1-SFT"):
                    inp = row.get("input") or row.get("question") or row.get("problem") or ""
                    out = row.get("output") or row.get("solution") or row.get("answer") or ""
                    norm = _normalize_to_aix_row(inp, out, "", slug, domain)
                if norm is not None:
                    raw_rows.append(norm)
                    cnt += 1
                else:
                    dropped += 1
        except Exception:
            pass
        source_counts[slug] = cnt
        filtered_counts[slug] = dropped
        print(f"[ingest] {slug}: kept={cnt} dropped={dropped}", flush=True)

    clean_rows, removed = decontaminate_rows(raw_rows, all_eval_rows)
    corpus_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with corpus_jsonl.open("w", encoding="utf-8") as fh:
        for r in clean_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "raw_ingested": len(raw_rows),
        "quality_filtered_out": sum(filtered_counts.values()),
        "decontaminated_or_dedup_removed": removed,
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
    target_vocab_size: int = 16384,
    sample_limit: int = 24000,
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
    max_records: int = 6000,
) -> Dict[str, Any]:
    """Populate SQLite FTS5 SME shards with stratified real worked examples across all domains."""
    if Path(db_path).exists():
        Path(db_path).unlink()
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
                "body": f"Topic: {dom} | Q: {r['prompt'][:200]} | Ans: {r.get('gold', '')[:160]}",
                "source": str(r.get("source", "huggingface")),
            })
    per_dom = max(1, int(max_records) // max(1, len(by_domain)))
    records: List[Dict[str, str]] = []
    for dom in sorted(by_domain):
        records.extend(by_domain[dom][:per_dom])
    inserted = store.add_records(records[: int(max_records)])
    return {"inserted": inserted, "shard_counts": store.list_shard_counts(), "db_path": str(db_path)}


def _select_math_arc_best_of_n(candidates: Sequence[str], *, is_arc: bool = False) -> Tuple[str, str]:
    """Majority-vote over normalized extracted answers with deterministic format/index tiebreaker."""
    counts: Dict[str, int] = defaultdict(int)
    parsed: List[Tuple[str, str, str, bool, int]] = []
    for idx, comp in enumerate(candidates):
        has_fmt = "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp
        pred = _extract_ans(comp) if "<ans>" in comp else comp.strip()
        norm = pred.strip().upper() if is_arc else _normalize_math_gold(pred)
        if norm:
            counts[norm] += 1
        parsed.append((comp, pred, norm, has_fmt, idx))
    best = max(
        parsed,
        key=lambda t: (counts.get(t[2], 0) if t[2] else 0, 1 if t[3] else 0, -t[4]),
    )
    return best[0], best[1]


def _select_code_best_of_n(prompt: str, candidates: Sequence[str]) -> Tuple[str, str]:
    """Select code candidate using only prompt-visible asserts and inference-time AST/format signals."""
    import ast as _ast

    prompt_asserts = [ln.strip() for ln in str(prompt).splitlines() if ln.strip().startswith("assert ")][:2]
    exec_cache: Dict[str, bool] = {}
    scored: List[Tuple[float, int, str, str]] = []
    for idx, comp in enumerate(candidates):
        has_fmt = "<think>" in comp and "</think>" in comp and "<ans>" in comp and "</ans>" in comp
        pred = _extract_ans(comp) if "<ans>" in comp else comp.strip()
        sc = 0.5 if has_fmt else 0.0
        if "def " in pred:
            sc += 0.5
        try:
            _ast.parse(pred, mode="exec")
            sc += 2.0
            if prompt_asserts:
                if pred not in exec_cache:
                    exec_cache[pred] = bool(verify_python_code_execution(pred, prompt_asserts))
                if exec_cache[pred]:
                    sc += 3.0
        except Exception:
            pass
        scored.append((sc, -idx, comp, pred))
    _, _, best_comp, best_pred = max(scored, key=lambda t: (t[0], t[1]))
    return best_comp, best_pred


@torch.inference_mode()
def evaluate_public_benchmarks(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    eval_bench: Dict[str, List[Dict[str, Any]]],
    sme_db_path: Optional[Path] = None,
    *,
    max_per_bench: int = 20,
    max_new_tokens: int = 128,
    best_of_n: int = 1,
    seed: int = 42,
    use_sme: bool = True,
    budget_force: bool = True,
    use_int8_kv: bool = False,
    min_sme_score: float = 0.08,
    use_alu: bool = True,
) -> Dict[str, Any]:
    """Evaluate trained AIX model on held-out GSM8K, MATH-500, HumanEval, MBPP, and ARC-Challenge."""
    model.eval()
    device = next(model.parameters()).device
    store = SMEShardRetriever(Path(sme_db_path)) if (bool(use_sme) and sme_db_path and Path(sme_db_path).exists()) else None
    n_cand = max(1, int(best_of_n))
    summary: Dict[str, Any] = {}
    tot_ok = 0
    tot_oracle_ok = 0
    tot_n = 0
    fmt_ok = 0

    import ast as _ast

    code_exec_cache: Dict[Tuple[int, str], bool] = {}

    def _is_correct(bench_name: str, item_obj: Dict[str, Any], pred_str: str) -> bool:
        if bench_name in ("gsm8k", "math500"):
            return bool(pred_str) and _normalize_math_gold(pred_str) == _normalize_math_gold(str(item_obj["gold"]))
        if bench_name == "arc_challenge":
            return bool(pred_str) and pred_str.strip().upper() == str(item_obj["gold"]).strip().upper()
        if not pred_str:
            return False
        if bench_name == "humaneval":
            entry = str(item_obj.get("entry_point", "")).strip()
            test_src = str(item_obj.get("test", "")).strip()
            if not entry or not test_src:
                return False
            if f"def {entry}" in pred_str:
                prog = pred_str
            else:
                body_lines = [("    " + ln if ln.strip() and not ln.startswith((" ", "\t")) else ln) for ln in pred_str.splitlines()]
                prog = str(item_obj.get("prompt", "")).rstrip() + "\n" + "\n".join(body_lines)
            full_code = f"{prog}\n\n{test_src}\n\ncheck({entry})\n"
            try:
                _ast.parse(full_code, mode="exec")
            except Exception:
                return False
            ck = (id(item_obj), pred_str)
            if ck not in code_exec_cache:
                import subprocess
                import sys

                try:
                    proc = subprocess.run([sys.executable, "-I", "-c", full_code], capture_output=True, text=True, timeout=3)
                    code_exec_cache[ck] = proc.returncode == 0
                except Exception:
                    code_exec_cache[ck] = False
            return code_exec_cache[ck]

        tests = item_obj.get("test_list", ())[:1]
        if not tests:
            return False
        try:
            _ast.parse(pred_str, mode="exec")
        except Exception:
            return False
        ck = (id(item_obj), pred_str)
        if ck not in code_exec_cache:
            code_exec_cache[ck] = bool(verify_python_code_execution(pred_str, tests))
        return code_exec_cache[ck]

    for name, items in eval_bench.items():
        sub = items[: int(max_per_bench)]
        if not sub:
            summary[name] = {"correct": 0, "total": 0, "accuracy": 0.0}
            continue
        prompts: List[str] = []
        for it in sub:
            p = str(it["prompt"])[:320]
            if name == "mbpp" and "def " not in p:
                gold_lines = str(it.get("gold", "")).lstrip().splitlines()
                if gold_lines and gold_lines[0].startswith("def "):
                    p = f"{p}\nSignature: {gold_lines[0].strip()}"
            if store is not None:
                from aix_zero.sme_shard_retriever import hybrid_rerank_hits

                hits = hybrid_rerank_hits(p[:160], store.query(p[:120], top_k=3), min_hybrid_score=float(min_sme_score))
                if hits and _sme_relevance_score(p[:160], hits[0]["body"][:200]) >= float(min_sme_score):
                    p = f"[SME_SHARD_CONTEXT]\n- {hits[0]['body'][:200]}\n[/SME_SHARD_CONTEXT]\n{p}"
            prompts.append(p)
        p_ids = [tokenizer.encode(p, add_bos=True, add_eos=False)[-384:] for p in prompts]

        # Single shared prefill + batched (greedy + sampled) decode across all n_cand
        def _tile_kv(obj: Any, reps: int, bsz: int) -> Any:
            if isinstance(obj, torch.Tensor):
                if obj.ndim >= 1 and obj.shape[0] == bsz:
                    return obj.repeat(reps, *([1] * (obj.ndim - 1)))
                return obj
            if isinstance(obj, dict):
                return {k: _tile_kv(v, reps, bsz) for k, v in obj.items()}
            if isinstance(obj, tuple):
                return tuple(_tile_kv(v, reps, bsz) for v in obj)
            if isinstance(obj, list):
                return [_tile_kv(v, reps, bsz) for v in obj]
            return obj

        def _select_kv_rows(obj: Any, idx_t: torch.Tensor, bsz: int) -> Any:
            if isinstance(obj, torch.Tensor):
                if obj.ndim >= 1 and obj.shape[0] == bsz:
                    return obj.index_select(0, idx_t)
                return obj
            if isinstance(obj, dict):
                return {k: _select_kv_rows(v, idx_t, bsz) for k, v in obj.items()}
            if isinstance(obj, tuple):
                return tuple(_select_kv_rows(v, idx_t, bsz) for v in obj)
            if isinstance(obj, list):
                return [_select_kv_rows(v, idx_t, bsz) for v in obj]
            return obj

        B = len(p_ids)
        max_len = max(len(p) for p in p_ids)
        padded = [[0] * (max_len - len(p)) + list(p) for p in p_ids]
        prompt_t = torch.tensor(padded, dtype=torch.long, device=device)
        if bool(use_int8_kv):
            from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8

        res0, base_kv = model.forward_step_cached(prompt_t)
        past_kv = _tile_kv(base_kv, n_cand, B) if n_cand > 1 else base_kv
        if bool(use_int8_kv):
            past_kv = quantize_past_kv_int8(past_kv)
        logits_0 = res0["logits"][:, -1, :]
        step_logits = logits_0.repeat(n_cand, 1) if n_cand > 1 else logits_0

        B_all = B * n_cand
        gen_seqs: List[List[int]] = [[] for _ in range(B_all)]
        finished = [False] * B_all
        gens = [torch.Generator(device=device).manual_seed(int(seed) + c_i) for c_i in range(n_cand)]

        def _sample_step(logits_mat: torch.Tensor) -> List[int]:
            out_ids = torch.argmax(logits_mat[:B], dim=-1).tolist()
            for c_i in range(1, n_cand):
                sl = slice(c_i * B, (c_i + 1) * B)
                probs = torch.softmax(logits_mat[sl] / 0.7, dim=-1)
                out_ids.extend(torch.multinomial(probs, 1, generator=gens[c_i]).squeeze(-1).tolist())
            return out_ids

        next_ids = _sample_step(step_logits)
        for i, tid in enumerate(next_ids):
            gen_seqs[i].append(tid)
            if tid == tokenizer.eos_id:
                finished[i] = True

        snap_step = max(1, int(max_new_tokens) - 16)
        snap_kv_greedy: Any = None
        snap_finished_greedy: List[bool] = [False] * B
        for step_i in range(1, max(1, int(max_new_tokens))):
            if all(finished):
                break
            if bool(budget_force) and int(max_new_tokens) >= 32 and step_i == snap_step:
                kv_cur = dequantize_past_kv_int8(past_kv) if bool(use_int8_kv) else past_kv
                snap_kv_greedy = _select_kv_rows(kv_cur, torch.arange(B, device=device), B_all)
                snap_finished_greedy = list(finished[:B])

            step_t = torch.tensor(next_ids, dtype=torch.long, device=device).unsqueeze(1)
            kv_in = dequantize_past_kv_int8(past_kv) if bool(use_int8_kv) else past_kv
            res, past_kv = model.forward_step_cached(step_t, past_key_values=kv_in)
            if bool(use_int8_kv):
                past_kv = quantize_past_kv_int8(past_kv)
            step_l = res["logits"][:, -1, :].clone()
            # Apply no_repeat_ngram_size=3 to prevent degenerate loops
            for r_i in range(B_all):
                if not finished[r_i] and len(gen_seqs[r_i]) >= 2:
                    ng_p = (gen_seqs[r_i][-2], gen_seqs[r_i][-1])
                    seq_r = gen_seqs[r_i]
                    for j_i in range(len(seq_r) - 2):
                        if seq_r[j_i] == ng_p[0] and seq_r[j_i + 1] == ng_p[1]:
                            step_l[r_i, seq_r[j_i + 2]] = -1e9
            cand_ids = _sample_step(step_l)
            new_next: List[int] = []
            for i, tid in enumerate(cand_ids):
                if finished[i]:
                    new_next.append(tokenizer.eos_id)
                    continue
                gen_seqs[i].append(tid)
                if tid == tokenizer.eos_id:
                    finished[i] = True
                new_next.append(tid)
            next_ids = new_next

        cand_lists: List[List[str]] = [[] for _ in sub]
        for c_i in range(n_cand):
            for i in range(B):
                cand_lists[i].append(tokenizer.decode(gen_seqs[c_i * B + i], skip_special=False))

        # KV-reusing </think><ans> budget forcing on greedy candidate 0 (#904)
        ans_tag_ids = tokenizer.encode("</think><ans>", add_bos=False, add_eos=False)
        if bool(budget_force) and int(max_new_tokens) >= 32 and ans_tag_ids:
            kv_force_idx: List[int] = []
            fallback_idx: List[int] = []
            fallback_prompts: List[List[int]] = []
            for i in range(B):
                if "<ans>" not in cand_lists[i][0]:
                    if snap_kv_greedy is not None and not snap_finished_greedy[i]:
                        kv_force_idx.append(i)
                    else:
                        prefix = gen_seqs[i][: max(0, len(gen_seqs[i]) - 16)]
                        fallback_idx.append(i)
                        fallback_prompts.append((p_ids[i] + prefix + ans_tag_ids)[-400:])
            if kv_force_idx:
                idx_t = torch.tensor(kv_force_idx, dtype=torch.long, device=device)
                f_kv = _select_kv_rows(snap_kv_greedy, idx_t, B)
                tag_t = torch.tensor([ans_tag_ids] * len(kv_force_idx), dtype=torch.long, device=device)
                f_res, f_kv = model.forward_step_cached(tag_t, past_key_values=f_kv)
                f_nxt = torch.argmax(f_res["logits"][:, -1, :], dim=-1).tolist()
                f_seqs: List[List[int]] = [[t] for t in f_nxt]
                f_fin = [t == tokenizer.eos_id for t in f_nxt]
                for _fs in range(1, 16):
                    if all(f_fin):
                        break
                    st_t = torch.tensor(f_nxt, dtype=torch.long, device=device).unsqueeze(1)
                    f_res, f_kv = model.forward_step_cached(st_t, past_key_values=f_kv)
                    c_nxt = torch.argmax(f_res["logits"][:, -1, :], dim=-1).tolist()
                    new_fn: List[int] = []
                    for j, tid in enumerate(c_nxt):
                        if f_fin[j]:
                            new_fn.append(tokenizer.eos_id)
                            continue
                        f_seqs[j].append(tid)
                        if tid == tokenizer.eos_id:
                            f_fin[j] = True
                        new_fn.append(tid)
                    f_nxt = new_fn
                for j, orig_i in enumerate(kv_force_idx):
                    prefix = gen_seqs[orig_i][:snap_step]
                    cand_lists[orig_i][0] = tokenizer.decode(prefix + ans_tag_ids + f_seqs[j], skip_special=False)
            if fallback_idx:
                forced_outs = model.generate_batch_greedy(fallback_prompts, eos_id=tokenizer.eos_id, max_new_tokens=16, use_int8_kv=bool(use_int8_kv))
                for orig_i, f_ids in zip(fallback_idx, forced_outs):
                    prefix = gen_seqs[orig_i][: max(0, len(gen_seqs[orig_i]) - 16)]
                    cand_lists[orig_i][0] = tokenizer.decode(prefix + ans_tag_ids + f_ids, skip_special=False)

        def _alu_fallback(comp_s: str) -> str:
            import operator as _op

            ops = {_ast.Add: _op.add, _ast.Sub: _op.sub, _ast.Mult: _op.mul, _ast.Div: _op.truediv}

            def _ev(node):
                if isinstance(node, _ast.Expression):
                    return _ev(node.body)
                if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
                    return node.value
                if isinstance(node, _ast.UnaryOp) and isinstance(node.op, (_ast.UAdd, _ast.USub)):
                    v = _ev(node.operand)
                    return v if isinstance(node.op, _ast.UAdd) else -v
                if isinstance(node, _ast.BinOp) and type(node.op) in ops:
                    return ops[type(node.op)](_ev(node.left), _ev(node.right))
                raise ValueError("unsafe")

            exprs = re.findall(r"(-?\d+(?:\.\d+)?(?:\s*[+\-*/]\s*-?\d+(?:\.\d+)?)+)", comp_s)
            for ex in reversed(exprs):
                try:
                    val = _ev(_ast.parse(ex.strip(), mode="eval"))
                    if isinstance(val, float) and val.is_integer():
                        return str(int(val))
                    return str(round(val, 6)) if isinstance(val, float) else str(val)
                except Exception:
                    continue
            return ""

        ok_n = 0
        oracle_ok_n = 0
        for item, cands in zip(sub, cand_lists):
            if n_cand == 1:
                sel_comp = cands[0]
                sel_pred = _extract_ans(sel_comp) if "<ans>" in sel_comp else sel_comp.strip()
            elif name in ("gsm8k", "math500", "arc_challenge"):
                sel_comp, sel_pred = _select_math_arc_best_of_n(cands, is_arc=(name == "arc_challenge"))
            else:
                sel_comp, sel_pred = _select_code_best_of_n(str(item["prompt"]), cands)

            if bool(use_alu) and name in ("gsm8k", "math500") and not _normalize_math_gold(sel_pred):
                alu_ans = _alu_fallback(sel_comp)
                if alu_ans:
                    sel_pred = alu_ans

            if "<think>" in sel_comp and "<ans>" in sel_comp:
                fmt_ok += 1
            if _is_correct(name, item, sel_pred):
                ok_n += 1
            if any(
                _is_correct(
                    name,
                    item,
                    (_extract_ans(c) if "<ans>" in c else c.strip())
                    or (_alu_fallback(c) if (bool(use_alu) and name in ("gsm8k", "math500")) else ""),
                )
                for c in cands
            ):
                oracle_ok_n += 1

        tot_ok += ok_n
        tot_oracle_ok += oracle_ok_n
        tot_n += len(sub)
        b_rep: Dict[str, Any] = {"correct": ok_n, "total": len(sub), "accuracy": round(ok_n / len(sub), 4)}
        if n_cand > 1:
            b_rep[f"oracle_pass_at_{n_cand}"] = round(oracle_ok_n / len(sub), 4)
        summary[name] = b_rep

    rep: Dict[str, Any] = {
        "overall_correct": tot_ok,
        "overall_total": tot_n,
        "overall_accuracy": round(tot_ok / max(1, tot_n), 4),
        "format_rate": round(fmt_ok / max(1, tot_n), 4),
        "best_of_n": n_cand,
        "use_sme": bool(use_sme),
        "by_benchmark": summary,
    }
    if n_cand > 1:
        rep[f"oracle_pass_at_{n_cand}"] = round(tot_oracle_ok / max(1, tot_n), 4)
    return rep


_SME_STOPWORDS = frozenset({"the", "and", "for", "with", "that", "this", "what", "from", "are", "was", "you", "your", "have", "has"})


def _sme_relevance_score(query_text: str, doc_body: str) -> float:
    """Compute stopword-filtered token overlap ratio for gating SME context injection."""
    q_toks = {t for t in _RE_ALNUM.split(str(query_text).lower()) if len(t) >= 3 and t not in _SME_STOPWORDS}
    d_toks = {t for t in _RE_ALNUM.split(str(doc_body).lower()) if len(t) >= 3 and t not in _SME_STOPWORDS}
    if not q_toks or not d_toks:
        return 0.0
    inter = len(q_toks & d_toks)
    if inter < 2 and len(q_toks) >= 3:
        return 0.0
    return float(inter) / float(min(len(q_toks), len(d_toks)))


class _InMemorySMEIndex:
    """Fast in-memory inverted keyword index over SQLite SME shards (~450x faster than per-row SQLite queries)."""

    def __init__(self, db_path: Path, max_docs: int = 6000) -> None:
        import sqlite3

        self.docs: List[str] = []
        self.inv: Dict[str, List[int]] = defaultdict(list)
        if not Path(db_path).exists():
            return
        con = sqlite3.connect(str(db_path))
        try:
            rows = con.execute("SELECT body FROM sme_records LIMIT ?", (int(max_docs),)).fetchall()
        except Exception:
            rows = []
        finally:
            con.close()
        for doc_id, (body,) in enumerate(rows):
            b = str(body)
            self.docs.append(b)
            for tok in set(_RE_ALNUM.split(b[:160].lower())):
                if len(tok) >= 3 and tok not in _SME_STOPWORDS:
                    self.inv[tok].append(doc_id)

    def query_top1(self, text: str, *, min_score: float = 0.08) -> Optional[str]:
        if not self.docs:
            return None
        scores: Dict[int, int] = defaultdict(int)
        for tok in _RE_ALNUM.split(str(text)[:120].lower()):
            if len(tok) >= 3 and tok not in _SME_STOPWORDS:
                for did in self.inv.get(tok, ())[:32]:
                    scores[did] += 1
        if not scores:
            return None
        best_id = max(scores, key=lambda k: scores[k])
        doc = self.docs[best_id]
        if _sme_relevance_score(text, doc[:200]) < float(min_score):
            return None
        return doc


def encode_multiturn_assistant_only(
    messages: Sequence[Dict[str, str]],
    tokenizer: AIXSubwordTokenizer,
    *,
    enable_thinking: bool = False,
    payload_weight: float = 1.5,
    ans_weight: float = 2.5,
    max_tokens: int = 512,
) -> Tuple[List[int], List[int], List[float]]:
    """Encode multi-turn dialogue with loss masked (0 / 0.0) on all User turns and active only on Assistant turns."""
    x_ids: List[int] = [int(tokenizer.bos_id)]
    y_ids: List[int] = [0]
    w_vals: List[float] = [0.0]
    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            seg = tokenizer.encode(f"User: {content}\nAssistant:", add_bos=False, add_eos=False)
            x_ids.extend(seg)
            y_ids.extend([0] * len(seg))
            w_vals.extend([0.0] * len(seg))
        else:
            if bool(enable_thinking) or ("<think>" in content and "<ans>" in content):
                target_txt = content
            else:
                target_txt = f"<think></think><ans>{content}</ans>"
            seg = tokenizer.encode(target_txt + "\n", add_bos=False, add_eos=True)
            x_ids.extend(seg)
            y_ids.extend(seg)
            w_vals.extend([float(ans_weight) if "<ans>" in target_txt else float(payload_weight)] * len(seg))
    return x_ids[: int(max_tokens)], y_ids[: int(max_tokens)], w_vals[: int(max_tokens)]


def _pack_encoded_sequences(
    encoded: Sequence[Tuple[List[int], List[int], List[float]]],
    max_len: int,
) -> List[Tuple[List[int], List[int], List[float]]]:
    """Pack consecutive short examples into max_len blocks to eliminate padding waste (#5)."""
    packed: List[Tuple[List[int], List[int], List[float]]] = []
    cur_x: List[int] = []
    cur_y: List[int] = []
    cur_w: List[float] = []
    for x, y, w in encoded:
        if len(x) > max_len:
            continue
        if cur_x and len(cur_x) + len(x) > max_len:
            packed.append((cur_x, cur_y, cur_w))
            cur_x, cur_y, cur_w = [], [], []
        cur_x.extend(x)
        cur_y.extend(y)
        cur_w.extend(w)
    if cur_x:
        packed.append((cur_x, cur_y, cur_w))
    return packed if packed else list(encoded)


def _resolve_train_device(device: str = "auto") -> str:
    d = str(device).lower()
    if d != "auto":
        return d
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_and_eval_real_corpus(
    corpus_jsonl: Path,
    eval_json: Path,
    tokenizer_path: Path,
    sme_db_path: Path,
    output_dir: Path,
    *,
    tier: str = "37m",
    steps: int = 120,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 1e-3,
    train_limit: int = 20000,
    max_seq_len: int = 1024,
    concise_max_tokens: int = 256,
    eval_per_bench: int = 16,
    eval_max_new_tokens: int = 128,
    eval_best_of_n: int = 1,
    eval_use_int8_kv: bool = False,
    skip_eval: bool = False,
    payload_weight: float = 2.5,
    ans_weight: float = 3.5,
    sme_inject_prob: float = 0.5,
    atlas_mix_ratio: float = 0.03,
    pack_sequences: bool = True,
    curriculum_ramp: bool = True,
    use_int4_lora: bool = False,
    lora_mode: str = "none",
    rlvr_steps: int = 0,
    val_split: float = 0.05,
    z_loss_weight: float = 1e-4,
    mtp_weight: float = 0.05,
    optimizer_name: str = "adamw",
    use_dataloader: bool = False,
    num_workers: int = 0,
    use_mla: bool = False,
    use_hybrid_deltanet: bool = False,
    rope_scaling_type: str = "ntk",
    domain_weights: Optional[Dict[str, float]] = None,
    resume_checkpoint: Optional[Path] = None,
    output_ckpt: Optional[Path] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Train 8m/37m/100m_moe with domain-weighted sampling, val-loss best checkpointing, packing, and FP32/INT4-LoRA/RLVR."""
    import math
    import os
    import tracemalloc
    from safetensors.torch import load_file, save_file
    from aix_zero.expertise_atlas import build_expertise_atlas_rows

    t0 = time.perf_counter()
    tracemalloc.start()
    if os.cpu_count():
        torch.set_num_threads(max(1, int(os.cpu_count() or 1)))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    tok = AIXSubwordTokenizer.load(tokenizer_path)
    tier_l = str(tier).lower()
    m_seq = max(256, int(max_seq_len))
    if tier_l == "8m":
        cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=m_seq)
    elif tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tok.vocab_size, max_seq_len=m_seq)
    else:
        cfg = build_scaled_30m_config(tok.vocab_size, max_seq_len=m_seq)
    cfg.use_vocab_copy_head = True
    cfg.use_mla = bool(use_mla)
    cfg.use_hybrid_deltanet = bool(use_hybrid_deltanet)
    cfg.rope_scaling_type = str(rope_scaling_type)
    dev = _resolve_train_device(device)
    model = AIXZeroModel(cfg).to(dev)
    model.set_expert_dispatch("sparse")
    resumed_from: Optional[str] = None
    if resume_checkpoint is not None and Path(resume_checkpoint).is_file():
        model.load_state_dict(load_file(str(resume_checkpoint)), strict=False)
        resumed_from = str(resume_checkpoint)

    eff_lora = str(lora_mode or "none").lower()
    if eff_lora == "none" and bool(use_int4_lora):
        eff_lora = "int4"
    if eff_lora == "int4":
        from aix_zero.int4_quantization import apply_int4_lora, freeze_base_for_lora, quantize_aix_model_int4

        quantize_aix_model_int4(model, group_size=32)
        apply_int4_lora(model, group_size=32, rank=4, alpha=8.0)
        freeze_base_for_lora(model)
    elif eff_lora == "fp32":
        from aix_zero.int4_quantization import apply_fp32_lora

        apply_fp32_lora(model, rank=4, alpha=8.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    c_stat = corpus_jsonl.stat()
    t_stat = Path(tokenizer_path).stat()
    cache_pt = output_dir / (
        f"real_corpus_encoded_v{tok.vocab_size}_m{int(concise_max_tokens)}"
        f"_n{int(train_limit)}_p{int(pack_sequences)}_s{c_stat.st_size}_{int(c_stat.st_mtime)}_t{int(t_stat.st_mtime)}.pt"
    )
    cache_hit = False
    rng = random.Random(42)

    if cache_pt.is_file():
        encoded = torch.load(cache_pt, weights_only=False)
        cache_hit = True
    else:
        with corpus_jsonl.open("r", encoding="utf-8") as fh:
            all_rows = [json.loads(ln) for ln in fh]
        rng.shuffle(all_rows)
        rows = all_rows[: int(train_limit)]
        d_weights = domain_weights if domain_weights is not None else DEFAULT_DOMAIN_WEIGHTS
        weighted_rows: List[Dict[str, str]] = []
        for r in rows:
            w_mul = float(d_weights.get(str(r.get("domain", "")), 1.0))
            weighted_rows.append(r)
            if w_mul >= 1.5 and rng.random() < (w_mul - 1.0):
                weighted_rows.append(r)
        rows = weighted_rows
        if float(atlas_mix_ratio) > 0.0:
            n_atlas = max(1, int(len(rows) * float(atlas_mix_ratio)))
            raw_atlas = build_expertise_atlas_rows("train", count=n_atlas * 2, seed=202)
            clean_atlas = [
                ar for ar in raw_atlas
                if "<ans>proof</ans>" not in str(ar.get("completion", ""))
                and "Evaluating options gives" not in str(ar.get("completion", ""))
            ][:n_atlas]
            rows = rows + clean_atlas
            rng.shuffle(rows)

        sme_idx = _InMemorySMEIndex(sme_db_path) if Path(sme_db_path).exists() else None
        tag_ids = set(tok.encode("<think></think><ans></ans>", add_bos=False, add_eos=True))
        ans_open_id = tok.token_to_id.get("<ans>")
        ans_close_id = tok.token_to_id.get("</ans>")

        all_encoded: List[Tuple[List[int], List[int], List[float]]] = []
        concise_encoded: List[Tuple[List[int], List[int], List[float]]] = []
        cap_toks = max(64, int(concise_max_tokens)) if int(concise_max_tokens) > 0 else 768
        for r in rows:
            if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2:
                item = encode_multiturn_assistant_only(
                    r["messages"],
                    tok,
                    enable_thinking=bool(r.get("enable_thinking", False)),
                    payload_weight=float(payload_weight),
                    ans_weight=float(ans_weight),
                    max_tokens=cap_toks,
                )
            else:
                p_txt = str(r["prompt"])
                if sme_idx is not None and rng.random() < float(sme_inject_prob):
                    hit_body = sme_idx.query_top1(p_txt)
                    if hit_body:
                        p_txt = f"[SME_SHARD_CONTEXT]\n- {hit_body[:180]}\n[/SME_SHARD_CONTEXT]\n{p_txt}"
                p_ids = tok.encode(p_txt, add_bos=True, add_eos=False)[:384]
                c_ids = tok.encode(r["completion"], add_bos=False, add_eos=True)[:384]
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
                item = (p_ids + c_ids, [0] * len(p_ids) + c_ids, [0.0] * len(p_ids) + c_w)
            all_encoded.append(item)
            if len(item[0]) <= cap_toks:
                concise_encoded.append(item)

        encoded = concise_encoded if len(concise_encoded) >= max(4, int(batch_size)) else all_encoded
        encoded.sort(key=lambda t: len(t[0]))
        if bool(pack_sequences):
            encoded = _pack_encoded_sequences(encoded, cap_toks)
            encoded.sort(key=lambda t: len(t[0]))
        torch.save(encoded, cache_pt)

    # Split held-out validation blocks for best-val-loss checkpointing
    val_n = max(1, int(len(encoded) * float(val_split))) if len(encoded) >= 20 else 0
    val_encoded = encoded[-val_n:] if val_n > 0 else []
    train_encoded = encoded[:-val_n] if val_n > 0 else encoded

    trainable = [p for p in model.parameters() if p.requires_grad]
    eff_opt = str(optimizer_name or "adamw").lower()
    if eff_opt == "muon":
        from aix_zero.muon_optimizer import MuonHybridOptimizer

        opt = MuonHybridOptimizer(model, lr_adam=float(lr), lr_muon=float(lr) * 10.0, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01, foreach=True)
    n_steps = max(1, int(steps))
    accum = max(1, int(grad_accum_steps))
    warmup = max(1, int(0.10 * n_steps))
    min_lr = float(lr) * 0.05
    mb = max(1, min(int(batch_size), len(train_encoded)))
    bucket_starts = list(range(0, len(train_encoded), mb))
    short_buckets = bucket_starts[: max(1, len(bucket_starts) // 2)]
    dl_iter = None
    if bool(use_dataloader) and train_encoded:
        dl = torch.utils.data.DataLoader(
            PackedCorpusDataset(train_encoded),
            batch_size=mb,
            shuffle=True,
            collate_fn=PackedCorpusDataset.collate_fn,
        )
        dl_iter = iter(dl)
    use_amp = dev in ("cuda", "mps")

    @torch.inference_mode()
    def _eval_val_loss() -> Optional[float]:
        if not val_encoded:
            return None
        model.eval()
        v_batch = val_encoded[: min(8, len(val_encoded))]
        w = max(len(x) for x, _, _ in v_batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in v_batch], dtype=torch.long, device=dev)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in v_batch], dtype=torch.long, device=dev)
        wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in v_batch], dtype=torch.float32, device=dev)
        vl = float(model(xb, labels=yb, token_weights=wb)["loss"].detach().item())
        model.train()
        return round(vl, 6)

    best_val_loss: Optional[float] = _eval_val_loss()
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if best_val_loss is not None else None

    model.train()
    losses: List[float] = []
    tokens_processed = 0
    t_train_start = time.perf_counter()
    for s_i in range(n_steps):
        if s_i < warmup:
            cur_lr = float(lr) * float(s_i + 1) / float(warmup)
        else:
            prog = float(s_i - warmup) / float(max(1, n_steps - warmup))
            cur_lr = min_lr + 0.5 * (float(lr) - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        active_buckets = short_buckets if (bool(curriculum_ramp) and s_i < int(0.40 * n_steps)) else bucket_starts
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _a in range(accum):
            if dl_iter is not None:
                try:
                    xb, yb, wb = next(dl_iter)
                except StopIteration:
                    dl_iter = iter(dl)
                    xb, yb, wb = next(dl_iter)
                xb, yb, wb = xb.to(dev), yb.to(dev), wb.to(dev)
            else:
                b_start = rng.choice(active_buckets)
                batch = train_encoded[b_start : b_start + mb]
                w = max(len(x) for x, _, _ in batch)
                xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long, device=dev)
                yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long, device=dev)
                wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32, device=dev)
            if use_amp:
                with torch.amp.autocast(dev, dtype=torch.bfloat16):
                    out = model(xb, labels=yb, token_weights=wb)
                    loss = out["loss"]
                    if float(z_loss_weight) > 0.0 and "logits" in out:
                        mask = (yb != 0).float()
                        z = torch.logsumexp(out["logits"].float(), dim=-1)
                        loss = loss + float(z_loss_weight) * ((z * z * mask).sum() / mask.sum().clamp_min(1.0))
                    if float(mtp_weight) > 0.0 and "logits" in out and out["logits"].size(1) > 2:
                        mtp_l = torch.nn.functional.cross_entropy(
                            out["logits"][:, :-2, :].reshape(-1, out["logits"].size(-1)),
                            yb[:, 2:].reshape(-1),
                            ignore_index=0,
                        )
                        loss = loss + float(mtp_weight) * mtp_l
                    loss = loss / float(accum)
            else:
                out = model(xb, labels=yb, token_weights=wb)
                loss = out["loss"]
                if float(z_loss_weight) > 0.0 and "logits" in out:
                    mask = (yb != 0).float()
                    z = torch.logsumexp(out["logits"].float(), dim=-1)
                    loss = loss + float(z_loss_weight) * ((z * z * mask).sum() / mask.sum().clamp_min(1.0))
                if float(mtp_weight) > 0.0 and "logits" in out and out["logits"].size(1) > 2:
                    mtp_l = torch.nn.functional.cross_entropy(
                        out["logits"][:, :-2, :].reshape(-1, out["logits"].size(-1)),
                        yb[:, 2:].reshape(-1),
                        ignore_index=0,
                    )
                    loss = loss + float(mtp_weight) * mtp_l
                loss = loss / float(accum)
            loss.backward()
            step_loss += float(loss.detach().item())
            tokens_processed += int((xb != 0).sum().item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(step_loss, 6))
        if val_encoded and (s_i == n_steps - 1 or (s_i + 1) % max(1, n_steps // 2) == 0):
            vl = _eval_val_loss()
            if vl is not None and (best_val_loss is None or vl <= best_val_loss):
                best_val_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()}, strict=False)
    train_elapsed = max(1e-6, time.perf_counter() - t_train_start)

    if eff_lora == "int4":
        from aix_zero.int4_quantization import set_int4_weight_cache
        set_int4_weight_cache(model, True)

    rlvr_rep: Optional[Dict[str, Any]] = None
    if int(rlvr_steps) > 0:
        from aix_zero.expertise_atlas import build_expertise_atlas_rows

        rl_rows = build_expertise_atlas_rows("train", count=8, seed=909)
        real_rl: List[Dict[str, Any]] = []
        with corpus_jsonl.open("r", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                dom = str(r.get("domain", ""))
                if r.get("gold") and r.get("difficulty_bucket") in ("short", "medium") and dom in (
                    "real_gsm8k_worked", "real_numina_math15", "real_math_r1", "real_science_arc", "real_kodcode_verified"
                ):
                    real_rl.append({
                        "prompt": str(r["prompt"])[:280],
                        "gold": str(r["gold"]),
                        "discipline": "python" if dom == "real_kodcode_verified" else "math",
                        "kind": "python" if dom == "real_kodcode_verified" else "math",
                        "test_list": r.get("test_list", ()),
                    })
                if len(real_rl) >= 24:
                    break
        rng.shuffle(real_rl)
        rl_rows = rl_rows + real_rl[:8]
        rlvr_rep = run_real_corpus_rlvr(
            model, tok, rl_rows, max_new_tokens=48, n_samples=2, steps=int(rlvr_steps)
        )

    model_cpu = model.to("cpu") if dev != "cpu" else model
    if eff_lora == "fp32":
        from aix_zero.int4_quantization import merge_fp32_lora
        merge_fp32_lora(model_cpu)
    t_eval_start = time.perf_counter()
    eval_rep: Dict[str, Any] = {"skipped": True}
    if not bool(skip_eval):
        eval_bench = json.loads(eval_json.read_text(encoding="utf-8"))
        eval_rep = evaluate_public_benchmarks(
            model_cpu, tok, eval_bench, sme_db_path, max_per_bench=eval_per_bench,
            max_new_tokens=int(eval_max_new_tokens), best_of_n=int(eval_best_of_n),
            use_int8_kv=bool(eval_use_int8_kv),
        )
    eval_elapsed = round(time.perf_counter() - t_eval_start, 2)
    if eff_lora == "int4":
        from aix_zero.int4_quantization import set_int4_weight_cache
        set_int4_weight_cache(model_cpu, False)
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ckpt_path = Path(output_ckpt) if output_ckpt is not None else (output_dir / f"aix_zero_{tier_l}_real_corpus.safetensors")
    save_file({k: v.detach().cpu().contiguous() for k, v in model_cpu.state_dict().items()}, str(ckpt_path))
    return {
        "tier": tier_l,
        "device": dev,
        "vocab_size": tok.vocab_size,
        "max_seq_len": int(cfg.max_seq_len),
        "concise_max_tokens": int(concise_max_tokens),
        "pack_sequences": bool(pack_sequences),
        "lora_mode": eff_lora,
        "use_int4_lora": eff_lora == "int4",
        "optimizer": eff_opt,
        "z_loss_weight": float(z_loss_weight),
        "mtp_weight": float(mtp_weight),
        "cache_hit": cache_hit,
        "resumed_from": resumed_from,
        "train_rows_used": len(train_encoded),
        "val_rows_used": len(val_encoded),
        "best_val_loss": best_val_loss,
        "grad_accum_steps": accum,
        "effective_batch_size": mb * accum,
        "steps": n_steps,
        "tokens_processed": tokens_processed,
        "tokens_per_second": round(tokens_processed / train_elapsed, 2),
        "eval_seconds": eval_elapsed,
        "peak_traced_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 2),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "rlvr": rlvr_rep,
        "eval_public": eval_rep,
        "checkpoint_path": str(ckpt_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def train_best_aix_program(
    corpus_jsonl: Path,
    eval_json: Path,
    tokenizer_path: Path,
    sme_db_path: Path,
    output_dir: Path,
    *,
    tier: str = "8m",
    sft_steps: int = 30,
    lora_steps: int = 12,
    rlvr_steps: int = 2,
    eval_per_bench: int = 8,
    lora_mode: str = "fp32",
    resume_checkpoint: Optional[Path] = None,
    output_ckpt: Optional[Path] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Best-practice 3-stage AIX training program: Packed SFT -> LoRA Specialist -> RLVR -> Public Eval."""
    stage1 = train_and_eval_real_corpus(
        corpus_jsonl, eval_json, tokenizer_path, sme_db_path, output_dir,
        tier=tier, steps=int(sft_steps), grad_accum_steps=2, skip_eval=True,
        resume_checkpoint=resume_checkpoint, output_ckpt=output_ckpt, device=device,
    )
    stage2 = train_and_eval_real_corpus(
        corpus_jsonl, eval_json, tokenizer_path, sme_db_path, output_dir,
        tier=tier, steps=int(lora_steps), grad_accum_steps=2, lora_mode=lora_mode,
        rlvr_steps=int(rlvr_steps), eval_per_bench=int(eval_per_bench),
        resume_checkpoint=Path(stage1["checkpoint_path"]), output_ckpt=output_ckpt, device=device,
    )
    return {
        "program": f"3-stage (Packed SFT -> {lora_mode.upper()}-LoRA -> RLVR -> Public Eval)",
        "tier": tier,
        "stage1_sft": stage1,
        "stage2_lora_rlvr_eval": stage2,
    }


def verify_training_outcome(
    prompt: str,
    completion: str,
    *,
    discipline: str = "math",
    gold: str = "",
    test_list: Sequence[str] = (),
) -> Dict[str, Any]:
    """Track format validity separately from normalized math/ARC or isolated code execution correctness."""
    fmt_ok = "<think>" in completion and "</think>" in completion and "<ans>" in completion and "</ans>" in completion
    pred = _extract_ans(completion) if "<ans>" in completion else ""
    correct = False
    if discipline in ("python", "code"):
        if pred and test_list:
            correct = bool(verify_python_code_execution(pred, test_list))
    elif discipline == "tool":
        if pred:
            try:
                obj = json.loads(pred)
                correct = isinstance(obj, dict) and bool(obj)
            except Exception:
                correct = False
    else:
        if pred and str(gold).strip():
            correct = _normalize_math_gold(pred) == _normalize_math_gold(str(gold))
    reward = (0.5 if fmt_ok else 0.0) + (1.5 if correct else 0.0)
    return {"format_valid": fmt_ok, "correct": correct, "reward": reward, "pred": pred}


def run_real_corpus_rlvr(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int = 64,
    n_samples: int = 2,
    lr: float = 2e-4,
    steps: int = 16,
    kl_beta: float = 0.05,
    dapo: bool = True,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    dynamic_sampling: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """DAPO + Dr.GRPO group-advantage RLVR with decoupled asymmetric Clip-Higher and dynamic sampling (#901)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    model.eval()
    format_valid_n = 0
    correct_n = 0
    total_rollouts = 0
    skipped_zero_var_groups = 0
    grpo_pairs: List[Tuple[List[int], List[int], float]] = []
    fallback_positive_pairs: List[Tuple[List[int], List[int], float]] = []

    for r in rows:
        p_txt = str(r["prompt"])
        p_ids = tokenizer.encode(p_txt, add_bos=True, add_eos=False)[-320:]
        raw_comps: List[str] = []
        for s_idx in range(max(1, int(n_samples))):
            if s_idx == 0:
                g_ids = model.generate_batch_greedy([p_ids], eos_id=tokenizer.eos_id, max_new_tokens=int(max_new_tokens))[0]
            else:
                ids = list(p_ids)
                for _t in range(int(max_new_tokens)):
                    inp = torch.tensor([ids[-384:]], dtype=torch.long, device=device)
                    logits = model(inp)["logits"][:, -1, :] / 0.7
                    probs = torch.softmax(logits, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                    ids.append(nxt)
                    if nxt == tokenizer.eos_id:
                        break
                g_ids = ids[len(p_ids):]
            raw_comps.append(tokenizer.decode(g_ids, skip_special=False))

        from concurrent.futures import ThreadPoolExecutor

        def _verify_one(comp_s: str) -> Dict[str, Any]:
            return verify_training_outcome(
                p_txt,
                comp_s,
                discipline=str(r.get("discipline", "math")),
                gold=str(r.get("gold", "")),
                test_list=r.get("test_list", ()),
            )

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(raw_comps)))) as pool:
            outs = list(pool.map(_verify_one, raw_comps))
        group_cands: List[Tuple[List[int], List[int], float]] = []
        for comp, out in zip(raw_comps, outs):
            total_rollouts += 1
            if out["format_valid"]:
                format_valid_n += 1
            if out["correct"]:
                correct_n += 1
            c_ids = tokenizer.encode(comp, add_bos=False, add_eos=True)[:256]
            if c_ids:
                group_cands.append((p_ids + c_ids, [0] * len(p_ids) + c_ids, float(out["reward"])))
        if group_cands:
            rws = [c[2] for c in group_cands]
            mean_r = sum(rws) / float(len(group_cands))
            has_variance = (max(rws) - min(rws)) > 1e-6
            if dapo and dynamic_sampling and not has_variance:
                skipped_zero_var_groups += 1
                for x_ids, y_ids, rw in group_cands:
                    if rw > 0.0:
                        fallback_positive_pairs.append((x_ids, y_ids, 0.25 * rw))
            else:
                for x_ids, y_ids, rw in group_cands:
                    adv = rw - mean_r
                    if abs(adv) > 1e-6 or rw > 0.0:
                        grpo_pairs.append((x_ids, y_ids, adv if abs(adv) > 1e-6 else 0.25 * rw))

    if not grpo_pairs and fallback_positive_pairs:
        grpo_pairs = fallback_positive_pairs

    alg_name = "dapo_dr_grpo_kl" if dapo else "dr_grpo_kl"
    if not grpo_pairs:
        return {
            "algorithm": alg_name,
            "total_rollouts": total_rollouts,
            "format_valid": format_valid_n,
            "correct": correct_n,
            "skipped_zero_var_groups": skipped_zero_var_groups,
            "verified_traces": 0,
            "distill_steps": 0,
            "final_loss": None,
        }

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {
            "algorithm": alg_name,
            "total_rollouts": total_rollouts,
            "format_valid": format_valid_n,
            "correct": correct_n,
            "skipped_zero_var_groups": skipped_zero_var_groups,
            "verified_traces": len(grpo_pairs),
            "distill_steps": 0,
            "final_loss": None,
        }

    # Precompute reference completion log-probs for KL anchor
    ref_lps: List[torch.Tensor] = []
    with torch.inference_mode():
        for x_ids, y_ids, _ in grpo_pairs:
            xb = torch.tensor([x_ids], dtype=torch.long, device=device)
            yb = torch.tensor([y_ids], dtype=torch.long, device=device)
            logits = model(xb)["logits"][:, :-1, :]
            tgt = yb[:, 1:]
            lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mask = (tgt != 0).float()
            ref_lps.append(((lp * mask).sum() / mask.sum().clamp_min(1.0)).detach())

    indexed_pairs = list(zip(grpo_pairs, ref_lps))
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01, foreach=True)
    model.train()
    last_loss: Optional[float] = None
    for _s in range(max(1, int(steps))):
        batch = rng.sample(indexed_pairs, min(4, len(indexed_pairs)))
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        for (x_ids, y_ids, adv), ref_lp in batch:
            xb = torch.tensor([x_ids], dtype=torch.long, device=device)
            yb = torch.tensor([y_ids], dtype=torch.long, device=device)
            logits = model(xb)["logits"][:, :-1, :]
            tgt = yb[:, 1:]
            lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mask = (tgt != 0).float()
            cur_lp = (lp * mask).sum() / mask.sum().clamp_min(1.0)
            kl_pen = float(kl_beta) * (cur_lp - ref_lp) ** 2
            if dapo:
                ratio = torch.exp((cur_lp - ref_lp).clamp(-10.0, 10.0))
                clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_low), 1.0 + float(clip_high))
                surr = -torch.minimum(ratio * float(adv), clipped_ratio * float(adv))
                pg_loss = (surr + kl_pen) / float(len(batch))
            else:
                pg_loss = (-float(adv) * cur_lp + kl_pen) / float(len(batch))
            total_loss = total_loss + pg_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = round(float(total_loss.detach().item()), 6)
    return {
        "algorithm": alg_name,
        "total_rollouts": total_rollouts,
        "format_valid": format_valid_n,
        "correct": correct_n,
        "skipped_zero_var_groups": skipped_zero_var_groups,
        "verified_traces": len(grpo_pairs),
        "distill_steps": int(steps),
        "final_loss": last_loss,
    }


def refresh_scienceqa_corpus(
    base_corpus_jsonl: Path,
    out_corpus_jsonl: Path,
    eval_json: Path,
    *,
    per_dataset: int = 1200,
) -> Dict[str, Any]:
    """Refresh derek-thomas/ScienceQA into a separate deduplicated & decontaminated corpus."""
    from datasets import load_dataset

    eval_bench = json.loads(eval_json.read_text(encoding="utf-8"))
    all_eval_rows = [item for lst in eval_bench.values() for item in lst]
    base_rows: List[Dict[str, Any]] = []
    with base_corpus_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("source") != "derek-thomas/ScienceQA":
                base_rows.append(r)

    sci_rows: List[Dict[str, Any]] = []
    ds = load_dataset("derek-thomas/ScienceQA", "default", split="train", streaming=True).select_columns(
        ["question", "choices", "answer", "lecture", "solution"]
    )
    attempts = 0
    for row in ds:
        if len(sci_rows) >= int(per_dataset) or attempts >= int(per_dataset) * 4:
            break
        attempts += 1
        ch = row.get("choices") or []
        ans_i = int(row.get("answer", 0)) if row.get("answer") is not None else 0
        ans_txt = ch[ans_i] if 0 <= ans_i < len(ch) else str(ans_i)
        lec = f"{row.get('lecture', '')} {row.get('solution', '')}".strip()
        norm = _normalize_to_aix_row(
            f"{row.get('question', '')} Choices: {ch}", lec or ans_txt, ans_txt, "derek-thomas/ScienceQA", "real_science_qa"
        )
        if norm is not None:
            sci_rows.append(norm)

    combined = base_rows + sci_rows
    clean_rows, removed = decontaminate_rows(combined, all_eval_rows)
    eval_fps = {_norm_fp(it.get("prompt", "")) for it in all_eval_rows if it.get("prompt")}
    overlap_after = sum(1 for r in clean_rows if _norm_fp(r.get("prompt", "")) in eval_fps)
    sci_retained = sum(1 for r in clean_rows if r.get("source") == "derek-thomas/ScienceQA")
    out_corpus_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_corpus_jsonl.open("w", encoding="utf-8") as fh:
        for r in clean_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "scienceqa_raw": len(sci_rows),
        "scienceqa_retained": sci_retained,
        "dedup_or_decontaminated_removed": removed,
        "eval_overlap_after": overlap_after,
        "total_rows": len(clean_rows),
        "out_corpus_jsonl": str(out_corpus_jsonl),
    }


def run_short_format_phase(
    corpus_jsonl: Path,
    eval_json: Path,
    tokenizer_path: Path,
    sme_db_path: Path,
    output_dir: Path,
    *,
    tier: str = "8m",
    steps: int = 40,
    eval_per_bench: int = 8,
    resume_checkpoint: Optional[Path] = None,
    output_ckpt: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train on complete <=128-token examples (tagged answers + valid tool-call JSON) and measure before/after format_rate."""
    from safetensors.torch import load_file, save_file
    from aix_zero.expertise_atlas import build_expertise_atlas_rows

    tok = AIXSubwordTokenizer.load(tokenizer_path)
    cfg = build_scaled_8m_cpu_config(tok.vocab_size, max_seq_len=1024) if tier == "8m" else build_scaled_30m_config(tok.vocab_size, max_seq_len=1024)
    cfg.use_vocab_copy_head = True
    eval_bench = json.loads(eval_json.read_text(encoding="utf-8"))

    model_before = AIXZeroModel(cfg)
    if resume_checkpoint is not None and Path(resume_checkpoint).is_file():
        model_before.load_state_dict(load_file(str(resume_checkpoint)), strict=False)
    model_before.set_expert_dispatch("sparse")
    before_eval = evaluate_public_benchmarks(model_before, tok, eval_bench, sme_db_path, max_per_bench=eval_per_bench, max_new_tokens=128)

    # Build <=128-token complete dataset: short tagged corpus rows + valid JSON tool calls + compact Atlas traces
    short_rows: List[Dict[str, str]] = []
    with corpus_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if len(tok.encode(r["prompt"], add_bos=True, add_eos=False)) + len(tok.encode(r["completion"], add_bos=False, add_eos=True)) <= 128:
                short_rows.append(r)
            if len(short_rows) >= 600:
                break
    tool_examples = [
        {"prompt": "Call calculator tool for 18 * 7.", "completion": '<think>Multiply 18 by 7.</think><ans>{"tool": "calculator", "args": {"expr": "18*7"}}</ans>', "domain": "real_tool_calling"},
        {"prompt": "Call weather tool for Boston.", "completion": '<think>Query Boston weather.</think><ans>{"tool": "get_weather", "args": {"city": "Boston"}}</ans>', "domain": "real_tool_calling"},
        {"prompt": "Call search tool for AIX BPE.", "completion": '<think>Search AIX BPE docs.</think><ans>{"tool": "search", "args": {"q": "AIX BPE"}}</ans>', "domain": "real_tool_calling"},
    ]
    atlas_rows = build_expertise_atlas_rows("train", count=200, seed=seed)
    all_fmt = short_rows + tool_examples * 20 + atlas_rows
    fmt_jsonl = output_dir / "short_format_128_corpus.jsonl"
    fmt_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with fmt_jsonl.open("w", encoding="utf-8") as fh:
        for r in all_fmt:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_rep = train_and_eval_real_corpus(
        fmt_jsonl, eval_json, tokenizer_path, sme_db_path, output_dir,
        tier=tier, steps=int(steps), grad_accum_steps=2, concise_max_tokens=128,
        pack_sequences=False, curriculum_ramp=False, atlas_mix_ratio=0.0,
        eval_per_bench=eval_per_bench, eval_max_new_tokens=128,
        resume_checkpoint=resume_checkpoint, output_ckpt=output_ckpt,
    )
    return {
        "short_rows_128": len(short_rows),
        "tool_json_rows": len(tool_examples) * 20,
        "atlas_rows": len(atlas_rows),
        "before_eval": before_eval,
        "after_train": train_rep,
    }


def run_annealing_swa_phase(
    corpus_jsonl: Path,
    eval_json: Path,
    tokenizer_path: Path,
    sme_db_path: Path,
    output_dir: Path,
    *,
    tier: str = "8m",
    steps_per_segment: int = 20,
    n_segments: int = 3,
    lr: float = 2e-4,
    resume_checkpoint: Optional[Path] = None,
    output_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    """OLMo-2/SmolLM3-style high-purity math/code/science annealing with SWA checkpoint averaging (#903)."""
    from safetensors.torch import load_file, save_file

    pure_domains = {
        "real_kodcode_verified",
        "real_numina_math15",
        "real_math_r1",
        "real_gsm8k_worked",
        "real_science_arc",
        "real_science_qa",
    }
    pure_rows: List[Dict[str, Any]] = []
    with corpus_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if str(r.get("domain", "")) in pure_domains:
                pure_rows.append(r)
    anneal_jsonl = output_dir / "annealing_pure_corpus.jsonl"
    anneal_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with anneal_jsonl.open("w", encoding="utf-8") as fh:
        for r in pure_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    seg_states: List[Dict[str, torch.Tensor]] = []
    cur_ckpt = resume_checkpoint
    seg_reports: List[Dict[str, Any]] = []
    for seg_i in range(max(1, int(n_segments))):
        seg_lr = float(lr) * (0.5 ** seg_i)
        seg_ckpt = output_dir / f"_anneal_seg_{seg_i}.safetensors"
        rep = train_and_eval_real_corpus(
            anneal_jsonl, eval_json, tokenizer_path, sme_db_path, output_dir,
            tier=tier, steps=int(steps_per_segment), grad_accum_steps=2, lr=seg_lr,
            skip_eval=True, curriculum_ramp=False, atlas_mix_ratio=0.1,
            resume_checkpoint=cur_ckpt, output_ckpt=seg_ckpt,
        )
        seg_reports.append({"segment": seg_i, "lr": seg_lr, "best_val_loss": rep["best_val_loss"], "final_loss": rep["final_loss"]})
        seg_states.append(load_file(str(seg_ckpt)))
        cur_ckpt = seg_ckpt

    swa_state: Dict[str, torch.Tensor] = {}
    for k in seg_states[0]:
        if seg_states[0][k].is_floating_point():
            swa_state[k] = sum(st[k].float() for st in seg_states) / float(len(seg_states))
            swa_state[k] = swa_state[k].to(seg_states[0][k].dtype).contiguous()
        else:
            swa_state[k] = seg_states[-1][k].contiguous()
    final_ckpt = Path(output_ckpt) if output_ckpt is not None else (output_dir / f"aix_zero_{tier}_swa.safetensors")
    save_file(swa_state, str(final_ckpt))
    return {
        "pure_rows": len(pure_rows),
        "segments": seg_reports,
        "swa_checkpoints_averaged": len(seg_states),
        "checkpoint_path": str(final_ckpt),
    }


def run_simpo_preference_stage(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    pairs: Sequence[Dict[str, str]],
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_weight: float = 0.1,
    lr: float = 2e-4,
    steps: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Reference-free SimPO preference optimization with SFT NLL anchor over (prompt, chosen, rejected) triplets."""
    import torch.nn.functional as F

    if not pairs:
        return {"steps": 0, "initial_loss": None, "final_loss": None, "margin_acc": 0.0}
    rng = random.Random(seed)
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {"steps": 0, "initial_loss": None, "final_loss": None, "margin_acc": 0.0}

    encoded_pairs: List[Tuple[List[int], List[int], List[int]]] = []
    for item in pairs:
        p_ids = tokenizer.encode(str(item["prompt"]), add_bos=True, add_eos=False)[-256:]
        w_ids = tokenizer.encode(str(item["chosen"]), add_bos=False, add_eos=True)[:128]
        l_ids = tokenizer.encode(str(item["rejected"]), add_bos=False, add_eos=True)[:128]
        if w_ids and l_ids:
            encoded_pairs.append((p_ids, w_ids, l_ids))
    if not encoded_pairs:
        return {"steps": 0, "initial_loss": None, "final_loss": None, "margin_acc": 0.0}

    def _avg_logp(p_ids: List[int], c_ids: List[int]) -> torch.Tensor:
        full = p_ids + c_ids
        xb = torch.tensor([full], dtype=torch.long, device=device)
        logits = model(xb)["logits"][:, len(p_ids) - 1 : len(full) - 1, :]
        tgt = torch.tensor([c_ids], dtype=torch.long, device=device)
        lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return lp.mean()

    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01, foreach=True)
    model.train()
    losses: List[float] = []
    margins_ok = 0
    for _ in range(max(1, int(steps))):
        batch = rng.sample(encoded_pairs, min(4, len(encoded_pairs)))
        opt.zero_grad(set_to_none=True)
        step_loss = torch.tensor(0.0, device=device)
        for p_ids, w_ids, l_ids in batch:
            lw = _avg_logp(p_ids, w_ids)
            ll = _avg_logp(p_ids, l_ids)
            scaled_margin = float(beta) * (lw - ll) - float(gamma)
            if float(lw.detach().item()) > float(ll.detach().item()):
                margins_ok += 1
            nll_anchor = -float(nll_weight) * lw if float(nll_weight) > 0.0 else 0.0
            step_loss = step_loss + (-F.logsigmoid(scaled_margin) + nll_anchor) / float(len(batch))
        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(float(step_loss.detach().item()), 6))
    return {
        "algorithm": "simpo",
        "steps": len(losses),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "margin_acc": round(margins_ok / max(1, len(losses) * min(4, len(encoded_pairs))), 4),
    }


def run_gkd_on_policy_stage(
    student: AIXZeroModel,
    teacher: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 48,
    lr: float = 2e-4,
    steps: int = 10,
    reverse_kl_weight: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """On-policy Generalized Knowledge Distillation (GKD): student rollouts scored by teacher logits."""
    import torch.nn.functional as F

    if not prompts:
        return {"steps": 0, "initial_loss": None, "final_loss": None}
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(student.parameters()).device
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    trainable = [p for p in student.parameters() if p.requires_grad]
    if not trainable:
        return {"steps": 0, "initial_loss": None, "final_loss": None}

    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01, foreach=True)
    losses: List[float] = []
    for _ in range(max(1, int(steps))):
        p_txt = rng.choice(list(prompts))
        p_ids = tokenizer.encode(str(p_txt), add_bos=True, add_eos=False)[-256:]
        student.eval()
        with torch.inference_mode():
            g_ids = student.generate_batch_greedy([p_ids], eos_id=tokenizer.eos_id, max_new_tokens=int(max_new_tokens))[0]
        if not g_ids:
            continue
        full = torch.tensor([p_ids + g_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            t_logits = teacher(full)["logits"][:, len(p_ids) - 1 : -1, :]
        student.train()
        opt.zero_grad(set_to_none=True)
        s_logits = student(full)["logits"][:, len(p_ids) - 1 : -1, :]
        s_logp = F.log_softmax(s_logits, dim=-1)
        t_logp = F.log_softmax(t_logits, dim=-1)
        s_p = s_logp.exp()
        t_p = t_logp.exp()
        fwd_kl = (t_p * (t_logp - s_logp)).sum(dim=-1).mean()
        rev_kl = (s_p * (s_logp - t_logp)).sum(dim=-1).mean()
        loss = (1.0 - float(reverse_kl_weight)) * fwd_kl + float(reverse_kl_weight) * rev_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(round(float(loss.detach().item()), 6))
    return {
        "algorithm": "gkd_on_policy",
        "steps": len(losses),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
    }


def run_curriculum_length_ramp(
    corpus_jsonl: Path,
    eval_json: Path,
    tokenizer_path: Path,
    sme_db_path: Path,
    output_dir: Path,
    *,
    tier: str = "37m",
    length_stages: Sequence[int] = (256, 512, 1024),
    steps_per_stage: int = 20,
    max_seq_len: int = 2048,
    optimizer_name: str = "muon",
    mtp_weight: float = 0.05,
    resume_checkpoint: Optional[Path] = None,
    output_ckpt: Optional[Path] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Progressive context-window curriculum (256 -> 512 -> 1024 -> 2048) over long math/code traces."""
    cur_ckpt = resume_checkpoint
    stages_rep: List[Dict[str, Any]] = []
    for idx, cap in enumerate(length_stages):
        st_ckpt = output_ckpt if (output_ckpt is not None and idx == len(length_stages) - 1) else (output_dir / f"_ramp_{tier}_{cap}.safetensors")
        rep = train_and_eval_real_corpus(
            corpus_jsonl, eval_json, tokenizer_path, sme_db_path, output_dir,
            tier=tier, steps=int(steps_per_stage), grad_accum_steps=2,
            max_seq_len=max(int(max_seq_len), int(cap)), concise_max_tokens=int(cap),
            optimizer_name=optimizer_name, mtp_weight=float(mtp_weight),
            skip_eval=True, resume_checkpoint=cur_ckpt, output_ckpt=st_ckpt, device=device,
        )
        stages_rep.append({
            "concise_max_tokens": int(cap),
            "train_rows_used": rep["train_rows_used"],
            "best_val_loss": rep["best_val_loss"],
            "tokens_processed": rep["tokens_processed"],
            "tokens_per_second": rep["tokens_per_second"],
        })
        cur_ckpt = st_ckpt
    return {
        "tier": tier,
        "max_seq_len": int(max_seq_len),
        "stages": stages_rep,
        "checkpoint_path": str(cur_ckpt),
    }


def cache_ollama_gkd_corpus(
    prompts: Sequence[str],
    out_jsonl: Path,
    *,
    ollama_model: str = "deepseek-r1:1.5b",
    max_new_tokens: int = 96,
    timeout_sec: int = 90,
) -> Dict[str, Any]:
    """Pre-generate and cache Ollama teacher traces offline so training cycles don't contend CPU."""
    import urllib.request

    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cached_rows: List[Dict[str, str]] = []
    for p_txt in prompts:
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({
                    "model": ollama_model,
                    "prompt": str(p_txt),
                    "think": False,
                    "stream": False,
                    "options": {"num_predict": int(max_new_tokens), "temperature": 0.2},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=int(timeout_sec)) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            ans = str(body.get("response", "")).strip()
            th = str(body.get("thinking", "")).strip()
            if not ans and th:
                ans = f"<think>{th}</think>"
            elif ans and th and "<think>" not in ans:
                ans = f"<think>{th}</think><ans>{ans}</ans>"
            if ans:
                cached_rows.append({"prompt": str(p_txt), "response": ans, "model": ollama_model})
        except Exception:
            continue
    if cached_rows:
        with out_p.open("w", encoding="utf-8") as fh:
            for r in cached_rows:
                fh.write(json.dumps(r) + "\n")
    return {"cached_pairs": len(cached_rows), "cache_jsonl": str(out_p), "teacher_model": ollama_model}


def run_ollama_gkd_stage(
    student: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    prompts: Sequence[str],
    *,
    ollama_model: str = "deepseek-r1:1.5b",
    max_new_tokens: int = 96,
    lr: float = 2e-4,
    steps: int = 8,
    timeout_sec: int = 60,
    cache_jsonl: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Query a local Ollama teacher model (or replay cached JSONL) and distill into AIX student."""
    import urllib.request

    teacher_pairs: List[Tuple[List[int], List[int], List[float]]] = []
    if cache_jsonl is not None and Path(cache_jsonl).is_file():
        with Path(cache_jsonl).open("r", encoding="utf-8") as fh:
            for ln in fh:
                try:
                    d = json.loads(ln)
                    ans = str(d.get("response", "")).strip()
                    p_s = str(d.get("prompt", "")).strip()
                    if ans and p_s:
                        x_i, y_i, w_i = encode_multiturn_assistant_only(
                            [{"role": "user", "content": p_s}, {"role": "assistant", "content": ans}],
                            tokenizer,
                            enable_thinking=("<think>" in ans),
                        )
                        teacher_pairs.append((x_i, y_i, w_i))
                except Exception:
                    continue
    if not teacher_pairs:
        for p_txt in list(prompts)[: max(4, int(steps))]:
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=json.dumps({
                        "model": ollama_model,
                        "prompt": str(p_txt),
                        "think": False,
                        "stream": False,
                        "options": {"num_predict": int(max_new_tokens), "temperature": 0.2},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=int(timeout_sec)) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                ans = str(body.get("response", "")).strip()
                th = str(body.get("thinking", "")).strip()
                if not ans and th:
                    ans = f"<think>{th}</think>"
                elif ans and th and "<think>" not in ans:
                    ans = f"<think>{th}</think><ans>{ans}</ans>"
                if ans:
                    x_i, y_i, w_i = encode_multiturn_assistant_only(
                        [{"role": "user", "content": str(p_txt)}, {"role": "assistant", "content": ans}],
                        tokenizer,
                        enable_thinking=("<think>" in ans),
                    )
                    teacher_pairs.append((x_i, y_i, w_i))
            except Exception:
                continue

    if not teacher_pairs:
        return {"status": "ollama_unavailable_or_empty", "teacher_model": ollama_model, "distilled_pairs": 0, "final_loss": None}

    rng = random.Random(seed)
    device = next(student.parameters()).device
    trainable = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01, foreach=True)
    student.train()
    last_loss: Optional[float] = None
    for _ in range(max(1, int(steps))):
        batch = rng.sample(teacher_pairs, min(2, len(teacher_pairs)))
        w = max(len(x) for x, _, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long, device=device)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long, device=device)
        wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32, device=device)
        opt.zero_grad(set_to_none=True)
        loss = student(xb, labels=yb, token_weights=wb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = round(float(loss.detach().item()), 6)
    return {"status": "ok", "teacher_model": ollama_model, "distilled_pairs": len(teacher_pairs), "final_loss": last_loss}


class PackedCorpusDataset(torch.utils.data.Dataset):
    """Map-style Dataset over packed (x, y, w) sequences for PyTorch DataLoader prefetching."""

    def __init__(self, encoded: Sequence[Tuple[List[int], List[int], List[float]]]) -> None:
        self.encoded = list(encoded)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int], List[float]]:
        return self.encoded[idx]

    @staticmethod
    def collate_fn(batch: Sequence[Tuple[List[int], List[int], List[float]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = max(len(x) for x, _, _ in batch)
        xb = torch.tensor([x + [0] * (w - len(x)) for x, _, _ in batch], dtype=torch.long)
        yb = torch.tensor([y + [0] * (w - len(y)) for _, y, _ in batch], dtype=torch.long)
        wb = torch.tensor([tw + [0.0] * (w - len(tw)) for _, _, tw in batch], dtype=torch.float32)
        return xb, yb, wb


def wrap_ddp_if_distributed(model: torch.nn.Module) -> torch.nn.Module:
    """Wrap model in DistributedDataParallel when launched under torchrun (RANK/WORLD_SIZE), else no-op."""
    import os

    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.distributed.is_available():
        if not torch.distributed.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            torch.distributed.init_process_group(backend=backend)
        return torch.nn.parallel.DistributedDataParallel(model)
    return model


def merge_checkpoints_ties_dare(
    base_ckpt: Path,
    specialist_ckpts: Sequence[Path],
    output_ckpt: Path,
    *,
    density: float = 0.5,
    weights: Optional[Sequence[float]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """TIES/DARE parameter-delta trimming and sign-consensus merging across specialist checkpoints."""
    from safetensors.torch import load_file, save_file

    base_st = load_file(str(base_ckpt))
    spec_sts = [load_file(str(p)) for p in specialist_ckpts]
    w_list = list(weights) if weights is not None else [1.0 / max(1, len(spec_sts))] * len(spec_sts)
    gen = torch.Generator().manual_seed(int(seed))
    keep_p = max(0.05, min(1.0, float(density)))
    merged: Dict[str, torch.Tensor] = {}

    for k, base_t in base_st.items():
        if not base_t.is_floating_point() or any(k not in st or st[k].shape != base_t.shape for st in spec_sts):
            merged[k] = base_t.contiguous()
            continue
        deltas = []
        for st, w_i in zip(spec_sts, w_list):
            d = (st[k].float() - base_t.float()) * float(w_i)
            if keep_p < 1.0:
                mask = torch.bernoulli(torch.full_like(d, keep_p), generator=gen)
                d = (d * mask) / keep_p
            deltas.append(d)
        stacked = torch.stack(deltas, dim=0)
        consensus_sign = torch.sign(stacked.sum(dim=0))
        aligned = torch.where(torch.sign(stacked) == consensus_sign.unsqueeze(0), stacked, torch.zeros_like(stacked))
        merged[k] = (base_t.float() + aligned.sum(dim=0)).to(base_t.dtype).contiguous()

    Path(output_ckpt).parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_ckpt))
    return {
        "base_ckpt": str(base_ckpt),
        "merged_specialists": [str(p) for p in specialist_ckpts],
        "density": keep_p,
        "output_ckpt": str(output_ckpt),
        "tensors": len(merged),
    }


def swa_average_checkpoints(
    ckpt_paths: Sequence[Path],
    output_ckpt: Path,
) -> Dict[str, Any]:
    """Stochastic Weight Averaging (SWA) across top non-regressing checkpoints."""
    from safetensors.torch import load_file, save_file

    valid = [Path(p) for p in ckpt_paths if Path(p).is_file()]
    if not valid:
        raise ValueError("No valid checkpoints supplied for SWA averaging")
    sts = [load_file(str(p)) for p in valid]
    avg: Dict[str, torch.Tensor] = {}
    n = float(len(sts))
    for k, t0 in sts[0].items():
        if not t0.is_floating_point() or any(k not in st or st[k].shape != t0.shape for st in sts[1:]):
            avg[k] = t0.contiguous()
            continue
        acc = sum(st[k].float() for st in sts) / n
        avg[k] = acc.to(t0.dtype).contiguous()
    Path(output_ckpt).parent.mkdir(parents=True, exist_ok=True)
    save_file(avg, str(output_ckpt))
    return {"averaged_checkpoints": [str(p) for p in valid], "output_ckpt": str(output_ckpt), "tensors": len(avg)}


@torch.inference_mode()
def generate_mcts_prm_best(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    prompt_ids: Sequence[int],
    *,
    depth: int = 2,
    branch_factor: int = 2,
    chunk_tokens: int = 24,
    temperature: float = 0.7,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bounded test-time MCTS + value_head PRM tree search over candidate reasoning chunks."""
    import math

    torch.manual_seed(seed)
    device = next(model.parameters()).device
    model.eval()
    eos_id = int(tokenizer.eos_id)
    # Each node: (token_ids, visits, total_value)
    frontier: List[Tuple[List[int], int, float]] = [(list(prompt_ids), 1, 0.0)]
    best_seq: List[int] = list(prompt_ids)
    best_val = -1e9
    expansions = 0

    for _d in range(max(1, int(depth))):
        next_frontier: List[Tuple[List[int], int, float]] = []
        # Select top node by UCB1
        parent_visits = sum(n[1] for n in frontier)
        scored_parent = sorted(
            frontier,
            key=lambda n: (n[2] / max(1, n[1])) + 0.5 * math.sqrt(math.log(max(1, parent_visits)) / max(1, n[1])),
            reverse=True,
        )
        base_seq = scored_parent[0][0]
        bf = max(1, int(branch_factor))
        inp0 = torch.tensor([base_seq[-384:]], dtype=torch.long, device=device)
        res0, kv0 = model.forward_step_cached(inp0)

        def _tile_kv_mcts(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.repeat(bf, *([1] * (obj.ndim - 1))) if (obj.ndim >= 1 and obj.shape[0] == 1) else obj
            if isinstance(obj, dict):
                return {k: _tile_kv_mcts(v) for k, v in obj.items()}
            if isinstance(obj, tuple):
                return tuple(_tile_kv_mcts(v) for v in obj)
            if isinstance(obj, list):
                return [_tile_kv_mcts(v) for v in obj]
            return obj

        past_kv = _tile_kv_mcts(kv0) if bf > 1 else kv0
        step_logits = res0["logits"][:, -1, :].repeat(bf, 1) if bf > 1 else res0["logits"][:, -1, :]
        branch_seqs: List[List[int]] = [list(base_seq) for _ in range(bf)]
        branch_fin = [False] * bf
        branch_vals = [0.0] * bf
        for _t in range(max(1, int(chunk_tokens))):
            if all(branch_fin):
                break
            nxt_ids: List[int] = []
            for b_idx in range(bf):
                if branch_fin[b_idx]:
                    nxt_ids.append(eos_id)
                    continue
                if b_idx == 0 and _d == 0:
                    nxt = int(torch.argmax(step_logits[b_idx], dim=-1).item())
                else:
                    probs = torch.softmax(step_logits[b_idx] / max(1e-3, float(temperature)), dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                branch_seqs[b_idx].append(nxt)
                if nxt == eos_id:
                    branch_fin[b_idx] = True
                nxt_ids.append(nxt)
            if _t + 1 >= max(1, int(chunk_tokens)) or all(branch_fin):
                # Capture value_pred from final step
                st_t = torch.tensor(nxt_ids, dtype=torch.long, device=device).unsqueeze(1)
                v_res, _ = model.forward_step_cached(st_t, past_key_values=past_kv)
                v_vec = v_res["value_pred"].reshape(-1).tolist()
                branch_vals = [float(v) for v in v_vec]
                break
            st_t = torch.tensor(nxt_ids, dtype=torch.long, device=device).unsqueeze(1)
            res_s, past_kv = model.forward_step_cached(st_t, past_key_values=past_kv)
            step_logits = res_s["logits"][:, -1, :]

        expansions += bf
        for b_idx in range(bf):
            prm_val = branch_vals[b_idx]
            next_frontier.append((branch_seqs[b_idx], 1, prm_val))
            if prm_val > best_val:
                best_val = prm_val
                best_seq = branch_seqs[b_idx]
        frontier = next_frontier

    comp_ids = best_seq[len(prompt_ids) :]
    return {
        "completion_ids": comp_ids,
        "completion_text": tokenizer.decode(comp_ids, skip_special=False),
        "best_prm_value": round(best_val, 5),
        "expansions": expansions,
    }


def train_vapo_prm_rlvr(
    model: AIXZeroModel,
    tokenizer: AIXSubwordTokenizer,
    rows: Sequence[Dict[str, Any]],
    *,
    max_new_tokens: int = 48,
    n_samples: int = 2,
    lr: float = 2e-4,
    steps: int = 8,
    value_coef: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """VAPO-style Value-Augmented Policy Optimization training value_head as a step/outcome PRM."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    model.eval()
    samples: List[Tuple[List[int], List[int], float]] = []
    for r in rows:
        p_txt = str(r["prompt"])
        p_ids = tokenizer.encode(p_txt, add_bos=True, add_eos=False)[-320:]
        for s_idx in range(max(1, int(n_samples))):
            if s_idx == 0:
                g_ids = model.generate_batch_greedy([p_ids], eos_id=tokenizer.eos_id, max_new_tokens=int(max_new_tokens))[0]
            else:
                ids = list(p_ids)
                for _t in range(int(max_new_tokens)):
                    logits = model(torch.tensor([ids[-384:]], dtype=torch.long, device=device))["logits"][:, -1, :] / 0.7
                    nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
                    ids.append(nxt)
                    if nxt == tokenizer.eos_id:
                        break
                g_ids = ids[len(p_ids) :]
            comp_s = tokenizer.decode(g_ids, skip_special=False)
            out = verify_training_outcome(
                p_txt, comp_s, discipline=str(r.get("discipline", "math")), gold=str(r.get("gold", "")), test_list=r.get("test_list", ())
            )
            c_ids = tokenizer.encode(comp_s, add_bos=False, add_eos=True)[:256]
            if c_ids:
                samples.append((p_ids + c_ids, [0] * len(p_ids) + c_ids, float(out["reward"])))
    if not samples:
        return {"algorithm": "vapo_prm_rlvr", "steps": 0, "final_loss": None}
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=0.01)
    model.train()
    last_loss = 0.0
    for _s in range(max(1, int(steps))):
        batch = rng.sample(samples, min(4, len(samples)))
        opt.zero_grad(set_to_none=True)
        tot = torch.tensor(0.0, device=device)
        for x_ids, y_ids, rw in batch:
            xb = torch.tensor([x_ids], dtype=torch.long, device=device)
            yb = torch.tensor([y_ids], dtype=torch.long, device=device)
            res = model(xb)
            logits = res["logits"][:, :-1, :]
            tgt = yb[:, 1:]
            lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mask = (tgt != 0).float()
            cur_lp = (lp * mask).sum() / mask.sum().clamp_min(1.0)
            v_pred = res["value_pred"].reshape(-1).mean()
            adv = float(rw) - float(v_pred.detach().item())
            v_loss = (v_pred - float(rw)) ** 2
            tot = tot + (-adv * cur_lp + float(value_coef) * v_loss) / float(len(batch))
        tot.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = round(float(tot.detach().item()), 6)
    return {"algorithm": "vapo_prm_rlvr", "samples": len(samples), "steps": int(steps), "final_loss": last_loss}


def compress_equation_cot(completion: str) -> str:
    """Compress verbose math <think> prose to dense equation lines for Symbolic ALU alignment."""
    s = str(completion)
    m_th = re.search(r"<think>(.*?)</think>", s, re.DOTALL)
    m_ans = re.search(r"<ans>(.*?)</ans>", s, re.DOTALL)
    if not m_th or not m_ans:
        return s
    th_body = m_th.group(1)
    ans_body = m_ans.group(1).strip()
    eq_parts = re.findall(r"([0-9.\(\)\s+\-*/^]+=[^;\n.]+)", th_body)
    if eq_parts:
        compact_th = "; ".join(p.strip() for p in eq_parts[:5])
    else:
        lines = [ln.strip() for ln in re.split(r"[\n.;]+", th_body) if any(op in ln for op in ("=", "+", "-", "*", "/"))]
        compact_th = "; ".join(lines[:4]) if lines else th_body.strip()[:120]
    return f"<think>{compact_th}</think><ans>{ans_body}</ans>"


def build_high_signal_sft_rows(
    corpus_jsonl: Path,
    *,
    max_rows: int = 1200,
) -> List[Dict[str, Any]]:
    """Build equation-compressed math + AST-verified Python + clean ScienceQA/ARC SFT rows."""
    import ast as _ast

    out: List[Dict[str, Any]] = []
    with Path(corpus_jsonl).open("r", encoding="utf-8") as fh:
        for ln in fh:
            d = json.loads(ln)
            src = str(d.get("source", "")).lower()
            p_txt = str(d.get("prompt", "")).strip()
            c_txt = str(d.get("completion", "")).strip()
            if not p_txt or not c_txt or len(p_txt) + len(c_txt) > 950:
                continue
            if any(k in src for k in ("gsm8k", "numina", "openr1")):
                c_comp = compress_equation_cot(c_txt)
                out.append({"prompt": p_txt, "completion": c_comp, "source": src, "discipline": "math"})
            elif any(k in src for k in ("kodcode", "opencode")):
                ans_code = _extract_ans(c_txt) if "<ans>" in c_txt else ""
                if ans_code:
                    try:
                        _ast.parse(ans_code, mode="exec")
                        out.append({"prompt": p_txt, "completion": c_txt, "source": src, "discipline": "code"})
                    except Exception:
                        continue
            elif any(k in src for k in ("scienceqa", "ai2_arc")):
                out.append({"prompt": p_txt, "completion": c_txt, "source": src, "discipline": "arc"})
            if len(out) >= int(max_rows):
                break
    return out

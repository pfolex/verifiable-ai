"""Scaled 30M+ Parameter AIXZero Pretraining & Checkpoint Export (non-destructive to v11)."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

from safetensors.torch import save_file
import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.benchmark_baseline import load_v11
from aix_zero.bpe_tokenizer import build_default_bpe_tokenizer
from aix_zero.meta_ai_autopilot import build_meta_ai_self_improvement_curriculum
from aix_zero.tokenizer import build_v11_tokenizer


def build_tiny_ci_config(vocab_size: int, *, max_seq_len: int = 512) -> AIXZeroConfig:
    """Return a fast ~250K-parameter `AIXZeroConfig` for CI smoke tests (#627)."""
    return AIXZeroConfig(
        vocab_size=int(vocab_size),
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=192,
        n_encoder_layers=1,
        n_recurrent_steps=2,
        n_decoder_layers=1,
        max_seq_len=int(max_seq_len),
        use_moe=True,
        use_shared_expert=True,
        n_experts=4,
        moe_top_k=2,
        use_memory_bank=True,
        n_memory_slots=4,
        use_prompt_pointer=True,
        pointer_temperature=0.35,
        use_key_ngram_conv=True,
    )


def build_scaled_8m_cpu_config(vocab_size: int, *, max_seq_len: int = 1024) -> AIXZeroConfig:
    """Return a CPU-friendly ~7.8M physical-parameter `AIXZeroConfig` (10x larger than 817K v11)."""
    return AIXZeroConfig(
        vocab_size=int(vocab_size),
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        d_ff=768,
        n_encoder_layers=3,
        n_recurrent_steps=3,
        n_decoder_layers=3,
        max_seq_len=int(max_seq_len),
        use_moe=True,
        use_shared_expert=True,
        n_experts=4,
        moe_top_k=2,
        use_memory_bank=True,
        n_memory_slots=8,
        use_prompt_pointer=True,
        pointer_temperature=0.35,
        use_key_ngram_conv=True,
    )


def build_scaled_30m_config(vocab_size: int, *, max_seq_len: int = 2048) -> AIXZeroConfig:
    """Return a >30M physical-parameter `AIXZeroConfig` (36.6M params at vocab_size=134)."""
    return AIXZeroConfig(
        vocab_size=int(vocab_size),
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1536,
        n_encoder_layers=4,
        n_recurrent_steps=4,
        n_decoder_layers=4,
        max_seq_len=int(max_seq_len),
        use_moe=True,
        use_shared_expert=True,
        n_experts=6,
        moe_top_k=2,
        use_memory_bank=True,
        n_memory_slots=8,
        use_prompt_pointer=True,
        pointer_temperature=0.35,
        use_key_ngram_conv=True,
    )


def build_scaled_100m_moe_config(vocab_size: int, *, max_seq_len: int = 2048) -> AIXZeroConfig:
    """Return a >100M physical-parameter sparse-MoE `AIXZeroConfig` (16 experts, top-2 active)."""
    return AIXZeroConfig(
        vocab_size=int(vocab_size),
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_encoder_layers=2,
        n_recurrent_steps=3,
        n_decoder_layers=4,
        max_seq_len=int(max_seq_len),
        use_moe=True,
        use_shared_expert=True,
        n_experts=16,
        moe_top_k=2,
        use_memory_bank=True,
        n_memory_slots=16,
        use_prompt_pointer=True,
        pointer_temperature=0.35,
        use_key_ngram_conv=True,
    )


def build_scaled_1t_moe_config(vocab_size: int = 32768, *, max_seq_len: int = 32768) -> AIXZeroConfig:
    """Return a >1T physical-parameter sparse-MoE `AIXZeroConfig` (512 experts, top-4 active)."""
    return AIXZeroConfig(
        vocab_size=int(vocab_size),
        d_model=16384,
        n_heads=128,
        n_kv_heads=16,
        d_ff=65536,
        n_encoder_layers=32,
        n_recurrent_steps=8,
        n_decoder_layers=32,
        max_seq_len=int(max_seq_len),
        use_moe=True,
        use_shared_expert=True,
        n_experts=512,
        moe_top_k=4,
        use_memory_bank=True,
        n_memory_slots=32,
        use_prompt_pointer=True,
        pointer_temperature=0.35,
        use_key_ngram_conv=True,
        attention_window=512,
    )


def estimate_model_storage_gb(total_parameters: int, active_parameters: int) -> Dict[str, float]:
    """Estimate fp32, fp16, and int4 storage footprints in GB for large-scale configs."""
    gb = float(1024 ** 3)
    return {
        "fp32_gb": round((total_parameters * 4.0) / gb, 2),
        "fp16_gb": round((total_parameters * 2.0) / gb, 2),
        "int4_gb": round((total_parameters * 0.5) / gb, 2),
        "active_int4_gb": round((active_parameters * 0.5) / gb, 2),
    }


def iter_streaming_jsonl_corpus(
    paths: Sequence[Path],
    *,
    max_items: Optional[int] = None,
) -> Iterator[Dict[str, str]]:
    """Stream `prompt`/`completion` or raw `text` records from `.jsonl` shards without loading all files into RAM."""
    yielded = 0
    for p in paths:
        fpath = Path(p)
        if not fpath.is_file():
            continue
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "prompt" in row and "completion" in row:
                    yield {"prompt": str(row["prompt"]), "completion": str(row["completion"])}
                elif "prompt" in row and "target" in row:
                    yield {"prompt": str(row["prompt"]), "completion": f"<ans>{row['target']}</ans>"}
                elif "text" in row:
                    yield {"prompt": "", "completion": str(row["text"])}
                else:
                    continue
                yielded += 1
                if max_items is not None and yielded >= int(max_items):
                    return


def _build_disjoint_english_math_rows(count: int = 32) -> List[Dict[str, str]]:
    """Generate disjoint English arithmetic word problems with <think>/<ans> traces (#486)."""
    rows: List[Dict[str, str]] = []
    for i in range(int(count)):
        a = 4 + (i % 9)
        b = 2 + ((i * 3) % 7)
        c = 1 + (i % 5)
        total = a * b + c
        rows.append({
            "prompt": f"A workshop packs {a} boxes with {b} tools each and adds {c} spare tools. How many tools in total?",
            "completion": f"<think>{a}*{b}={a*b};{a*b}+{c}={total}</think><ans>{total}</ans>",
        })
    return rows


def select_training_device(preferred: str = "auto") -> torch.device:
    """Select CUDA, Apple Silicon MPS, or multi-threaded CPU (#497)."""
    pref = str(preferred).lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        cpu_threads = max(1, min(8, os.cpu_count() or 4))
        torch.set_num_threads(cpu_threads)
        return torch.device("cpu")
    return torch.device(pref)


def _build_hf_train_split_rows(arc_limit: int = 80, gsm_limit: int = 60) -> List[Dict[str, str]]:
    """Load strictly `train`-split ARC-Easy and GSM8K examples via `datasets` (never test/validation, #486)."""
    rows: List[Dict[str, str]] = []
    try:
        from datasets import load_dataset
        arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"train[:{int(arc_limit)}]")
        for ex in arc_ds:
            q = str(ex.get("question", "")).strip()
            choices = ex.get("choices", {})
            labels = choices.get("label", [])
            texts = choices.get("text", [])
            ans_key = str(ex.get("answerKey", "")).strip()
            ans_txt = next((t for l, t in zip(labels, texts) if str(l) == ans_key), ans_key)
            if q and ans_txt:
                rows.append({
                    "prompt": f"Question: {q}\nAnswer:",
                    "completion": f" {ans_txt}",
                })
    except Exception:
        pass
    try:
        from datasets import load_dataset
        gsm_ds = load_dataset("openai/gsm8k", "main", split=f"train[:{int(gsm_limit)}]")
        for ex in gsm_ds:
            q = str(ex.get("question", "")).strip()
            a = str(ex.get("answer", "")).strip()
            if q and "####" in a:
                cot, final = a.split("####", 1)
                rows.append({
                    "prompt": f"Question: {q}\nAnswer:",
                    "completion": f"<think>{cot.strip()}</think><ans>{final.strip()}</ans>",
                })
    except Exception:
        pass
    return rows


def pack_encoded_sequences(
    encoded: Sequence[tuple[List[int], List[int]]],
    max_seq_len: int,
) -> List[tuple[List[int], List[int]]]:
    """Greedily pack already-EOS-delimited `(input_ids, labels)` pairs up to `max_seq_len`."""
    packed: List[tuple[List[int], List[int]]] = []
    cur_x: List[int] = []
    cur_y: List[int] = []
    cap = max(1, int(max_seq_len))
    for x, y in encoded:
        if len(x) > cap:
            continue
        if cur_x and len(cur_x) + len(x) > cap:
            packed.append((cur_x, cur_y))
            cur_x = []
            cur_y = []
        cur_x.extend(x)
        cur_y.extend(y)
    if cur_x:
        packed.append((cur_x, cur_y))
    return packed


def run_scaled_30m_pretraining(
    output_dir: Path,
    *,
    steps: int = 3,
    lr: float = 3e-4,
    batch_limit: int = 16,
    micro_batch_size: int = 16,
    device: str = "auto",
    tier: str = "37m",
    tokenizer_mode: str = "v11",
    target_vocab_size: int = 1024,
    dtype: str = "fp32",
    streaming_jsonl_paths: Optional[Sequence[Path]] = None,
    include_subject_packs: bool = True,
    include_hf_train_splits: bool = True,
    resume_if_exists: bool = True,
    pack_sequences: bool = True,
    eval_every_steps: int = 0,
    seed: int = 20261130,
) -> Dict[str, Any]:
    """Instantiate or resume a scaled AIXZeroModel (7.5M / 37.5M / 100M+ MoE), run verified steps, export .safetensors, and verify reload."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))

    repo_root = Path(__file__).resolve().parents[1]
    tok_path = out_dir / "bpe_tokenizer.json"
    if tokenizer_mode == "bpe":
        if resume_if_exists and tok_path.is_file():
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
            tokenizer = AIXSubwordTokenizer.load(tok_path)
        else:
            cache_tok = Path.home() / ".cache" / "aix_zero" / f"bpe_default_{int(target_vocab_size)}.json"
            if cache_tok.is_file():
                from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
                tokenizer = AIXSubwordTokenizer.load(cache_tok)
                tokenizer.save(tok_path)
            else:
                tokenizer = build_default_bpe_tokenizer(repo_root=repo_root, target_vocab_size=int(target_vocab_size))
                tokenizer.save(tok_path)
                try:
                    cache_tok.parent.mkdir(parents=True, exist_ok=True)
                    tokenizer.save(cache_tok)
                except OSError:
                    pass
    elif tokenizer_mode == "v11":
        tokenizer = build_v11_tokenizer()
    else:
        raise ValueError(f"Unsupported tokenizer_mode={tokenizer_mode!r}")

    tier_l = str(tier).lower()
    if tier_l == "tiny":
        cfg = build_tiny_ci_config(tokenizer.vocab_size, max_seq_len=1024)
    elif tier_l == "8m":
        cfg = build_scaled_8m_cpu_config(tokenizer.vocab_size, max_seq_len=1024)
    elif tier_l == "100m_moe":
        cfg = build_scaled_100m_moe_config(tokenizer.vocab_size, max_seq_len=2048)
    else:
        cfg = build_scaled_30m_config(tokenizer.vocab_size, max_seq_len=2048)
    dev = select_training_device(device)
    model = AIXZeroModel(cfg).to(dev)
    ckpt_path = out_dir / "aix_zero_30m_pretrained.safetensors"
    resumed_from_sha256: Optional[str] = None
    if resume_if_exists and ckpt_path.is_file():
        from safetensors.torch import load_file
        try:
            st_prev = load_file(str(ckpt_path))
            if st_prev.get("token_emb.weight", torch.empty(0)).shape[0] == tokenizer.vocab_size:
                model.load_state_dict(st_prev, strict=True)
                resumed_from_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        except Exception:
            pass
    param_counts = model.count_parameters()
    if tier_l not in ("tiny", "8m") and param_counts["total_parameters"] < 30_000_000:
        raise RuntimeError(f"Expected >= 30M parameters, got {param_counts['total_parameters']}")

    # Fixed held-out validation slice (never trained on) for controlled pre/post loss (#510)
    fixed_val_raw = list(build_meta_ai_self_improvement_curriculum(cycle_index=9999))[:12]

    items = list(build_meta_ai_self_improvement_curriculum(cycle_index=1))
    if include_subject_packs:
        packs_dir = repo_root / "subject_packs"
        if packs_dir.is_dir():
            for p_file in sorted(packs_dir.glob("*/train.jsonl")):
                for line in p_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        items.append({
                            "prompt": str(row["prompt"]),
                            "completion": f"<ans>{row['target']}</ans>",
                        })
    if tokenizer_mode == "bpe":
        items.extend(_build_disjoint_english_math_rows(32))
        if include_hf_train_splits:
            items.extend(_build_hf_train_split_rows(arc_limit=240, gsm_limit=120))
        try:
            from aix_zero.python_corpus_intake import (
                load_permissive_python_train_rows,
                load_verified_patch_replay_rows,
            )
            items.extend(load_permissive_python_train_rows(repo_root, mbpp_limit=374, workspace_limit=150))
            items.extend(load_verified_patch_replay_rows(repo_root / "aix_zero/autopilot_state", limit=50))
        except Exception:
            pass
    if streaming_jsonl_paths:
        streamed = list(iter_streaming_jsonl_corpus(streaming_jsonl_paths, max_items=max(1, int(batch_limit) // 2)))
        base_cap = max(1, int(batch_limit) - len(streamed))
        items = items[:base_cap] + streamed
    else:
        items = items[: max(1, int(batch_limit))]
    encoded: List[tuple[List[int], List[int]]] = []
    truncated_or_skipped = 0
    for it in items:
        p_ids = tokenizer.encode(it["prompt"], add_bos=True, add_eos=False)
        c_ids = tokenizer.encode(it["completion"], add_bos=False, add_eos=True)
        full = p_ids + c_ids
        lbls = [0] * len(p_ids) + c_ids
        if len(full) <= cfg.max_seq_len:
            encoded.append((full, lbls))
        else:
            truncated_or_skipped += 1

    val_encoded: List[tuple[List[int], List[int]]] = []
    for vit in fixed_val_raw:
        vp = tokenizer.encode(vit["prompt"], add_bos=True, add_eos=False)
        vc = tokenizer.encode(vit["completion"], add_bos=False, add_eos=True)
        if len(vp) + len(vc) <= cfg.max_seq_len:
            val_encoded.append((vp + vc, [0] * len(vp) + vc))

    def _eval_fixed_val_loss() -> Optional[float]:
        if not val_encoded:
            return None
        model.eval()
        vw = max(len(x) for x, _ in val_encoded)
        vx = torch.tensor([x + [0] * (vw - len(x)) for x, _ in val_encoded], dtype=torch.long, device=dev)
        vy = torch.tensor([y + [0] * (vw - len(y)) for _, y in val_encoded], dtype=torch.long, device=dev)
        with torch.no_grad():
            return round(float(model(vx, labels=vy)["loss"].item()), 6)

    fixed_val_loss_before = _eval_fixed_val_loss()
    pre_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if resumed_from_sha256 is not None else None
    best_val_loss = fixed_val_loss_before
    best_state_cpu = pre_state_cpu

    unique_tokens = sum(len(x) for x, _ in encoded)
    train_seqs = pack_encoded_sequences(encoded, cfg.max_seq_len) if pack_sequences else encoded
    if not train_seqs:
        train_seqs = encoded

    use_bf16 = str(dtype).lower() == "bf16"
    amp_dev = "cuda" if str(dev).startswith("cuda") else ("mps" if str(dev) == "mps" else "cpu")
    total_steps = max(1, int(steps))
    warmup_steps = max(1, int(0.1 * total_steps)) if total_steps >= 10 else 0
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)

    def _lr_lambda(step_i: int) -> float:
        if warmup_steps > 0 and step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        import math
        prog = float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    model.train()
    losses: List[float] = []
    n_ex = len(train_seqs)
    mb = max(1, min(int(micro_batch_size), n_ex))
    repeated_tokens = 0
    perm = torch.randperm(n_ex).tolist()
    cursor = 0
    for step_idx in range(total_steps):
        batch_pairs = []
        for _ in range(mb):
            if cursor >= n_ex:
                perm = torch.randperm(n_ex).tolist()
                cursor = 0
            batch_pairs.append(train_seqs[perm[cursor]])
            cursor += 1
        b_width = max(len(x) for x, _ in batch_pairs)
        repeated_tokens += sum(len(x) for x, _ in batch_pairs)
        xb = torch.tensor([x + [0] * (b_width - len(x)) for x, _ in batch_pairs], dtype=torch.long, device=dev)
        yb = torch.tensor([y + [0] * (b_width - len(y)) for _, y in batch_pairs], dtype=torch.long, device=dev)
        opt.zero_grad(set_to_none=True)
        amp_ctx = torch.autocast(device_type=amp_dev, dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with amp_ctx:
            loss = model(xb, labels=yb)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(round(float(loss.detach().item()), 6))
        if int(eval_every_steps) > 0 and (step_idx + 1) % int(eval_every_steps) == 0 and (step_idx + 1) < total_steps:
            cur_val = _eval_fixed_val_loss()
            model.train()
            if cur_val is not None and (best_val_loss is None or cur_val < best_val_loss):
                best_val_loss = cur_val
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"EVAL_STEP_{step_idx+1}: new_best_val={cur_val}", flush=True)

    fixed_val_loss_after = _eval_fixed_val_loss()
    checkpoint_promoted = True
    if best_val_loss is not None and fixed_val_loss_after is not None and best_val_loss < fixed_val_loss_after and best_state_cpu is not None:
        model.load_state_dict(best_state_cpu, strict=True)
        fixed_val_loss_after = best_val_loss
        checkpoint_promoted = (fixed_val_loss_before is None) or (best_val_loss < fixed_val_loss_before)
    elif (
        pre_state_cpu is not None
        and fixed_val_loss_before is not None
        and fixed_val_loss_after is not None
        and fixed_val_loss_after > fixed_val_loss_before
    ):
        model.load_state_dict(pre_state_cpu, strict=True)
        checkpoint_promoted = False

    ckpt_path = out_dir / "aix_zero_30m_pretrained.safetensors"
    state_to_save = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(
        state_to_save,
        str(ckpt_path),
        metadata={
            "tokenizer_sha256": tokenizer.vocab_sha256,
            "tokenizer_vocab_size": str(tokenizer.vocab_size),
            "physical_parameters": str(param_counts["total_parameters"]),
            "max_seq_len": str(cfg.max_seq_len),
        },
    )

    if tokenizer_mode == "v11":
        reloaded, _ = load_v11(ckpt_path)
    else:
        from safetensors.torch import load_file
        from aix_zero.checkpoint_registry import infer_config_from_state_dict
        st = load_file(str(ckpt_path))
        reloaded = AIXZeroModel(infer_config_from_state_dict(st))
        reloaded.load_state_dict(st, strict=True)
    reloaded.eval()
    with torch.no_grad():
        sample_x = torch.tensor([encoded[0][0][:64]], dtype=torch.long)
        check_logits = reloaded(sample_x)["logits"]
        finite_ok = bool(torch.isfinite(check_logits).all().item())

    elapsed = round(time.perf_counter() - t0, 3)
    ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(ru_max / (1024.0 * 1024.0) if os.uname().sysname == "Darwin" else ru_max / 1024.0, 2)
    est_flops = int(6 * param_counts["total_parameters"] * repeated_tokens)

    report = {
        "schema_version": "1.0.0",
        "checkpoint_path": str(ckpt_path),
        "tier": str(tier),
        "device": str(dev),
        "micro_batch_size": mb,
        "pack_sequences": bool(pack_sequences),
        "packed_sequence_count": len(train_seqs),
        "tokenizer_mode": tokenizer_mode,
        "tokenizer_sha256": tokenizer.vocab_sha256,
        "vocab_size": int(tokenizer.vocab_size),
        "resumed_from_sha256": resumed_from_sha256,
        "examples_used": len(encoded),
        "truncated_or_skipped_count": truncated_or_skipped,
        "unique_tokens": unique_tokens,
        "repeated_tokens": repeated_tokens,
        "throughput_tokens_per_sec": round(repeated_tokens / max(0.001, elapsed), 2),
        "peak_rss_mb": peak_rss_mb,
        "estimated_flops_6nt": est_flops,
        "physical_parameters": int(param_counts["total_parameters"]),
        "max_seq_len": int(cfg.max_seq_len),
        "steps": len(losses),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "fixed_val_examples": len(val_encoded),
        "fixed_val_loss_before": fixed_val_loss_before,
        "fixed_val_loss_after": fixed_val_loss_after,
        "checkpoint_promoted": checkpoint_promoted,
        "reload_verified": finite_ok,
        "elapsed_seconds": elapsed,
    }
    (out_dir / "scaled_30m_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

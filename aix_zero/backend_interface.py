"""Unified Backend Interface & Model Compatibility Validator (`#438` & `#439`).

Provides:
1. `ModelBackendAdapter`: Explicit backend contract for model inspection, tokenizer/chat
   rendering, generation, training, and artifact reload with explicit checkpoint format
   enforcement (no silent conversion between custom torch state_dict, HF safetensors, and GGUF).
2. `AIXZeroBackendAdapter`: Adapter for native `AIXZeroModel` checkpoints (`.safetensors` / `.pt`).
3. `validate_hf_or_mergekit_model_dir`: Pre-flight compatibility validator for user-supplied
   Hugging Face and local Mergekit exports (shard completeness, RoPE, tokenizer/chat template,
   tested architecture matrix, Mergekit lineage, and labeled disk vs. memory estimates).
4. `HuggingFaceBackendAdapter`: Explicit HF adapter rejecting unsupported configurations before training.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from aix_zero.architecture import AIXZeroConfig, AIXZeroModel
from aix_zero.benchmark_baseline import load_v11
from aix_zero.routed_specialist_training import compute_model_state_sha256


SUPPORTED_HF_COMPATIBILITY_MATRIX: Dict[str, Dict[str, Any]] = {
    "qwen2": {
        "status": "TESTED_SUPPORTED",
        "supported_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "supported_devices": ["cpu", "mps", "cuda"],
        "notes": "Primary tested family for train_aix.py causal-LM LoRA.",
    },
    "llama": {
        "status": "COMPATIBLE_EXPERIMENTAL",
        "supported_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "supported_devices": ["cpu", "mps", "cuda"],
        "notes": "Compatible attention/MLP projection names; requires local safetensors and chat template.",
    },
    "mistral": {
        "status": "COMPATIBLE_EXPERIMENTAL",
        "supported_lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "supported_devices": ["cpu", "mps", "cuda"],
        "notes": "Compatible attention/MLP projection names; sliding-window configs require verification.",
    },
}


class ModelBackendAdapter(ABC):
    """Explicit backend contract for model inspection, rendering, training, generation, and reload."""

    backend_name: str = "abstract"
    checkpoint_format: str = "unknown"

    @abstractmethod
    def inspect_model(self) -> Dict[str, Any]:
        """Return architecture, physical/trainable parameter counts, context limit, and version metadata."""

    @abstractmethod
    def render_prompt(self, prompt: str) -> str:
        """Render a user prompt using the backend's native prompt or chat template."""

    def render_messages(self, messages: Sequence[Dict[str, str]]) -> str:
        """Render structured chat messages using the backend's native chat format."""
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def count_example_tokens(self, prompt_text: str, target_text: str) -> int:
        """Count actual prompt + target + EOS tokens using backend-specific tokenization."""
        return len(prompt_text) + len(target_text) + 2

    @abstractmethod
    def generate(self, prompt: str, *, max_new_tokens: int = 36) -> Dict[str, Any]:
        """Generate completion deterministically without reference leakage."""

    @abstractmethod
    def train_step(self, examples: Sequence[Dict[str, str]], *, lr: float = 1e-3, steps: int = 1) -> Dict[str, Any]:
        """Execute bounded gradient steps and return pre/post loss."""

    @abstractmethod
    def reload_artifact(self, artifact_path: Path) -> Dict[str, Any]:
        """Reload a saved checkpoint or adapter artifact with explicit format verification."""


class AIXZeroBackendAdapter(ModelBackendAdapter):
    """Backend adapter for native `AIXZeroModel` `.safetensors` and `.pt` checkpoints."""

    backend_name = "aix_zero_native"

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        state_dict_override_path: Optional[Path] = None,
        max_seq_len: Optional[int] = None,
        rope_scaling_type: str = "ntk",
        tokenizer_path: Optional[Path] = None,
        int4: bool = False,
        int4_group_size: int = 32,
        auto_cache_mb: float = 512.0,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if self.checkpoint_path.suffix.lower() == ".gguf":
            raise ValueError(
                "GGUF checkpoints are not supported by AIXZeroBackendAdapter; "
                "supply a native AIX-Zero .safetensors or .pt checkpoint."
            )
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"AIX-Zero checkpoint not found: {self.checkpoint_path}")
        if self.checkpoint_path.is_dir() and (self.checkpoint_path / "config.json").exists():
            raise ValueError(
                "Directory appears to be a Hugging Face checkpoint; use HuggingFaceBackendAdapter "
                "instead of silent format conversion."
            )

        if tokenizer_path is not None:
            bpe_tok_path = Path(tokenizer_path)
        else:
            bpe_tok_path = next(
                (
                    cand
                    for cand in (
                        self.checkpoint_path.parent / "bpe_tokenizer.json",
                        self.checkpoint_path.parent / "bpe_tokenizer_8k.json",
                        self.checkpoint_path.parent.parent / "bpe_tokenizer_8k.json",
                    )
                    if cand.is_file()
                ),
                self.checkpoint_path.parent / "bpe_tokenizer.json",
            )
        loaded_bpe = False
        if bpe_tok_path.is_file() and self.checkpoint_path.suffix.lower() == ".safetensors":
            from safetensors import safe_open
            from safetensors.torch import load_file
            from aix_zero.bpe_tokenizer import AIXSubwordTokenizer
            from aix_zero.checkpoint_registry import infer_config_from_state_dict

            bpe_tok = AIXSubwordTokenizer.load(bpe_tok_path)
            st = load_file(str(self.checkpoint_path))
            emb_vocab = int(st["token_emb.weight"].shape[0])
            if tokenizer_path is not None and emb_vocab != bpe_tok.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab_size={bpe_tok.vocab_size} does not match checkpoint token_emb={emb_vocab}"
                )
            if emb_vocab == bpe_tok.vocab_size:
                cfg = infer_config_from_state_dict(st)
                with safe_open(str(self.checkpoint_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                if meta.get("max_seq_len"):
                    cfg.max_seq_len = int(meta["max_seq_len"])
                self.model = AIXZeroModel(cfg)
                self.model.load_state_dict(st, strict=True)
                if getattr(cfg, "use_moe", False):
                    self.model.set_expert_dispatch("sparse")
                if max_seq_len is not None and int(max_seq_len) != int(self.model.config.max_seq_len):
                    self.model.extend_context(int(max_seq_len), rope_scaling_type=rope_scaling_type)
                self.tokenizer = bpe_tok
                loaded_bpe = True

        if not loaded_bpe:
            self.model, self.tokenizer = load_v11(
                self.checkpoint_path,
                max_seq_len=max_seq_len,
                rope_scaling_type=rope_scaling_type,
            )
        self.checkpoint_format = "aix_zero_safetensors"
        self.loaded_from = str(self.checkpoint_path)
        if state_dict_override_path is not None:
            ov = Path(state_dict_override_path)
            if ov.suffix.lower() != ".pt":
                raise ValueError(f"Unsupported override format {ov.suffix!r}; expected '.pt'")
            self.model.load_state_dict(torch.load(ov, map_location="cpu", weights_only=True))
            self.checkpoint_format = "aix_zero_torch_state_dict"
            self.loaded_from = str(ov)
        self.quantization_summary: Optional[Dict[str, Any]] = None
        if int4:
            from aix_zero.int4_quantization import quantize_aix_model_int4, set_int4_weight_cache
            self.quantization_summary = quantize_aix_model_int4(self.model, group_size=int(int4_group_size))
            fp32_mb = float(self.quantization_summary.get("fp32_linear_bytes", 0)) / (1024.0 * 1024.0)
            cache_on = float(auto_cache_mb) > 0.0 and fp32_mb <= float(auto_cache_mb)
            if cache_on:
                set_int4_weight_cache(self.model, True)
            self.quantization_summary["weight_cache_enabled"] = cache_on
        self.model.eval()

    def inspect_model(self) -> Dict[str, Any]:
        counts = self.model.count_parameters()
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        disk_bytes = Path(self.loaded_from).stat().st_size
        return {
            "backend": self.backend_name,
            "checkpoint_format": self.checkpoint_format,
            "loaded_from": self.loaded_from,
            "model_config": asdict(self.model.config),
            "physical_parameters": int(counts["total_parameters"]),
            "trainable_parameters": int(trainable),
            "context_limit": int(self.model.config.max_seq_len),
            "rope_theta": float(self.model.config.rope_theta),
            "vocab_size": int(self.tokenizer.vocab_size),
            "disk_weight_bytes": int(disk_bytes),
            "estimated_inference_memory_bytes": int(counts["total_parameters"] * 4),
            "estimated_training_memory_bytes": int(counts["total_parameters"] * 16),
            "memory_values_are_estimates": True,
            "state_sha256": compute_model_state_sha256(self.model),
            "versions": {"torch": torch.__version__},
        }

    def render_prompt(self, prompt: str) -> str:
        return str(prompt)

    def count_example_tokens(self, prompt_text: str, target_text: str) -> int:
        p_ids = self.tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
        c_ids = self.tokenizer.encode(target_text, add_bos=False, add_eos=True)
        return len(p_ids) + len(c_ids)

    def generate(self, prompt: str, *, max_new_tokens: int = 36, inflight_alu: bool = False) -> Dict[str, Any]:
        rendered = self.render_prompt(prompt)
        p_ids = self.tokenizer.encode(rendered, add_bos=True, add_eos=False)
        if len(p_ids) >= self.model.config.max_seq_len:
            raise ValueError("Prompt exceeds AIX-Zero context limit")
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                gen_ids, conf, ponder = self.model.generate_verified(
                    p_ids,
                    eos_id=self.tokenizer.eos_id,
                    max_new_tokens=int(max_new_tokens),
                    num_candidates=1,
                    temperature=0.0,
                    tokenizer=self.tokenizer,
                    inflight_alu=bool(inflight_alu),
                )
        finally:
            self.model.train(was_training)
        return {
            "backend": self.backend_name,
            "assistance_mode": "alu_assisted" if inflight_alu else "neural_only",
            "completion": self.tokenizer.decode(gen_ids[len(p_ids) :], skip_special=False),
            "verifier_confidence": round(float(conf), 4),
            "ponder_depth": round(float(ponder), 4),
        }

    @staticmethod
    def _execute_sandboxed_tool(payload: str) -> Optional[str]:
        """Safely execute calculator (AST) or isolated Python tool calls emitted in chat."""
        import ast
        import operator
        import subprocess
        import sys

        try:
            obj = json.loads(payload)
        except Exception:
            return None
        if not isinstance(obj, dict) or "tool" not in obj:
            return None
        tool_name = str(obj.get("tool", "")).lower()
        args = obj.get("args") or {}
        if tool_name in ("calculator", "calc"):
            expr = str(args.get("expr", args.get("expression", ""))).strip()
            if not expr or len(expr) > 120:
                return None
            ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
            def _eval(node):
                if isinstance(node, ast.Expression):
                    return _eval(node.body)
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                    return node.value
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                    v = _eval(node.operand)
                    return v if isinstance(node.op, ast.UAdd) else -v
                if isinstance(node, ast.BinOp) and type(node.op) in ops:
                    return ops[type(node.op)](_eval(node.left), _eval(node.right))
                raise ValueError("unsafe_expr")
            try:
                return str(_eval(ast.parse(expr, mode="eval")))
            except Exception:
                return None
        if tool_name == "python":
            code = str(args.get("code", "")).strip()
            if not code or len(code) > 600:
                return None
            try:
                proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=3)
                return (proc.stdout or proc.stderr or "").strip()[:240]
            except Exception:
                return None
        return None

    def chat_reply(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_new_tokens: int = 192,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        budget_force: bool = True,
        use_int8_kv: bool = False,
        enable_tools: bool = True,
    ) -> Dict[str, Any]:
        """Generate a conversational reply over multi-turn messages with anti-repetition and </think><ans> forcing."""
        import re as _re

        turns = [m for m in messages if str(m.get("content", "")).strip()]
        if not turns:
            return {"reply": "", "thinking": "", "completion": ""}

        def _render(t_list: Sequence[Dict[str, str]]) -> str:
            if len(t_list) == 1 and t_list[0].get("role") == "user":
                return str(t_list[0]["content"])
            lines = []
            for m in t_list[:-1]:
                role = "User" if m.get("role") == "user" else "Assistant"
                lines.append(f"{role}: {m['content']}")
            lines.append(f"User: {t_list[-1]['content']}")
            return "\n".join(lines)

        max_ctx = max(64, int(self.model.config.max_seq_len) - int(max_new_tokens) - 24)
        kept = list(turns)
        p_ids = self.tokenizer.encode(_render(kept), add_bos=True, add_eos=False)
        while len(p_ids) > max_ctx and len(kept) > 1:
            kept.pop(0)
            p_ids = self.tokenizer.encode(_render(kept), add_bos=True, add_eos=False)
        p_ids = p_ids[-max_ctx:]

        device = next(self.model.parameters()).device
        self.model.eval()
        if not hasattr(self, "_prefix_cache"):
            from aix_zero.architecture import PrefixKVCache
            self._prefix_cache = PrefixKVCache(max_entries=16)
        if bool(use_int8_kv):
            from aix_zero.decoding_stages import dequantize_past_kv_int8, quantize_past_kv_int8
        with torch.no_grad():
            prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            cached_k, cached_kv, cached_logits = (0, None, None) if bool(use_int8_kv) else self._prefix_cache.lookup(p_ids)
            if cached_k == len(p_ids) and cached_logits is not None:
                past_kv = cached_kv
                logits = cached_logits[0, -1, :].clone()
            elif cached_k > 0:
                res, past_kv = self.model.forward_step_cached(prompt_t[:, cached_k:], past_key_values=cached_kv)
                self._prefix_cache.store(p_ids, past_kv, res["logits"][:, -1:, :])
                logits = res["logits"][0, -1, :].clone()
            else:
                res, past_kv = self.model.forward_step_cached(prompt_t)
                if not bool(use_int8_kv):
                    self._prefix_cache.store(p_ids, past_kv, res["logits"][:, -1:, :])
                logits = res["logits"][0, -1, :].clone()
            if bool(use_int8_kv):
                past_kv = quantize_past_kv_int8(past_kv)
            gen_ids: List[int] = []
            eos_id = int(self.tokenizer.eos_id)
            for step_i in range(max(1, int(max_new_tokens))):
                if float(repetition_penalty) > 1.0 and gen_ids:
                    for seen_id in set(gen_ids[-48:]):
                        if logits[seen_id] > 0:
                            logits[seen_id] /= float(repetition_penalty)
                        else:
                            logits[seen_id] *= float(repetition_penalty)
                if int(no_repeat_ngram_size) >= 2 and len(gen_ids) >= int(no_repeat_ngram_size) - 1:
                    n_g = int(no_repeat_ngram_size)
                    prefix_ng = tuple(gen_ids[-(n_g - 1) :])
                    for j in range(len(gen_ids) - n_g + 1):
                        if tuple(gen_ids[j : j + n_g - 1]) == prefix_ng:
                            logits[gen_ids[j + n_g - 1]] = -1e9
                nxt = int(torch.argmax(logits).item())
                gen_ids.append(nxt)
                if nxt == eos_id:
                    break
                if len(gen_ids) >= 6 and self.tokenizer.decode(gen_ids[-4:], skip_special=False).endswith("\nUser:"):
                    break
                if step_i + 1 >= int(max_new_tokens):
                    break
                step_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                kv_in = dequantize_past_kv_int8(past_kv) if bool(use_int8_kv) else past_kv
                res, past_kv = self.model.forward_step_cached(step_t, past_key_values=kv_in)
                if bool(use_int8_kv):
                    past_kv = quantize_past_kv_int8(past_kv)
                logits = res["logits"][0, -1, :].clone()

            comp = self.tokenizer.decode(gen_ids, skip_special=False)
            if bool(budget_force) and int(max_new_tokens) >= 40 and "<think>" in comp and "<ans>" not in comp:
                ans_tag_ids = self.tokenizer.encode("</think><ans>", add_bos=False, add_eos=False)
                prefix = gen_ids[: max(0, len(gen_ids) - 24)]
                f_prompt = (p_ids + prefix + ans_tag_ids)[-max_ctx:]
                f_ids = self.model.generate_batch_greedy([f_prompt], eos_id=eos_id, max_new_tokens=24)[0]
                comp = self.tokenizer.decode(prefix + ans_tag_ids + f_ids, skip_special=False)

        thinking = ""
        m_th = _re.search(r"<think>(.*?)</think>", comp, _re.DOTALL)
        if m_th:
            thinking = m_th.group(1).strip()
        if "<ans>" in comp:
            reply = comp.split("<ans>", 1)[1].split("</ans>", 1)[0].strip()
        else:
            reply = _re.sub(r"<think>.*?</think>", "", comp, flags=_re.DOTALL).strip()
        if "\nUser:" in reply:
            reply = reply.split("\nUser:", 1)[0].strip()
        for sp in ("<eos>", "<bos>", "<pad>", "<think>", "</think>", "<ans>", "</ans>", "</tool_call>", "<tool_call>"):
            reply = reply.replace(sp, "")
        reply_s = reply.strip()
        tool_history: List[str] = []
        tool_res = self._execute_sandboxed_tool(reply_s) if (bool(enable_tools) and reply_s.startswith("{")) else None
        for _step in range(3):
            if tool_res is None:
                break
            tool_history.append(tool_res)
            is_err = any(err in tool_res for err in ("SyntaxError", "AssertionError", "Traceback", "Error:"))
            if not is_err:
                break
            retry_prompt = (
                p_ids
                + self.tokenizer.encode(
                    f"\n{reply_s}\n[TOOL_ERROR]{tool_res}[/TOOL_ERROR]\nFix and retry:",
                    add_bos=False,
                    add_eos=False,
                )
            )[-max_ctx:]
            retry_ids = self.model.generate_batch_greedy(
                [retry_prompt], eos_id=eos_id, max_new_tokens=min(96, int(max_new_tokens))
            )[0]
            retry_txt = self.tokenizer.decode(retry_ids, skip_special=True).strip()
            if not retry_txt.startswith("{"):
                break
            retry_res = self._execute_sandboxed_tool(retry_txt)
            if retry_res is None:
                break
            reply_s = retry_txt
            tool_res = retry_res
        out_d: Dict[str, Any] = {"reply": reply_s, "thinking": thinking, "completion": comp}
        if tool_res is not None:
            out_d["tool_result"] = tool_res
            out_d["tool_steps"] = len(tool_history)
            out_d["reply"] = f"{reply_s}\n[TOOL_RESULT]{tool_res}[/TOOL_RESULT]"
        return out_d

    def generate_with_sme_shards(
        self,
        prompt: str,
        retriever,
        *,
        top_k: int = 2,
        shard_filter: Optional[str] = None,
        max_chars: int = 600,
        max_new_tokens: int = 128,
    ) -> Dict[str, Any]:
        """Look up relevant records from disk-backed SME shards and prepend context before generation."""
        from aix_zero.sme_shard_retriever import format_retrieved_context

        hits = retriever.query(prompt, top_k=int(top_k), shard_filter=shard_filter)
        ctx = format_retrieved_context(hits, max_chars=int(max_chars))
        augmented = f"{ctx}\n{prompt}" if ctx else prompt
        res = self.generate(augmented, max_new_tokens=int(max_new_tokens))
        res["assistance_mode"] = "sme_shard_rag"
        res["retrieved_shards"] = [{"shard_id": h["shard_id"], "record_id": h["record_id"], "score": h["score"]} for h in hits]
        return res

    def train_step(self, examples: Sequence[Dict[str, str]], *, lr: float = 1e-3, steps: int = 1) -> Dict[str, Any]:
        if not examples or steps < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("examples must be non-empty, steps >= 1, and lr finite positive")
        encoded: List[Tuple[List[int], List[int]]] = []
        for ex in examples:
            p_ids = self.tokenizer.encode(self.render_prompt(ex["prompt"]), add_bos=True, add_eos=False)
            c_ids = self.tokenizer.encode(ex["completion"], add_bos=False, add_eos=True)
            full = p_ids + c_ids
            if len(full) > self.model.config.max_seq_len:
                continue
            encoded.append((full, [0] * len(p_ids) + c_ids))
        if not encoded:
            raise ValueError("No training examples fit within AIX-Zero context limit")
        width = max(len(x) for x, _ in encoded)
        inputs = torch.tensor([x + [0] * (width - len(x)) for x, _ in encoded], dtype=torch.long)
        labels = torch.tensor([y + [0] * (width - len(y)) for _, y in encoded], dtype=torch.long)

        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=float(lr))
        self.model.eval()
        with torch.no_grad():
            pre_loss = float(self.model(inputs, labels=labels)["loss"].item())
        self.model.train()
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            loss = self.model(inputs, labels=labels)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
        self.model.eval()
        with torch.no_grad():
            post_loss = float(self.model(inputs, labels=labels)["loss"].item())
        return {
            "backend": self.backend_name,
            "steps_completed": int(steps),
            "pre_loss": round(pre_loss, 6),
            "post_loss": round(post_loss, 6),
            "state_sha256": compute_model_state_sha256(self.model),
        }

    def reload_artifact(self, artifact_path: Path) -> Dict[str, Any]:
        ap = Path(artifact_path)
        if ap.suffix.lower() != ".pt":
            raise ValueError(f"Expected .pt state_dict artifact for AIXZeroBackendAdapter, got {ap.suffix!r}")
        self.model.load_state_dict(torch.load(ap, map_location="cpu", weights_only=True))
        self.model.eval()
        return {"reloaded": True, "artifact": str(ap), "state_sha256": compute_model_state_sha256(self.model)}


def _detect_mergekit_lineage(model_dir: Path, raw_config: Dict[str, Any]) -> Dict[str, Any]:
    """Detect optional Mergekit recipe and parent identities; mark unknown lineage explicitly."""
    for fname in ("mergekit_config.yml", "mergekit_config.yaml", "merge_recipe.yml", "merge_recipe.yaml"):
        fpath = model_dir / fname
        if fpath.exists():
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            parents = sorted(set(re.findall(r"model:\s*([^\s#]+)", text)))
            return {
                "is_mergekit_export": True,
                "recipe_file": fname,
                "parent_models": parents if parents else ["unknown"],
                "lineage_status": "recorded_from_mergekit_recipe" if parents else "unknown_parents",
            }
    if "merge_method" in raw_config or "mergekit" in json.dumps(raw_config).lower():
        return {
            "is_mergekit_export": True,
            "recipe_file": "config.json",
            "parent_models": raw_config.get("parent_models") or ["unknown"],
            "lineage_status": "recorded_in_config" if raw_config.get("parent_models") else "unknown_parents",
        }
    return {
        "is_mergekit_export": False,
        "recipe_file": None,
        "parent_models": ["unknown"],
        "lineage_status": "not_declared",
    }


def validate_hf_or_mergekit_model_dir(
    model_dir: Path,
    *,
    requested_lora_targets: Sequence[str] = ("q_proj", "v_proj"),
    requested_device: str = "auto",
) -> Dict[str, Any]:
    """Pre-flight validator for local Hugging Face & Mergekit exports (`#439`).

    Rejects GGUF/Ollama inputs, missing weight shards, missing chat templates/EOS tokens,
    invalid RoPE settings, or unsupported architectures before any training starts.
    """
    p = Path(model_dir)
    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")
    if p.is_file() and p.suffix.lower() == ".gguf":
        raise ValueError(
            "GGUF inputs are inference-only and unsupported for this LoRA training path. "
            "Export or supply a local Hugging Face safetensors directory instead."
        )
    if p.is_dir() and (any(p.glob("*.gguf")) or (p / "Modelfile").exists()) and not (p / "config.json").exists():
        raise ValueError(
            "Ollama/GGUF directory detected without Hugging Face config.json. "
            "Supply a local Hugging Face safetensors directory (trust_remote_code is never enabled)."
        )

    cfg_path = p / "config.json"
    if not cfg_path.exists():
        raise ValueError(f"Missing config.json in model directory: {p}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    model_type = str(raw_cfg.get("model_type", "")).lower()
    if model_type not in SUPPORTED_HF_COMPATIBILITY_MATRIX:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Tested compatibility matrix supports: "
            f"{sorted(SUPPORTED_HF_COMPATIBILITY_MATRIX.keys())}"
        )
    matrix_entry = SUPPORTED_HF_COMPATIBILITY_MATRIX[model_type]

    # Validate LoRA targets against tested matrix
    unsupported_targets = [t for t in requested_lora_targets if t not in matrix_entry["supported_lora_targets"]]
    if unsupported_targets:
        raise ValueError(
            f"Unsupported LoRA target_modules {unsupported_targets} for {model_type!r}; "
            f"supported: {matrix_entry['supported_lora_targets']}"
        )

    # Validate RoPE settings
    rope_params = raw_cfg.get("rope_parameters")
    if rope_params is not None:
        if rope_params.get("rope_type", "default") != "default":
            raise ValueError(f"Unsupported rope_type: {rope_params.get('rope_type')!r}")
        theta = rope_params.get("rope_theta")
        if theta is None or not math.isfinite(float(theta)) or float(theta) <= 0:
            raise ValueError("Invalid rope_parameters.rope_theta")
    elif "rope_theta" in raw_cfg:
        theta = raw_cfg["rope_theta"]
        if not math.isfinite(float(theta)) or float(theta) <= 0:
            raise ValueError("Invalid rope_theta")

    # Validate context limit & layer metadata
    vocab_size = int(raw_cfg.get("vocab_size", 0))
    max_pos = int(raw_cfg.get("max_position_embeddings", 0))
    num_layers = int(raw_cfg.get("num_hidden_layers", 0))
    hidden_size = int(raw_cfg.get("hidden_size", 0))
    if vocab_size <= 0 or max_pos <= 0 or num_layers <= 0 or hidden_size <= 0:
        raise ValueError("config.json must declare positive vocab_size, max_position_embeddings, num_hidden_layers, and hidden_size")

    # Validate complete safetensors shards
    index_path = p / "model.safetensors.index.json"
    single_shard = p / "model.safetensors"
    shard_files: List[Path] = []
    if index_path.exists():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map", {})
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json has empty or invalid weight_map")
        referenced = sorted(set(weight_map.values()))
        missing = [fname for fname in referenced if not (p / fname).is_file()]
        if missing:
            raise ValueError(f"Missing safetensors shards referenced by index: {missing}")
        shard_files = [p / fname for fname in referenced]
    elif single_shard.is_file():
        shard_files = [single_shard]
    else:
        raise ValueError("Missing model.safetensors or model.safetensors.index.json")

    disk_weight_bytes = sum(sf.stat().st_size for sf in shard_files)

    # Validate tokenizer & native chat template presence
    tok_cfg_path = p / "tokenizer_config.json"
    if not tok_cfg_path.exists():
        raise ValueError("Missing tokenizer_config.json")
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    has_template = bool(tok_cfg.get("chat_template")) or (p / "chat_template.jinja").exists()
    if not has_template:
        raise ValueError("Checkpoint needs a native chat_template in tokenizer_config.json or chat_template.jinja")
    if tok_cfg.get("eos_token") is None and tok_cfg.get("eos_token_id") is None:
        raise ValueError("tokenizer_config.json must declare eos_token or eos_token_id")

    # Device availability check
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device 'cuda' is unavailable")
    if requested_device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Requested device 'mps' is unavailable")

    # Labeled memory estimates (separate from disk weights)
    est_inf_bytes = int(disk_weight_bytes * 1.2)
    est_train_bytes = int(disk_weight_bytes * 2.5)
    lineage = _detect_mergekit_lineage(p, raw_cfg)

    return {
        "valid": True,
        "backend": "huggingface_safetensors",
        "checkpoint_format": "hf_safetensors",
        "model_dir": str(p.resolve()),
        "model_type": model_type,
        "compatibility_status": matrix_entry["status"],
        "architectures": raw_cfg.get("architectures", []),
        "vocab_size": vocab_size,
        "max_position_embeddings": max_pos,
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "shard_count": len(shard_files),
        "disk_weight_bytes": disk_weight_bytes,
        "estimated_inference_memory_bytes": est_inf_bytes,
        "estimated_training_memory_bytes": est_train_bytes,
        "memory_values_are_estimates": True,
        "trust_remote_code": False,
        "mergekit_lineage": lineage,
    }


class HuggingFaceBackendAdapter(ModelBackendAdapter):
    """Explicit HF Safetensors backend adapter enforcing `#438` & `#439` pre-flight validation."""

    backend_name = "huggingface_safetensors"
    checkpoint_format = "hf_safetensors"

    def __init__(
        self,
        model_dir: Path,
        *,
        requested_lora_targets: Sequence[str] = ("q_proj", "v_proj"),
        requested_device: str = "auto",
    ) -> None:
        self.validation = validate_hf_or_mergekit_model_dir(
            model_dir,
            requested_lora_targets=requested_lora_targets,
            requested_device=requested_device,
        )
        self.model_dir = Path(model_dir).resolve()
        self.requested_device = str(requested_device)
        self.active_adapter_path: Optional[Path] = None
        self._lifecycle_lock = threading.RLock()
        self._cached_key: Optional[Tuple[Any, ...]] = None
        self._cached_model: Any = None
        self._cached_tokenizer: Any = None
        self._cache_hits = 0
        self._cache_misses = 0
        self._invalidations = 0

    def inspect_model(self) -> Dict[str, Any]:
        info = dict(self.validation)
        info["requested_device"] = self.requested_device
        info["active_adapter_path"] = str(self.active_adapter_path) if self.active_adapter_path else None
        return info

    @staticmethod
    def _require_hf_dependencies():
        missing = []
        for mod in ("transformers", "peft"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)
        if missing:
            raise RuntimeError(
                f"Hugging Face backend execution requires {missing}. "
                "Install training dependencies via: pip install -r requirements-training.txt"
            )
        from aix_training_runtime import libraries
        return libraries()

    def render_messages(self, messages: Sequence[Dict[str, str]]) -> str:
        _, tok = self._load_active_model()
        return tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)

    def render_prompt(self, prompt: str) -> str:
        return self.render_messages([{"role": "user", "content": str(prompt)}])

    def count_example_tokens(self, prompt_text: str, target_text: str) -> int:
        self._require_hf_dependencies()
        from aix_training_runtime import tokenizer_for
        tok = tokenizer_for({"base_model": str(self.model_dir)})
        p_ids = tok.encode(prompt_text, add_special_tokens=False)
        c_ids = tok.encode(target_text, add_special_tokens=False) + [tok.eos_token_id]
        return len(p_ids) + len(c_ids)

    def _runtime_identity_key(self) -> Tuple[Any, ...]:
        ad_p = str(self.active_adapter_path) if self.active_adapter_path is not None else None
        ad_mtime = None
        if self.active_adapter_path is not None and self.active_adapter_path.exists():
            sf = self.active_adapter_path / "adapter_model.safetensors"
            bn = self.active_adapter_path / "adapter_model.bin"
            target = sf if sf.is_file() else (bn if bn.is_file() else self.active_adapter_path)
            ad_mtime = target.stat().st_mtime_ns
        return (
            str(self.model_dir),
            ad_p,
            ad_mtime,
            str(self.requested_device),
            str(self.validation.get("dtype", "auto")),
            str(self.validation.get("quantization_mode", "none")),
        )

    def unload_cached_model(self) -> bool:
        """Explicitly release cached HF model/tokenizer instances (#524)."""
        with self._lifecycle_lock:
            had = self._cached_model is not None or self._cached_tokenizer is not None
            self._cached_key = None
            self._cached_model = None
            self._cached_tokenizer = None
            if had:
                self._invalidations += 1
            return had

    def lifecycle_stats(self) -> Dict[str, Any]:
        with self._lifecycle_lock:
            return {
                "loaded": self._cached_model is not None,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "invalidations": self._invalidations,
                "cached_key": self._cached_key,
            }

    def _load_active_model(self):
        with self._lifecycle_lock:
            key = self._runtime_identity_key()
            if self._cached_model is not None and self._cached_tokenizer is not None and self._cached_key == key:
                self._cache_hits += 1
                return self._cached_model, self._cached_tokenizer

            if self._cached_model is not None and self._cached_key != key:
                self._invalidations += 1
                self._cached_model = None
                self._cached_tokenizer = None
                self._cached_key = None

            self._cache_misses += 1
            _, _, peft = self._require_hf_dependencies()
            from aix_training_runtime import model_for, tokenizer_for
            cfg = {"base_model": str(self.model_dir), "training": {"device": self.requested_device}}
            tok = tokenizer_for(cfg)
            model = model_for(cfg)
            if self.active_adapter_path is not None:
                model = peft.PeftModel.from_pretrained(model, str(self.active_adapter_path), is_trainable=False)
            model.eval()
            self._cached_key = key
            self._cached_model = model
            self._cached_tokenizer = tok
            return model, tok

    def generate(self, prompt: str, *, max_new_tokens: int = 36) -> Dict[str, Any]:
        model, tok = self._load_active_model()
        rendered = self.render_prompt(prompt)
        inputs = tok(rendered, return_tensors="pt", return_token_type_ids=False).to(model.device)
        inputs.pop("token_type_ids", None)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        comp = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return {
            "backend": self.backend_name,
            "assistance_mode": "neural_only",
            "adapter_loaded": self.active_adapter_path is not None,
            "active_adapter_path": str(self.active_adapter_path) if self.active_adapter_path else None,
            "completion": comp,
        }

    def train_step(
        self,
        examples: Sequence[Dict[str, str]],
        *,
        lr: float = 1e-3,
        steps: int = 1,
        rank: int = 8,
        output_adapter_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        if not examples or steps < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("examples must be non-empty, steps >= 1, and lr finite positive")
        _, _, peft = self._require_hf_dependencies()
        from aix_training_runtime import model_for, tokenizer_for
        cfg = {"base_model": str(self.model_dir), "training": {"device": self.requested_device}}
        tok = tokenizer_for(cfg)
        model = model_for(cfg)
        lora_cfg = peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=int(rank),
            lora_alpha=2 * int(rank),
            lora_dropout=0.0,
            target_modules=list(self.validation.get("supported_lora_targets", ("q_proj", "v_proj"))[:2])
            if "supported_lora_targets" in self.validation
            else ["q_proj", "v_proj"],
            bias="none",
        )
        peft_model = peft.get_peft_model(model, lora_cfg)
        batch_rows = []
        max_len = int(self.validation["max_position_embeddings"])
        for ex in examples:
            p_ids = tok.encode(self.render_prompt(ex["prompt"]), add_special_tokens=False)
            c_ids = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
            if len(p_ids) + len(c_ids) <= max_len:
                batch_rows.append((p_ids + c_ids, [-100] * len(p_ids) + c_ids))
        if not batch_rows:
            raise ValueError("No training examples fit within HF model context limit")
        opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=float(lr))
        peft_model.eval()
        with torch.no_grad():
            pre_loss = sum(
                float(peft_model(input_ids=torch.tensor([x], device=peft_model.device), labels=torch.tensor([y], device=peft_model.device)).loss.item())
                for x, y in batch_rows
            ) / len(batch_rows)
        peft_model.train()
        for s_idx in range(int(steps)):
            x, y = batch_rows[s_idx % len(batch_rows)]
            opt.zero_grad(set_to_none=True)
            loss = peft_model(input_ids=torch.tensor([x], device=peft_model.device), labels=torch.tensor([y], device=peft_model.device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            opt.step()
        peft_model.eval()
        with torch.no_grad():
            post_loss = sum(
                float(peft_model(input_ids=torch.tensor([x], device=peft_model.device), labels=torch.tensor([y], device=peft_model.device)).loss.item())
                for x, y in batch_rows
            ) / len(batch_rows)
        if output_adapter_dir is not None:
            out_p = Path(output_adapter_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(out_p))
        self.unload_cached_model()
        return {
            "backend": self.backend_name,
            "steps_completed": int(steps),
            "pre_loss": round(pre_loss, 6),
            "post_loss": round(post_loss, 6),
            "adapter_dir": str(output_adapter_dir) if output_adapter_dir is not None else None,
        }

    def reload_artifact(self, artifact_path: Path) -> Dict[str, Any]:
        ap = Path(artifact_path).resolve()
        cfg_file = ap / "adapter_config.json"
        if not cfg_file.is_file():
            raise ValueError(f"Expected PEFT adapter directory with adapter_config.json, got {ap}")
        weights_sf = ap / "adapter_model.safetensors"
        weights_bin = ap / "adapter_model.bin"
        if not weights_sf.is_file() and not weights_bin.is_file():
            raise ValueError(f"Missing adapter_model.safetensors or adapter_model.bin in {ap}")
        ad_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        declared_base = ad_cfg.get("base_model_name_or_path")
        if declared_base and Path(str(declared_base)).name != self.model_dir.name and str(declared_base) != str(self.model_dir):
            raise ValueError(
                f"Adapter base mismatch: adapter targets {declared_base!r}, but backend loaded {str(self.model_dir)!r}"
            )
        if weights_sf.is_file():
            from safetensors.torch import load_file
            tensors = load_file(str(weights_sf), device="cpu")
            if not tensors or any(not torch.isfinite(t).all() for t in tensors.values()):
                raise ValueError(f"Adapter contains empty or non-finite weights in {weights_sf}")
        self.active_adapter_path = ap
        self.unload_cached_model()
        return {
            "reloaded": True,
            "artifact": str(ap),
            "format": "peft_lora_adapter",
            "adapter_bound_to_generation": True,
        }

"""Specialist-Mode AIX Runtime, Task Router, Repo Tool Sandbox & 3-Arm Programmer Benchmark.

Supports both:
- Track A (Immediate utility): Open quantized base (e.g. Ollama 1.5B-8B) + specialist SME shards + repo tools.
- Track B (From-scratch weights): AIXZeroModel (8m / 37m / 100m_moe) + BinLoRA/FP32-LoRA + SME shards + tools.
Cross-domain requests (e.g. Finance + Programmer) use a 2-turn verified chain or TIES/DARE adapter merge
rather than hot-swapping LoRAs mid-KV-cache.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.request

from aix_zero.sme_shard_retriever import SMEShardRetriever, format_retrieved_context, hybrid_rerank_hits


@dataclass(frozen=True)
class SpecialistModeSpec:
    mode_id: str
    shard_ids: Tuple[str, ...]
    allowed_tools: Tuple[str, ...]
    system_directive: str
    lora_bin_id: Optional[str] = None


DEFAULT_SPECIALIST_MODES: Dict[str, SpecialistModeSpec] = {
    "programmer": SpecialistModeSpec(
        mode_id="programmer",
        shard_ids=("real_kodcode_verified", "real_opencode_python", "real_stratos_code", "real_tool_calling"),
        allowed_tools=("repo_grep", "repo_read", "run_unittest", "python"),
        system_directive="You are AIX Programmer Mode. Inspect files, diagnose root cause, produce minimal verified Python code, and verify with tests.",
        lora_bin_id="coding_specialist",
    ),
    "finance": SpecialistModeSpec(
        mode_id="finance",
        shard_ids=("real_gsm8k_worked", "real_numina_math15", "real_math_r1"),
        allowed_tools=("calculator", "python"),
        system_directive="You are AIX Finance & Quantitative Mode. Define exact formulas, verify calculations with Python/calculator, and emit a clean JSON specification.",
        lora_bin_id="math_finance_specialist",
    ),
    "math_science": SpecialistModeSpec(
        mode_id="math_science",
        shard_ids=("real_gsm8k_worked", "real_numina_math15", "real_math_r1", "real_science_qa", "real_science_arc"),
        allowed_tools=("calculator", "python"),
        system_directive="You are AIX Math & Science Mode. Reason step-by-step and verify numeric results before answering.",
        lora_bin_id="math_science_specialist",
    ),
    "general": SpecialistModeSpec(
        mode_id="general",
        shard_ids=("real_smoltalk_sft", "real_openthoughts3"),
        allowed_tools=("calculator",),
        system_directive="You are AIX General Assistant Mode. Respond clearly and concisely.",
        lora_bin_id=None,
    ),
}

_PROG_KWS = ("code", "python", "bug", "patch", "function", "class", "test", "pytest", "unittest", "repo", "refactor", "implement", "tracker", "api")
_FIN_KWS = ("finance", "portfolio", "roi", "cagr", "interest", "compound", "dividend", "tax", "budget", "sharpe", "valuation", "irr", "npv", "balance")
_SCI_KWS = ("physics", "chemistry", "biology", "theorem", "integral", "derivative", "equation", "solve", "calculate", "math")


def route_specialist_task(
    prompt: str,
    *,
    explicit_mode: Optional[str] = None,
    has_adapter_ckpts: bool = False,
) -> Dict[str, Any]:
    """Route a user prompt to one or more specialist modes, avoiding mid-KV-cache LoRA swaps."""
    p_low = str(prompt).lower()
    if explicit_mode and explicit_mode != "auto" and explicit_mode in DEFAULT_SPECIALIST_MODES:
        return {
            "modes": [explicit_mode],
            "execution_plan": "single_mode",
            "reason": "explicit_mode",
        }
    for m_id in DEFAULT_SPECIALIST_MODES:
        if f"@{m_id}" in p_low:
            return {
                "modes": [m_id],
                "execution_plan": "single_mode",
                "reason": f"explicit_tag:@{m_id}",
            }

    is_prog = any(re.search(rf"\b{re.escape(k)}\b", p_low) for k in _PROG_KWS)
    is_fin = any(re.search(rf"\b{re.escape(k)}\b", p_low) for k in _FIN_KWS)
    is_sci = any(re.search(rf"\b{re.escape(k)}\b", p_low) for k in _SCI_KWS)

    if is_fin and is_prog:
        return {
            "modes": ["finance", "programmer"],
            "execution_plan": "ties_dare_merge" if has_adapter_ckpts else "two_turn_chain",
            "reason": "cross_domain_finance_and_programmer",
        }
    if is_fin:
        return {"modes": ["finance"], "execution_plan": "single_mode", "reason": "finance_keywords"}
    if is_prog:
        return {"modes": ["programmer"], "execution_plan": "single_mode", "reason": "programmer_keywords"}
    if is_sci:
        return {"modes": ["math_science"], "execution_plan": "single_mode", "reason": "math_science_keywords"}
    return {"modes": ["general"], "execution_plan": "single_mode", "reason": "default_general"}


class RepoToolSandbox:
    """Safe, repo-root-clamped read/grep/unittest sandbox for Programmer Mode."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = Path(repo_root).resolve()

    def _safe_path(self, rel_path: str) -> Path:
        cand = (self.repo_root / rel_path).resolve()
        if cand != self.repo_root and self.repo_root not in cand.parents:
            raise ValueError(f"Path escapes repo_root: {rel_path!r}")
        return cand

    def repo_grep(self, pattern: str, *, subdir: str = "aix_zero", limit: int = 20) -> List[str]:
        base = self._safe_path(subdir)
        rx = re.compile(pattern)
        hits: List[str] = []
        for py in sorted(base.rglob("*.py")):
            try:
                lines = py.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue
            rel = str(py.relative_to(self.repo_root))
            for idx, ln in enumerate(lines, start=1):
                if rx.search(ln):
                    hits.append(f"{rel}:{idx}: {ln.strip()[:140]}")
                    if len(hits) >= int(limit):
                        return hits
        return hits

    def repo_read(self, rel_path: str, *, start_line: int = 1, end_line: int = 120) -> str:
        p = self._safe_path(rel_path)
        if not p.is_file():
            return f"[ERROR] File not found: {rel_path}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), max(s, int(end_line)))
        return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))

    def run_unittest(self, test_target: str, *, timeout_sec: int = 20) -> Dict[str, Any]:
        t_path = self._safe_path(test_target)
        if not t_path.exists():
            return {"passed": False, "returncode": -1, "output": f"Test target not found: {test_target}"}
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", str(t_path)],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            timeout=int(timeout_sec),
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return {"passed": proc.returncode == 0, "returncode": proc.returncode, "output": out[-1500:]}

    def verify_file_replacement_in_temp(
        self,
        rel_target: str,
        old_snippet: str,
        new_snippet: str,
        test_code: str,
        *,
        timeout_sec: int = 10,
    ) -> Dict[str, Any]:
        """Apply a candidate fix in an isolated temp directory and run regression tests."""
        src = self._safe_path(rel_target)
        if not src.is_file():
            return {"resolved": False, "reason": "missing_target"}
        orig = src.read_text(encoding="utf-8", errors="replace")
        if old_snippet not in orig:
            return {"resolved": False, "reason": "old_snippet_not_found"}
        patched = orig.replace(old_snippet, new_snippet, 1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dst = td_p / Path(rel_target).name
            dst.write_text(patched, encoding="utf-8")
            test_f = td_p / "test_candidate_fix.py"
            test_f.write_text(f"import sys; sys.path.insert(0, {str(td_p)!r})\n" + test_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(test_f)],
                    cwd=str(td_p),
                    capture_output=True,
                    text=True,
                    timeout=int(timeout_sec),
                )
                return {
                    "resolved": proc.returncode == 0,
                    "returncode": proc.returncode,
                    "output": ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1000:],
                }
            except Exception as exc:
                return {"resolved": False, "reason": str(exc)}


class SpecialistRuntime:
    """Unified runtime executing Specialist Modes on Track A (Ollama) or Track B (AIXZero)."""

    def __init__(
        self,
        repo_root: Path,
        *,
        sme_db_path: Optional[Path] = None,
        adapter: Any = None,
        ollama_model: str = "deepseek-r1:1.5b",
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.tools = RepoToolSandbox(self.repo_root)
        self.sme_db_path = Path(sme_db_path) if sme_db_path is not None else (self.repo_root / "aix_zero/autopilot_state/real_sme_shards.sqlite3")
        self.retriever = SMEShardRetriever(self.sme_db_path) if self.sme_db_path.is_file() else None
        self.adapter = adapter
        self.ollama_model = str(ollama_model)

    def retrieve_mode_context(self, prompt: str, mode_id: str, *, top_k: int = 2) -> str:
        if self.retriever is None:
            return ""
        spec = DEFAULT_SPECIALIST_MODES.get(mode_id, DEFAULT_SPECIALIST_MODES["general"])
        all_hits: List[Dict[str, Any]] = []
        for sh in spec.shard_ids[:2]:
            all_hits.extend(self.retriever.query(prompt, top_k=top_k, shard_filter=sh))
        if not all_hits:
            all_hits = self.retriever.query(prompt, top_k=top_k)
        ranked = hybrid_rerank_hits(prompt, all_hits, min_hybrid_score=0.10)[:top_k]
        return format_retrieved_context(ranked, max_chars=450) if ranked else ""

    def _call_ollama(self, prompt: str, *, max_tokens: int = 192, timeout_sec: int = 45) -> Optional[str]:
        try:
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps(
                    {
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "think": False,
                        "stream": False,
                        "options": {"num_predict": int(max_tokens), "temperature": 0.0},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=int(timeout_sec)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("response", "")).strip()
        except Exception:
            return None

    def _generate(self, prompt: str, *, backend: str = "aix", max_new_tokens: int = 128) -> str:
        if backend == "ollama":
            out = self._call_ollama(prompt, max_tokens=max_new_tokens)
            if out is not None:
                return out
        if self.adapter is not None:
            rep = self.adapter.chat_reply([{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens)
            return str(rep.get("reply", ""))
        return ""

    def run(
        self,
        prompt: str,
        *,
        explicit_mode: Optional[str] = None,
        backend: str = "aix",
        max_new_tokens: int = 128,
    ) -> Dict[str, Any]:
        route = route_specialist_task(prompt, explicit_mode=explicit_mode)
        modes = route["modes"]
        if route["execution_plan"] == "two_turn_chain" and len(modes) >= 2:
            # Turn 1: Finance specialist defines verified quantitative spec
            ctx1 = self.retrieve_mode_context(prompt, modes[0])
            spec1 = DEFAULT_SPECIALIST_MODES[modes[0]]
            p1 = f"{spec1.system_directive}\n{ctx1}\nDefine the exact formulas and JSON spec for: {prompt}"
            turn1_out = self._generate(p1, backend=backend, max_new_tokens=max_new_tokens)
            # Turn 2: Programmer specialist implements from the Turn 1 spec
            ctx2 = self.retrieve_mode_context(prompt, modes[1])
            spec2 = DEFAULT_SPECIALIST_MODES[modes[1]]
            p2 = f"{spec2.system_directive}\n{ctx2}\nSpec from {modes[0]}:\n{turn1_out[:400]}\nImplement verified Python for: {prompt}"
            turn2_out = self._generate(p2, backend=backend, max_new_tokens=max_new_tokens)
            return {
                "route": route,
                "turn_1_mode": modes[0],
                "turn_1_output": turn1_out,
                "turn_2_mode": modes[1],
                "final_output": turn2_out,
            }

        m_id = modes[0]
        spec = DEFAULT_SPECIALIST_MODES[m_id]
        ctx = self.retrieve_mode_context(prompt, m_id)
        tool_note = ""
        if m_id == "programmer":
            # Proactive repo grep for mentioned identifiers
            idents = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", prompt) if w.lower() not in ("code", "python", "function")][:2]
            grep_hits: List[str] = []
            for ident in idents:
                grep_hits.extend(self.tools.repo_grep(re.escape(ident), limit=3))
            if grep_hits:
                tool_note = "[REPO_GREP]\n" + "\n".join(grep_hits[:5]) + "\n"
        full_p = f"{spec.system_directive}\n{ctx}\n{tool_note}Task: {prompt}"
        out = self._generate(full_p, backend=backend, max_new_tokens=max_new_tokens)
        return {
            "route": route,
            "mode": m_id,
            "sme_context_used": bool(ctx),
            "repo_grep_used": bool(tool_note),
            "final_output": out,
        }


def benchmark_programmer_three_arms(
    repo_root: Path,
    *,
    adapter: Any = None,
    backend: str = "aix",
    ollama_model: str = "deepseek-r1:1.5b",
) -> Dict[str, Any]:
    """Compare Base+Tools vs Specialist(SME+Tools) vs Reference Control on isolated AIX repo bug-fix tasks."""
    rt = SpecialistRuntime(repo_root, adapter=adapter, ollama_model=ollama_model)
    tasks = [
        {
            "task_id": "fix_clamp_density",
            "rel_target": "aix_zero/real_corpus_pipeline.py",
            "prompt": "Fix density clamping in merge_checkpoints_ties_dare so keep_p is clamped to [0.05, 1.0].",
            "old_snippet": "def clamp_density(d: float) -> float:\n    return float(d)",
            "target_code": "def clamp_density(d: float) -> float:\n    return float(d)\n",
            "reference_fix": "def clamp_density(d: float) -> float:\n    return max(0.05, min(1.0, float(d)))",
            "test_code": "import unittest\nfrom target_mod import clamp_density\nclass T(unittest.TestCase):\n    def test_clamp(self):\n        self.assertEqual(clamp_density(0.0), 0.05)\n        self.assertEqual(clamp_density(2.0), 1.0)\n        self.assertEqual(clamp_density(0.7), 0.7)\nif __name__ == '__main__': unittest.main()\n",
        },
        {
            "task_id": "fix_mscale_yarn",
            "rel_target": "aix_zero/architecture.py",
            "prompt": "Fix YaRN attention temperature mscale formula: 0.1 * math.log(factor) + 1.0 for factor > 1.0.",
            "old_snippet": "def yarn_mscale(factor: float) -> float:\n    return 1.0",
            "target_code": "import math\ndef yarn_mscale(factor: float) -> float:\n    return 1.0\n",
            "reference_fix": "def yarn_mscale(factor: float) -> float:\n    return 0.1 * math.log(factor) + 1.0 if factor > 1.0 else 1.0",
            "test_code": "import unittest\nfrom target_mod import yarn_mscale\nclass T(unittest.TestCase):\n    def test_mscale(self):\n        self.assertEqual(yarn_mscale(1.0), 1.0)\n        self.assertGreater(yarn_mscale(4.0), 1.1)\nif __name__ == '__main__': unittest.main()\n",
        },
    ]

    def _eval_patch(t: Dict[str, Any], new_code: str) -> bool:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "target_mod.py").write_text(
                t["target_code"].replace(t["old_snippet"], new_code, 1) if t["old_snippet"] in t["target_code"] else new_code,
                encoding="utf-8",
            )
            tf = td_p / "test_fix.py"
            tf.write_text(f"import sys; sys.path.insert(0, {str(td_p)!r})\n" + t["test_code"], encoding="utf-8")
            proc = subprocess.run([sys.executable, "-I", str(tf)], cwd=str(td_p), capture_output=True, text=True, timeout=5)
            return proc.returncode == 0

    arms: Dict[str, Dict[str, Any]] = {
        "base_with_tools": {"resolved": 0, "total": len(tasks), "latency_s": 0.0},
        "specialist_sme_with_tools": {"resolved": 0, "total": len(tasks), "latency_s": 0.0},
        "reference_control": {"resolved": 0, "total": len(tasks), "latency_s": 0.0},
    }

    for t in tasks:
        # Arm 1: Base + Tools (no SME shards)
        t0 = time.perf_counter()
        out_base = rt._generate(f"Write Python function:\n{t['prompt']}", backend=backend, max_new_tokens=96)
        arms["base_with_tools"]["latency_s"] += time.perf_counter() - t0
        if _eval_patch(t, out_base):
            arms["base_with_tools"]["resolved"] += 1

        # Arm 2: Specialist SME + Repo Tools
        t1 = time.perf_counter()
        out_spec = rt.run(t["prompt"], explicit_mode="programmer", backend=backend, max_new_tokens=96)["final_output"]
        arms["specialist_sme_with_tools"]["latency_s"] += time.perf_counter() - t1
        if _eval_patch(t, out_spec):
            arms["specialist_sme_with_tools"]["resolved"] += 1

        # Arm 3: Reference Control
        t2 = time.perf_counter()
        if _eval_patch(t, t["reference_fix"]):
            arms["reference_control"]["resolved"] += 1
        arms["reference_control"]["latency_s"] += time.perf_counter() - t2

    for k in arms:
        arms[k]["latency_s"] = round(arms[k]["latency_s"], 3)
        arms[k]["resolve_rate"] = round(arms[k]["resolved"] / max(1, arms[k]["total"]), 4)
    return {"backend": backend, "arms": arms}

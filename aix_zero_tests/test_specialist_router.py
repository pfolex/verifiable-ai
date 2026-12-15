"""Unit tests for SpecialistModeRouter, RepoToolSandbox, Cross-Domain 2-Turn Chain & 3-Arm Programmer Benchmark."""

from __future__ import annotations

from pathlib import Path
import unittest

from aix_zero.specialist_router import (
    RepoToolSandbox,
    SpecialistRuntime,
    benchmark_programmer_three_arms,
    route_specialist_task,
)


class _DummyAdapter:
    def chat_reply(self, messages, *, max_new_tokens=128):
        txt = str(messages[-1]["content"])
        if "Define the exact formulas" in txt:
            return {"reply": '{"cagr": "(end/start)**(1/years) - 1"}'}
        if "density clamping" in txt and "[REPO_GREP]" in txt:
            return {"reply": "def clamp_density(d: float) -> float:\n    return max(0.05, min(1.0, float(d)))"}
        return {"reply": "def ok(): return True"}


class SpecialistRouterTest(unittest.TestCase):
    def test_routing_single_and_cross_domain(self) -> None:
        r_prog = route_specialist_task("Fix bug in aix_zero/architecture.py")
        self.assertEqual(r_prog["modes"], ["programmer"])
        self.assertEqual(r_prog["execution_plan"], "single_mode")

        r_fin = route_specialist_task("Calculate compound interest and portfolio ROI")
        self.assertEqual(r_fin["modes"], ["finance"])

        r_cross = route_specialist_task("Build a portfolio tracker with CAGR and Sharpe ratio")
        self.assertEqual(r_cross["modes"], ["finance", "programmer"])
        self.assertEqual(r_cross["execution_plan"], "two_turn_chain")

        r_exp = route_specialist_task("Hello", explicit_mode="programmer")
        self.assertEqual(r_exp["modes"], ["programmer"])

    def test_repo_tool_sandbox_and_runtime_chain(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tools = RepoToolSandbox(repo_root)
        hits = tools.repo_grep(r"class PrefixKVCache", subdir="aix_zero", limit=5)
        self.assertTrue(any("architecture.py" in h for h in hits))
        snippet = tools.repo_read("aix_zero/bpe_tokenizer.py", start_line=1, end_line=10)
        self.assertIn("1:", snippet)

        with self.assertRaises(ValueError):
            tools.repo_read("../../etc/passwd")

        rt = SpecialistRuntime(repo_root, adapter=_DummyAdapter())
        res = rt.run("Build a portfolio tracker with CAGR", backend="aix")
        self.assertEqual(res["turn_1_mode"], "finance")
        self.assertEqual(res["turn_2_mode"], "programmer")
        self.assertIn("cagr", res["turn_1_output"])

        b_rep = benchmark_programmer_three_arms(repo_root, adapter=_DummyAdapter(), backend="aix")
        self.assertEqual(b_rep["arms"]["reference_control"]["resolve_rate"], 1.0)
        self.assertEqual(b_rep["arms"]["specialist_sme_with_tools"]["resolved"], 1)


if __name__ == "__main__":
    unittest.main()

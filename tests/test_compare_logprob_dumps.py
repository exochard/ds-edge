#!/usr/bin/env python3
"""Focused tests for the paired local logprob control."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "compare_logprob_dumps.py"
SPEC = importlib.util.spec_from_file_location("compare_logprob_dumps", SCRIPT)
assert SPEC and SPEC.loader
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def dump(*, selected: int = 7, alternate: int = 8, logit: float = 4.0,
         prompt_tokens: int = 12) -> dict:
    return {
        "source": "ds4",
        "prompt_tokens": prompt_tokens,
        "ctx": 128,
        "top_k": 2,
        "steps": [{
            "selected": {"id": selected},
            "top_logprobs": [
                {"token": {"id": selected}, "logit": logit},
                {"token": {"id": alternate}, "logit": logit - 1.0},
            ],
        }],
    }


class CompareLogprobDumpsTests(unittest.TestCase):
    def test_identical_control_passes(self) -> None:
        self.assertIn("PASS", gate.compare(dump(), dump(), 1.0, 0.05))

    def test_selected_token_drift_fails(self) -> None:
        with self.assertRaisesRegex(gate.ComparisonError, "selected token differs"):
            gate.compare(dump(), dump(selected=9), 1.0, 0.05)

    def test_top_k_drift_fails(self) -> None:
        with self.assertRaisesRegex(gate.ComparisonError, "top-k overlap"):
            gate.compare(dump(), dump(alternate=10), 1.0, 0.05)

    def test_logit_drift_fails(self) -> None:
        with self.assertRaisesRegex(gate.ComparisonError, "logit delta"):
            gate.compare(dump(), dump(logit=4.2), 1.0, 0.05)

    def test_run_metadata_drift_fails(self) -> None:
        with self.assertRaisesRegex(gate.ComparisonError, "prompt_tokens"):
            gate.compare(dump(), dump(prompt_tokens=13), 1.0, 0.05)


if __name__ == "__main__":
    unittest.main()

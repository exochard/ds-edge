#!/usr/bin/env python3
"""Compare two deterministic ``ds4 --dump-logprobs`` controls.

This is intentionally a paired regression gate, not a claim of fidelity to a
hosted model. Both dumps must use the same prompt, context, and top-k so an
inference change can be rejected before it is considered for a speed result.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


class ComparisonError(ValueError):
    pass


def load_dump(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ComparisonError(f"{path}: root must be an object")
    steps = value.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ComparisonError(f"{path}: steps must be a non-empty array")
    return value


def integer(value: Any, label: str) -> int:
    if not isinstance(value, int):
        raise ComparisonError(f"{label} must be an integer")
    return value


def top_by_id(step: dict[str, Any], label: str) -> dict[int, float]:
    values = step.get("top_logprobs")
    if not isinstance(values, list) or not values:
        raise ComparisonError(f"{label}: top_logprobs must be a non-empty array")
    result: dict[int, float] = {}
    for index, item in enumerate(values):
        if not isinstance(item, dict) or not isinstance(item.get("token"), dict):
            raise ComparisonError(f"{label}: invalid top_logprobs[{index}]")
        token_id = integer(item["token"].get("id"), f"{label}: token id")
        logit = item.get("logit")
        if not isinstance(logit, (int, float)) or not math.isfinite(logit):
            raise ComparisonError(f"{label}: token {token_id} has invalid logit")
        result[token_id] = float(logit)
    return result


def compare(baseline: dict[str, Any], candidate: dict[str, Any],
            min_top_overlap: float, max_logit_delta: float) -> str:
    for name in ("source", "prompt_tokens", "ctx", "top_k"):
        if baseline.get(name) != candidate.get(name):
            raise ComparisonError(
                f"run metadata differs for {name}: "
                f"{baseline.get(name)!r} != {candidate.get(name)!r}"
            )

    base_steps = baseline["steps"]
    candidate_steps = candidate["steps"]
    if len(base_steps) != len(candidate_steps):
        raise ComparisonError(
            f"step count differs: {len(base_steps)} != {len(candidate_steps)}"
        )

    total_top = 0
    shared_top = 0
    max_delta = 0.0
    for index, (base_step, candidate_step) in enumerate(zip(base_steps, candidate_steps)):
        if not isinstance(base_step, dict) or not isinstance(candidate_step, dict):
            raise ComparisonError(f"step {index}: expected objects")
        base_selected = integer(
            base_step.get("selected", {}).get("id"), f"step {index}: baseline selected id"
        )
        candidate_selected = integer(
            candidate_step.get("selected", {}).get("id"),
            f"step {index}: candidate selected id",
        )
        if base_selected != candidate_selected:
            raise ComparisonError(
                f"step {index}: selected token differs: "
                f"{base_selected} != {candidate_selected}"
            )

        base_top = top_by_id(base_step, f"step {index}: baseline")
        candidate_top = top_by_id(candidate_step, f"step {index}: candidate")
        overlap = set(base_top).intersection(candidate_top)
        ratio = len(overlap) / len(base_top)
        if ratio < min_top_overlap:
            raise ComparisonError(
                f"step {index}: top-k overlap {len(overlap)}/{len(base_top)} "
                f"is below {min_top_overlap:.3f}"
            )
        total_top += len(base_top)
        shared_top += len(overlap)
        for token_id in overlap:
            max_delta = max(max_delta, abs(base_top[token_id] - candidate_top[token_id]))

    if max_delta > max_logit_delta:
        raise ComparisonError(
            f"maximum top-k logit delta {max_delta:.6g} exceeds "
            f"{max_logit_delta:.6g}"
        )
    return (
        f"logprob-control: PASS steps={len(base_steps)} "
        f"selected=identical top-overlap={shared_top}/{total_top} "
        f"max-logit-delta={max_delta:.6g}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-top-overlap", type=float, default=1.0)
    parser.add_argument("--max-logit-delta", type=float, default=0.05)
    args = parser.parse_args()
    if not 0.0 <= args.min_top_overlap <= 1.0:
        parser.error("--min-top-overlap must be in [0, 1]")
    if args.max_logit_delta < 0.0:
        parser.error("--max-logit-delta must be non-negative")
    try:
        print(compare(load_dump(args.baseline), load_dump(args.candidate),
                      args.min_top_overlap, args.max_logit_delta))
    except ComparisonError as exc:
        print(f"logprob-control: FAIL {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

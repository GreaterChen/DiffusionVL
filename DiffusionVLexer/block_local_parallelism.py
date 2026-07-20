#!/usr/bin/env python3
"""Parallelism schedules for DiffusionVL block-local decoding."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any


def paper_constant_topk_schedule(block_size: int, steps: int) -> list[int]:
    """Return the paper-level static schedule k=min(ceil(D/S), remaining)."""
    if block_size < 0 or steps < 0:
        raise ValueError("block_size and steps must be non-negative")
    if block_size == 0:
        return []
    if steps == 0:
        return []
    k = math.ceil(block_size / steps)
    remaining = block_size
    out: list[int] = []
    for _ in range(steps):
        take = min(k, remaining)
        out.append(take)
        remaining -= take
        if remaining <= 0:
            break
    return out


def official_transfer_schedule(block_size: int, steps: int) -> list[int]:
    """Mirror DiffusionVL's get_bd3lm_num_transfer_tokens implementation."""
    if block_size < 0 or steps < 0:
        raise ValueError("block_size and steps must be non-negative")
    if steps == 0:
        return [0]
    base = block_size // steps
    remainder = block_size % steps
    return [base + (1 if i < remainder else 0) for i in range(steps + 1)]


def apply_schedule_until_empty(schedule: list[int], initial_masks: int) -> list[int]:
    """Apply a transfer schedule with k=min(requested, remaining_masks)."""
    if initial_masks < 0:
        raise ValueError("initial_masks must be non-negative")
    remaining = initial_masks
    actual: list[int] = []
    for requested in schedule:
        take = min(max(int(requested), 0), remaining)
        actual.append(take)
        remaining -= take
        if remaining == 0:
            actual.extend([0] * (len(schedule) - len(actual)))
            break
    return actual


def teacher_k1_schedule(num_units: int) -> list[int]:
    if num_units < 0:
        raise ValueError("num_units must be non-negative")
    return [1] * num_units


def schedule_summary(block_size: int, steps: int) -> dict[str, Any]:
    paper = paper_constant_topk_schedule(block_size, steps)
    official = official_transfer_schedule(block_size, steps)
    return {
        "block_size": block_size,
        "steps": steps,
        "paper_constant_topk_schedule": paper,
        "paper_actual": apply_schedule_until_empty(paper, block_size),
        "official_transfer_schedule": official,
        "official_actual": apply_schedule_until_empty(official, block_size),
        "official_has_extra_noop_iteration": (
            len(official) > 0 and apply_schedule_until_empty(official, block_size)[-1] == 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(schedule_summary(args.block_size, args.steps), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

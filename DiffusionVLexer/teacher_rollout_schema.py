#!/usr/bin/env python3
"""Schema and validation helpers for block-local DiffusionVL teacher rollout."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "diffusionvl_block_local_teacher_rollout.v1"
MASK_TOKEN_ID = 151671


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rank_mapping(reveal_order_expanded: list[int]) -> dict[str, int]:
    return {str(int(pos)): rank for rank, pos in enumerate(reveal_order_expanded)}


def select_argmax_position(candidate_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest predicted-token confidence, tying by lower position."""
    if not candidate_scores:
        raise ValueError("candidate_scores must be non-empty")
    return max(
        candidate_scores,
        key=lambda row: (
            float(row["predicted_token_confidence"]),
            -int(row["expanded_position"]),
        ),
    )


def apply_gold_reveal_state(
    state_ids: list[int],
    *,
    local_position: int,
    gold_token_id: int,
) -> list[int]:
    if local_position < 0 or local_position >= len(state_ids):
        raise IndexError(local_position)
    out = list(state_ids)
    out[local_position] = int(gold_token_id)
    return out


def make_step(
    *,
    step_index: int,
    selected_expanded_position: int,
    block_size: int,
    gold_token_id: int,
    predicted_token_id: int,
    predicted_token_confidence: float,
    gold_token_confidence: float,
    entropy: float,
    correctness: bool,
    remaining_mask_count: int,
    candidate_scores: list[dict[str, Any]],
    state_after_selected_gold_token_id: int,
    unrevealed_positions_after: list[int],
) -> dict[str, Any]:
    selected_expanded_position = int(selected_expanded_position)
    return {
        "step_index": int(step_index),
        "selected_expanded_position": selected_expanded_position,
        "selected_local_position": selected_expanded_position % int(block_size),
        "gold_token_id": int(gold_token_id),
        "predicted_token_id": int(predicted_token_id),
        "predicted_token_confidence": float(predicted_token_confidence),
        "gold_token_confidence": float(gold_token_confidence),
        "entropy": float(entropy),
        "correctness": bool(correctness),
        "remaining_mask_count": int(remaining_mask_count),
        "candidate_scores": candidate_scores,
        "state_after_selected_gold_token_id": int(state_after_selected_gold_token_id),
        "unrevealed_positions_after": [int(pos) for pos in unrevealed_positions_after],
    }


def make_block_rollout_record(
    *,
    example_id: str,
    teacher_checkpoint: dict[str, Any],
    block_size: int,
    block_id: int,
    eligible_positions: list[int],
    steps: list[dict[str, Any]],
    selection_policy: str = "official_low_confidence_static_argmax_predicted_token_confidence",
    state_update: str = "gold_reveal",
    tokens_per_step: int = 1,
    target_source: str = "ground_truth",
    aligned_eos_positions: list[int] | None = None,
    noneligible_unchanged: bool = True,
    previous_clean_blocks_unchanged: bool = True,
    teacher_forward_count: int | None = None,
    prefill_forward_count: int = 0,
    store_forward_count: int = 0,
    teacher_forward_shapes: dict[str, Any] | None = None,
    failure_reason: str | None = None,
) -> dict[str, Any]:
    eligible_positions = [int(pos) for pos in eligible_positions]
    reveal_order_expanded = [int(step["selected_expanded_position"]) for step in steps]
    return {
        "schema_version": SCHEMA_VERSION,
        "example_id": example_id,
        "teacher_checkpoint": teacher_checkpoint,
        "block_size": int(block_size),
        "selection_policy": selection_policy,
        "state_update": state_update,
        "target_source": target_source,
        "tokens_per_step": int(tokens_per_step),
        "trajectory_unit": "token",
        "temperature": 0,
        "block_id": int(block_id),
        "eligible_positions": eligible_positions,
        "aligned_eos_positions": [int(pos) for pos in (aligned_eos_positions or [])],
        "steps": steps,
        "reveal_order_expanded": reveal_order_expanded,
        "reveal_order_local": [pos % int(block_size) for pos in reveal_order_expanded],
        "rank_mapping": rank_mapping(reveal_order_expanded),
        "rollout_complete": len(reveal_order_expanded) == len(eligible_positions),
        "teacher_forward_count": int(teacher_forward_count if teacher_forward_count is not None else len(steps)),
        "prefill_forward_count": int(prefill_forward_count),
        "store_forward_count": int(store_forward_count),
        "teacher_forward_shapes": teacher_forward_shapes or {},
        "noneligible_unchanged": bool(noneligible_unchanged),
        "previous_clean_blocks_unchanged": bool(previous_clean_blocks_unchanged),
        "failure_reason": failure_reason,
    }


def validate_rollout_record(record: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    if record.get("schema_version") != SCHEMA_VERSION:
        issues.append("schema_version_mismatch")

    block_size = int(record.get("block_size", 0) or 0)
    block_id = int(record.get("block_id", -1))
    if block_size <= 0:
        issues.append("bad_block_size")

    eligible = [int(pos) for pos in record.get("eligible_positions", [])]
    reveal = [int(pos) for pos in record.get("reveal_order_expanded", [])]
    steps = record.get("steps", [])

    if len(reveal) != len(set(reveal)):
        issues.append("reveal_order_has_duplicates")
    if set(reveal) != set(eligible):
        issues.append("reveal_order_not_equal_eligible_positions")
    if len(steps) != len(eligible):
        issues.append("trajectory_length_not_equal_eligible_count")
    if len(reveal) != len(steps):
        issues.append("reveal_order_length_not_equal_steps")

    aligned_eos = {int(pos) for pos in record.get("aligned_eos_positions", [])}
    if aligned_eos.intersection(reveal):
        issues.append("aligned_eos_in_reveal_order")

    for pos in eligible:
        if block_size > 0 and pos // block_size != block_id:
            issues.append(f"eligible_position_wrong_block:{pos}")

    for step_index, step in enumerate(steps):
        selected = int(step.get("selected_expanded_position", -1))
        if selected not in eligible:
            issues.append(f"selected_position_not_eligible:{selected}")
        if selected in aligned_eos:
            issues.append(f"selected_aligned_eos:{selected}")
        if block_size > 0:
            if int(step.get("selected_local_position", -999)) != selected % block_size:
                issues.append(f"selected_local_position_mismatch:{selected}")
            if selected // block_size != block_id:
                issues.append(f"selected_position_wrong_block:{selected}")

        candidates = step.get("candidate_scores", [])
        if candidates:
            expected = select_argmax_position(candidates)
            if int(expected["expanded_position"]) != selected:
                issues.append(f"selected_position_not_argmax:step={step_index}")
        if int(step.get("state_after_selected_gold_token_id", -1)) != int(step.get("gold_token_id", -2)):
            issues.append(f"gold_reveal_state_mismatch:step={step_index}")
        expected_remaining = len(eligible) - step_index - 1
        if int(step.get("remaining_mask_count", -1)) != expected_remaining:
            issues.append(f"remaining_mask_count_mismatch:step={step_index}")
        unrevealed_after = {int(pos) for pos in step.get("unrevealed_positions_after", [])}
        if len(unrevealed_after) != expected_remaining:
            issues.append(f"unrevealed_after_count_mismatch:step={step_index}")
        if selected in unrevealed_after:
            issues.append(f"selected_still_unrevealed_after_gold_reveal:step={step_index}")

    if record.get("state_update") != "gold_reveal":
        issues.append("state_update_not_gold_reveal")
    if int(record.get("tokens_per_step", 0)) != 1:
        issues.append("tokens_per_step_not_one")
    if record.get("target_source") != "ground_truth":
        issues.append("target_source_not_ground_truth")
    if not record.get("rollout_complete"):
        issues.append("rollout_not_complete")
    if int(record.get("teacher_forward_count", -1)) != len(steps):
        issues.append("teacher_forward_count_mismatch")
    if not record.get("noneligible_unchanged", False):
        issues.append("noneligible_token_changed")
    if not record.get("previous_clean_blocks_unchanged", False):
        issues.append("previous_clean_blocks_changed")
    if record.get("failure_reason") is not None:
        issues.append(f"failure_reason:{record.get('failure_reason')}")

    return {"valid": not issues, "issues": issues}


def summarize_rollouts(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_example: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "block_count": 0,
        "eligible_token_count": 0,
        "teacher_forward_count": 0,
    })
    role_counts = Counter()
    valid = True
    issues: list[str] = []

    for record in records:
        result = validate_rollout_record(record)
        valid = valid and result["valid"]
        issues.extend(result["issues"])
        row = by_example[str(record.get("example_id"))]
        row["block_count"] += 1
        row["eligible_token_count"] += len(record.get("eligible_positions", []))
        row["teacher_forward_count"] += int(record.get("teacher_forward_count", 0))
        role_counts.update(["block_rollout"])

    return {
        "schema_version": SCHEMA_VERSION,
        "num_records": len(records),
        "valid": valid,
        "issues": issues,
        "by_example": dict(by_example),
        "record_type_counts": dict(role_counts),
    }

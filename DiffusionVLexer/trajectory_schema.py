#!/usr/bin/env python3
"""Schema helpers for block-local medical pseudo-trajectory distillation."""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


SCHEMA_VERSION = "block_local_ptd.v1"
TOKEN_ROLES = {
    "clinical_content",
    "nonclinical_content",
    "assistant_format",
    "aligned_eos",
    "other_special",
}
ORDER_UNIT_TYPES = {"token", "local_fragment"}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_token(
    *,
    answer_token_index: int | None,
    text_sequence_position: int | None,
    expanded_sequence_position: int | None,
    loss_target_ordinal: int | None,
    token_id: int | None,
    token_text: str,
    token_role: str,
    is_loss_target: bool,
    is_trajectory_eligible: bool,
    is_clinical_content: bool,
    exposure_weight: float = 1.0,
) -> dict[str, Any]:
    if token_role not in TOKEN_ROLES:
        raise ValueError(f"unknown token_role: {token_role}")
    return {
        "answer_token_index": answer_token_index,
        "text_sequence_position": text_sequence_position,
        "expanded_sequence_position": expanded_sequence_position,
        "loss_target_ordinal": loss_target_ordinal,
        "block_id": None,
        "position_in_block": None,
        "token_id": token_id,
        "token_text": token_text,
        "token_role": token_role,
        "is_loss_target": bool(is_loss_target),
        "is_trajectory_eligible": bool(is_trajectory_eligible),
        "is_clinical_content": bool(is_clinical_content),
        "semantic_span_id": None,
        "local_fragment_id": None,
        "cross_block_span": False,
        "num_fragments_per_span": None,
        "order_unit_id": None,
        "order_unit_type": None,
        "unit_rank_in_block": None,
        "token_rank_in_block": None,
        "reveal_group_id": None,
        "exposure_weight": float(exposure_weight),
        "visual_support": None,
        "stability": None,
        "clinical_criticality": None,
    }


def assign_block_positions(tokens: list[dict[str, Any]], block_size: int) -> None:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    for token in tokens:
        pos = token.get("expanded_sequence_position")
        if pos is None:
            token["block_id"] = None
            token["position_in_block"] = None
        else:
            token["block_id"] = int(pos) // block_size
            token["position_in_block"] = int(pos) % block_size


def build_block_summary(tokens: list[dict[str, Any]], block_size: int) -> list[dict[str, Any]]:
    grouped: dict[int | None, list[dict[str, Any]]] = defaultdict(list)
    for token in tokens:
        grouped[token.get("block_id")].append(token)

    blocks = []
    for block_id in sorted(grouped, key=lambda x: (-1 if x is None else int(x))):
        block_tokens = grouped[block_id]
        units: dict[str, dict[str, Any]] = {}
        for token in block_tokens:
            unit_id = token.get("order_unit_id")
            if not unit_id:
                continue
            unit = units.setdefault(
                unit_id,
                {
                    "order_unit_id": unit_id,
                    "order_unit_type": token.get("order_unit_type"),
                    "semantic_span_id": token.get("semantic_span_id"),
                    "local_fragment_id": token.get("local_fragment_id"),
                    "rank_in_block": token.get("unit_rank_in_block"),
                    "reveal_group_id": token.get("reveal_group_id"),
                    "token_indices": [],
                    "expanded_positions": [],
                    "exposure_weight": token.get("exposure_weight", 1.0),
                },
            )
            unit["token_indices"].append(token.get("answer_token_index"))
            unit["expanded_positions"].append(token.get("expanded_sequence_position"))

        unit_list = sorted(
            units.values(),
            key=lambda u: (999999 if u["rank_in_block"] is None else u["rank_in_block"], str(u["order_unit_id"])),
        )
        loss_targets = [t for t in block_tokens if t.get("is_loss_target")]
        target_positions = [t.get("expanded_sequence_position") for t in loss_targets if t.get("is_trajectory_eligible")]
        non_target_positions = [t.get("expanded_sequence_position") for t in loss_targets if not t.get("is_trajectory_eligible")]
        rank_validity = validate_units(unit_list)
        blocks.append(
            {
                "block_id": block_id,
                "block_size": block_size,
                "target_positions": target_positions,
                "non_target_positions": non_target_positions,
                "num_loss_targets_in_block": len(loss_targets),
                "num_trajectory_units": len(unit_list),
                "units": unit_list,
                "rank_validity": rank_validity,
            }
        )
    return blocks


def validate_units(units: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = [u.get("rank_in_block") for u in units]
    if not ranks:
        return {"valid": True, "reason": "no_trajectory_units", "expected": [], "observed": []}
    if any(rank is None for rank in ranks):
        return {"valid": False, "reason": "missing_rank", "expected": list(range(len(units))), "observed": ranks}
    observed = sorted(int(rank) for rank in ranks)
    expected = list(range(len(units)))
    return {
        "valid": observed == expected,
        "reason": "ok" if observed == expected else "not_local_permutation",
        "expected": expected,
        "observed": observed,
    }


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    if record.get("schema_version") != SCHEMA_VERSION:
        issues.append("schema_version_mismatch")
    for token in record.get("tokens", []):
        if token.get("token_role") not in TOKEN_ROLES:
            issues.append(f"bad_token_role:{token.get('token_role')}")
        if token.get("order_unit_type") is not None and token.get("order_unit_type") not in ORDER_UNIT_TYPES:
            issues.append(f"bad_order_unit_type:{token.get('order_unit_type')}")
        pos = token.get("expanded_sequence_position")
        if pos is None and (token.get("block_id") is not None or token.get("position_in_block") is not None):
            issues.append("block_set_without_expanded_position")
    for block in record.get("blocks", []):
        validity = block.get("rank_validity") or validate_units(block.get("units", []))
        if not validity.get("valid"):
            issues.append(f"invalid_rank:block={block.get('block_id')}:{validity.get('reason')}")
    return {"valid": not issues, "issues": issues}


def normalize_exposure_weights(tokens: list[dict[str, Any]], *, scope: str = "report") -> None:
    eligible = [t for t in tokens if t.get("is_trajectory_eligible")]
    if not eligible:
        return
    denom = mean([float(t.get("exposure_weight", 1.0)) for t in eligible])
    if abs(denom) < 1e-8:
        return
    for token in eligible:
        token["exposure_weight"] = float(token.get("exposure_weight", 1.0)) / denom


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    role_counts = Counter()
    total_spans = 0
    cross_spans = 0
    total_fragments = 0
    block_rows = []
    rank_valid = True
    exposure_values = []

    for record in records:
        role_counts.update(token.get("token_role") for token in record.get("tokens", []))
        spans = record.get("semantic_spans", [])
        total_spans += len(spans)
        cross_spans += sum(1 for span in spans if span.get("cross_block_span"))
        total_fragments += sum(len(span.get("fragments", [])) for span in spans)
        for token in record.get("tokens", []):
            if token.get("is_trajectory_eligible"):
                exposure_values.append(float(token.get("exposure_weight", 1.0)))
        for block in record.get("blocks", []):
            rank_valid = rank_valid and bool((block.get("rank_validity") or {}).get("valid", True))
            block_rows.append(
                {
                    "example_id": record.get("example_id"),
                    "block_id": block.get("block_id"),
                    "num_loss_targets_in_block": block.get("num_loss_targets_in_block", 0),
                    "num_trajectory_units": block.get("num_trajectory_units", 0),
                }
            )

    exposure_summary = {
        "count": len(exposure_values),
        "min": min(exposure_values) if exposure_values else None,
        "mean": mean(exposure_values) if exposure_values else None,
        "max": max(exposure_values) if exposure_values else None,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "num_records": len(records),
        "token_role_counts": dict(role_counts),
        "span_count": total_spans,
        "cross_block_span_count": cross_spans,
        "cross_block_span_rate": cross_spans / total_spans if total_spans else 0.0,
        "fragment_count": total_fragments,
        "block_target_unit_counts": block_rows,
        "rank_valid": rank_valid,
        "exposure_weight": exposure_summary,
    }


def roundtrip_record(record: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(record, ensure_ascii=False))


def adapt_legacy_row(row: dict[str, Any], *, default_block_size: int = 8) -> dict[str, Any]:
    """Convert pre-Phase-1 toy trajectory rows into the schema without claiming true blocks."""
    if row.get("schema_version") == SCHEMA_VERSION:
        return row
    token_ids = row.get("answer_token_ids") or []
    tokens_text = row.get("tokens") or row.get("token_text") or ["" for _ in token_ids]
    tokens = []
    for idx, token_id in enumerate(token_ids):
        tokens.append(
            make_token(
                answer_token_index=idx,
                text_sequence_position=idx,
                expanded_sequence_position=None,
                loss_target_ordinal=idx,
                token_id=int(token_id) if token_id is not None else None,
                token_text=str(tokens_text[idx]) if idx < len(tokens_text) else "",
                token_role="clinical_content",
                is_loss_target=True,
                is_trajectory_eligible=True,
                is_clinical_content=True,
            )
        )
    record = {
        "schema_version": SCHEMA_VERSION,
        "example_id": str(row.get("example_id") or row.get("id") or "legacy"),
        "block_size": int(row.get("block_size") or default_block_size),
        "order_source": row.get("policy") or "legacy_adapter",
        "teacher_metadata": {"legacy_format": True},
        "tokenizer_hash": None,
        "tokens": tokens,
        "semantic_spans": [],
        "blocks": [],
        "legacy_blocks": copy.deepcopy(row.get("blocks", [])),
        "diagnostics": {
            "legacy_adapter": True,
            "warning": "legacy blocks are provisional answer-index windows, not true DiffusionVL blocks",
        },
    }
    converted_blocks = []
    for legacy_block in row.get("blocks", []):
        ranks = legacy_block.get("rank_in_block") or []
        token_positions = legacy_block.get("token_positions") or []
        units = []
        for local_idx, rank in enumerate(ranks):
            token_index = token_positions[local_idx] if local_idx < len(token_positions) else local_idx
            units.append(
                {
                    "order_unit_id": f"legacy:{legacy_block.get('block_id', len(converted_blocks))}:{token_index}",
                    "order_unit_type": "token",
                    "semantic_span_id": None,
                    "local_fragment_id": None,
                    "rank_in_block": int(rank),
                    "reveal_group_id": f"legacy:{legacy_block.get('block_id', len(converted_blocks))}:{token_index}",
                    "token_indices": [token_index],
                    "expanded_positions": [None],
                    "exposure_weight": 1.0,
                }
            )
        converted_blocks.append(
            {
                "block_id": None,
                "legacy_block_id": legacy_block.get("block_id"),
                "block_size": record["block_size"],
                "target_positions": [],
                "non_target_positions": [],
                "num_loss_targets_in_block": len(ranks),
                "num_trajectory_units": len(units),
                "units": units,
                "rank_validity": validate_units(units),
                "provisional_block_source": "legacy_answer_token_index",
            }
        )
    if converted_blocks:
        record["blocks"] = converted_blocks
    return record

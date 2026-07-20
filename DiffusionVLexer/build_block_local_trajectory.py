#!/usr/bin/env python3
"""Build Phase-1 block-local schema rows from token score JSONL.

Input JSONL rows should contain token-level teacher scores, for example:

  {
    "example_id": "56345275",
    "answer_token_ids": [123, 456],
    "tokens": ["No", " effusion"],
    "confidence": [-0.2, -1.1],
    "vd": [0.1, 0.8]
  }

If expanded sequence positions are absent, block_id and position_in_block stay
null. The output must not claim answer-token ordinal blocks are true DiffusionVL
blocks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

try:
    from DiffusionVLexer.trajectory_schema import (
        SCHEMA_VERSION,
        assign_block_positions,
        build_block_summary,
        make_token,
        validate_record,
    )
except ImportError:  # pragma: no cover - script execution fallback.
    from trajectory_schema import (
        SCHEMA_VERSION,
        assign_block_positions,
        build_block_summary,
        make_token,
        validate_record,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, help="Token score JSONL.")
    parser.add_argument("--out", required=True, help="Block-local trajectory JSONL.")
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument(
        "--policy",
        default="visual_delay",
        choices=["language_easy", "language_hard", "visual_delay", "visual_anchor", "teacher_score"],
    )
    parser.add_argument("--confidence-field", default="confidence")
    parser.add_argument("--vd-field", default="vd")
    parser.add_argument("--teacher-score-field", default="teacher_score")
    parser.add_argument("--lambda-vd", type=float, default=0.5)
    parser.add_argument("--expanded-position-field", default="expanded_sequence_positions")
    parser.add_argument("--text-position-field", default="text_sequence_positions")
    parser.add_argument("--loss-ordinal-field", default="loss_target_ordinals")
    parser.add_argument("--tokenizer-hash", default=None)
    parser.add_argument("--order-source", default=None)
    parser.add_argument("--max-examples", type=int, default=0)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON") from exc


def as_float_list(row: dict[str, Any], field: str, n: int, *, default: float | None = None) -> list[float]:
    if field not in row:
        if default is None:
            raise ValueError(f"{row.get('example_id', '<unknown>')}: missing field {field!r}")
        return [default] * n
    values = row[field]
    if len(values) != n:
        raise ValueError(
            f"{row.get('example_id', '<unknown>')}: field {field!r} has {len(values)} values, expected {n}"
        )
    out = []
    for value in values:
        number = float(value)
        if not math.isfinite(number):
            number = 0.0
        out.append(number)
    return out


def zscore(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0 for _ in values]
    return [(v - mean) / std for v in values]


def compute_priority(row: dict[str, Any], args: argparse.Namespace, n: int) -> list[float]:
    confidence = as_float_list(row, args.confidence_field, n, default=0.0)
    vd = as_float_list(row, args.vd_field, n, default=0.0)

    if args.policy == "language_easy":
        return confidence
    if args.policy == "language_hard":
        return [-v for v in confidence]
    if args.policy == "visual_delay":
        conf_z = zscore(confidence)
        vd_z = zscore(vd)
        return [c - args.lambda_vd * v for c, v in zip(conf_z, vd_z)]
    if args.policy == "visual_anchor":
        conf_z = zscore(confidence)
        vd_z = zscore(vd)
        return [c + args.lambda_vd * v for c, v in zip(conf_z, vd_z)]
    if args.policy == "teacher_score":
        return as_float_list(row, args.teacher_score_field, n)
    raise ValueError(f"unknown policy: {args.policy}")


def optional_int_list(row: dict[str, Any], field: str, n: int) -> list[int | None]:
    values = row.get(field)
    if values is None:
        return [None] * n
    if len(values) != n:
        raise ValueError(f"{row.get('example_id', '<unknown>')}: field {field!r} length mismatch")
    return [None if value is None else int(value) for value in values]


def assign_score_ranks(tokens: list[dict[str, Any]], priority: list[float]) -> None:
    grouped: dict[int | None, list[dict[str, Any]]] = {}
    for token in tokens:
        if not token.get("is_trajectory_eligible"):
            continue
        grouped.setdefault(token.get("block_id"), []).append(token)
    for block_id, block_tokens in grouped.items():
        ordered = sorted(
            block_tokens,
            key=lambda token: (
                -priority[int(token["answer_token_index"])],
                10**9 if token.get("position_in_block") is None else int(token["position_in_block"]),
                int(token["answer_token_index"]),
            ),
        )
        for rank, token in enumerate(ordered):
            unit_id = f"score_token:{token['answer_token_index']}"
            token["order_unit_id"] = unit_id
            token["order_unit_type"] = "token"
            token["unit_rank_in_block"] = rank
            token["token_rank_in_block"] = rank
            token["reveal_group_id"] = unit_id
            token["visual_support"] = None
            token["stability"] = None


def convert_row(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    example_id = str(row.get("example_id") or row.get("id") or "")
    if not example_id:
        raise ValueError("row missing example_id/id")
    token_ids = row.get("answer_token_ids")
    if not isinstance(token_ids, list) or not token_ids:
        raise ValueError(f"{example_id}: missing non-empty answer_token_ids")
    n = len(token_ids)
    tokens = row.get("tokens") or row.get("token_text") or [""] * n
    if len(tokens) != n:
        raise ValueError(f"{example_id}: tokens length {len(tokens)} != answer_token_ids length {n}")

    priority = compute_priority(row, args, n)
    expanded_positions = optional_int_list(row, args.expanded_position_field, n)
    text_positions = optional_int_list(row, args.text_position_field, n)
    loss_ordinals = optional_int_list(row, args.loss_ordinal_field, n)
    schema_tokens: list[dict[str, Any]] = []
    for idx, token_id in enumerate(token_ids):
        schema_tokens.append(
            make_token(
                answer_token_index=idx,
                text_sequence_position=text_positions[idx] if text_positions[idx] is not None else idx,
                expanded_sequence_position=expanded_positions[idx],
                loss_target_ordinal=loss_ordinals[idx] if loss_ordinals[idx] is not None else idx,
                token_id=int(token_id) if token_id is not None else None,
                token_text=str(tokens[idx]),
                token_role="clinical_content",
                is_loss_target=True,
                is_trajectory_eligible=True,
                is_clinical_content=True,
            )
        )
    assign_block_positions(schema_tokens, args.block_size)
    assign_score_ranks(schema_tokens, priority)
    blocks = build_block_summary(schema_tokens, args.block_size)

    return {
        "schema_version": SCHEMA_VERSION,
        "example_id": example_id,
        "order_source": args.order_source or f"SCORE-RANK:{args.policy}",
        "teacher_metadata": {
            "phase": "phase1_offline_score_rank",
            "policy": args.policy,
            "expanded_positions_available": any(pos is not None for pos in expanded_positions),
        },
        "tokenizer_hash": args.tokenizer_hash,
        "policy": args.policy,
        "block_size": args.block_size,
        "lambda_vd": args.lambda_vd,
        "answer_token_ids": token_ids,
        "tokens_text": tokens,
        "priority": priority,
        "tokens": schema_tokens,
        "semantic_spans": [],
        "blocks": blocks,
        "diagnostics": {
            "provisional_without_expanded_positions": not any(pos is not None for pos in expanded_positions),
        },
    }


def main() -> int:
    args = parse_args()
    if args.block_size <= 0:
        raise ValueError("--block-size must be positive")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_examples = 0
    n_tokens = 0
    n_blocks = 0

    with out_path.open("w", encoding="utf-8") as out:
        for _lineno, row in iter_jsonl(Path(args.scores)):
            converted = convert_row(row, args)
            validation = validate_record(converted)
            if not validation["valid"]:
                raise ValueError(f"{converted['example_id']}: invalid schema: {validation['issues']}")
            out.write(json.dumps(converted, ensure_ascii=False) + "\n")
            n_examples += 1
            n_tokens += len(converted["answer_token_ids"])
            n_blocks += len(converted["blocks"])
            if args.max_examples and n_examples >= args.max_examples:
                break

    summary = {
        "scores": args.scores,
        "out": args.out,
        "policy": args.policy,
        "block_size": args.block_size,
        "lambda_vd": args.lambda_vd,
        "n_examples": n_examples,
        "n_tokens": n_tokens,
        "n_blocks": n_blocks,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary_out:
        path = Path(args.summary_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

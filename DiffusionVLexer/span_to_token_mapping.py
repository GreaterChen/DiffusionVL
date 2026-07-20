#!/usr/bin/env python3
"""Map clinical character spans to block-local trajectory schema records."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from DiffusionVLexer.trajectory_schema import (
        SCHEMA_VERSION,
        assign_block_positions,
        build_block_summary,
        make_token,
        normalize_exposure_weights,
        summarize_records,
        write_jsonl,
    )
except ImportError:  # pragma: no cover - script execution fallback.
    from trajectory_schema import (
        SCHEMA_VERSION,
        assign_block_positions,
        build_block_summary,
        make_token,
        normalize_exposure_weights,
        summarize_records,
        write_jsonl,
    )


TOKEN_RE = re.compile(r"\S+")


def word_tokenize_with_offsets(text: str) -> list[dict[str, Any]]:
    rows = []
    for idx, match in enumerate(TOKEN_RE.finditer(text)):
        rows.append(
            {
                "answer_token_index": idx,
                "text_sequence_position": idx,
                "token_id": 1000 + idx,
                "token_text": match.group(0),
                "char_start": match.start(),
                "char_end": match.end(),
            }
        )
    return rows


def find_span(text: str, phrase: str, *, span_id: str, span_type: str = "finding", exposure_weight: float = 1.0) -> dict[str, Any]:
    start = text.lower().find(phrase.lower())
    if start < 0:
        raise ValueError(f"phrase not found: {phrase!r}")
    return {
        "semantic_span_id": span_id,
        "text": text[start : start + len(phrase)],
        "char_start": start,
        "char_end": start + len(phrase),
        "span_type": span_type,
        "exposure_weight": exposure_weight,
    }


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def fallback_word_spans(token_offsets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spans = []
    for tok in token_offsets:
        spans.append(
            {
                "semantic_span_id": f"word_{tok['answer_token_index']:04d}",
                "text": tok["token_text"],
                "char_start": tok["char_start"],
                "char_end": tok["char_end"],
                "span_type": "word_fallback",
                "exposure_weight": 1.0,
            }
        )
    return spans


def assign_unit_ranks(tokens: list[dict[str, Any]]) -> None:
    units_by_block: dict[int | None, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for token in tokens:
        unit_id = token.get("order_unit_id")
        if unit_id:
            units_by_block[token.get("block_id")][unit_id].append(token)

    for _block_id, units in units_by_block.items():
        ordered = sorted(
            units.items(),
            key=lambda item: min(
                (
                    10**9 if t.get("position_in_block") is None else int(t["position_in_block"]),
                    10**9 if t.get("answer_token_index") is None else int(t["answer_token_index"]),
                )
                for t in item[1]
            ),
        )
        for rank, (unit_id, unit_tokens) in enumerate(ordered):
            for local_idx, token in enumerate(sorted(unit_tokens, key=lambda t: (t.get("position_in_block") is None, t.get("position_in_block") or 0))):
                token["unit_rank_in_block"] = rank
                token["token_rank_in_block"] = rank
                token["reveal_group_id"] = unit_id


def build_record_from_text(
    *,
    example_id: str,
    report_text: str,
    spans: list[dict[str, Any]] | None,
    block_size: int = 8,
    expanded_position_start: int | None = None,
    order_source: str = "manual_char_span",
    tokenizer_hash: str | None = "word_fallback_v1",
    include_assistant_format: bool = False,
    align_eos_to_block: bool = False,
    normalize_exposure: bool = False,
) -> dict[str, Any]:
    token_offsets = word_tokenize_with_offsets(report_text)
    if spans is None:
        spans = fallback_word_spans(token_offsets)

    tokens: list[dict[str, Any]] = []
    next_expanded = expanded_position_start
    loss_ordinal = 0
    if include_assistant_format:
        tokens.append(
            make_token(
                answer_token_index=None,
                text_sequence_position=None,
                expanded_sequence_position=next_expanded,
                loss_target_ordinal=loss_ordinal,
                token_id=151644,
                token_text="<|im_start|>assistant",
                token_role="assistant_format",
                is_loss_target=True,
                is_trajectory_eligible=False,
                is_clinical_content=False,
            )
        )
        loss_ordinal += 1
        if next_expanded is not None:
            next_expanded += 1

    span_by_token: dict[int, dict[str, Any]] = {}
    span_token_indices: dict[str, list[int]] = {}
    for span in spans:
        sid = str(span["semantic_span_id"])
        matched = []
        for tok in token_offsets:
            if overlap(tok["char_start"], tok["char_end"], int(span["char_start"]), int(span["char_end"])):
                matched.append(tok["answer_token_index"])
                span_by_token.setdefault(tok["answer_token_index"], span)
        span_token_indices[sid] = matched

    for tok in token_offsets:
        span = span_by_token.get(tok["answer_token_index"])
        is_clinical = span is not None and span.get("span_type") != "word_fallback"
        is_fallback = span is not None and span.get("span_type") == "word_fallback"
        role = "clinical_content" if is_clinical else "nonclinical_content"
        token = make_token(
            answer_token_index=tok["answer_token_index"],
            text_sequence_position=tok["text_sequence_position"],
            expanded_sequence_position=next_expanded,
            loss_target_ordinal=loss_ordinal,
            token_id=tok["token_id"],
            token_text=tok["token_text"],
            token_role=role,
            is_loss_target=True,
            is_trajectory_eligible=span is not None,
            is_clinical_content=is_clinical,
            exposure_weight=float(span.get("exposure_weight", 1.0)) if span else 1.0,
        )
        if span:
            token["semantic_span_id"] = str(span["semantic_span_id"])
            token["order_unit_type"] = "token" if is_fallback else "local_fragment"
        tokens.append(token)
        loss_ordinal += 1
        if next_expanded is not None:
            next_expanded += 1

    if align_eos_to_block and next_expanded is not None:
        remainder = next_expanded % block_size
        needed = 0 if remainder == 0 else block_size - remainder
        for eos_idx in range(needed):
            tokens.append(
                make_token(
                    answer_token_index=None,
                    text_sequence_position=None,
                    expanded_sequence_position=next_expanded,
                    loss_target_ordinal=loss_ordinal,
                    token_id=151645,
                    token_text="<|im_end|>",
                    token_role="aligned_eos",
                    is_loss_target=True,
                    is_trajectory_eligible=False,
                    is_clinical_content=False,
                )
            )
            loss_ordinal += 1
            next_expanded += 1

    assign_block_positions(tokens, block_size)

    semantic_spans = []
    for span in spans:
        sid = str(span["semantic_span_id"])
        indices = span_token_indices.get(sid, [])
        span_tokens = [t for t in tokens if t.get("answer_token_index") in indices]
        by_block: dict[int | None, list[dict[str, Any]]] = defaultdict(list)
        for token in span_tokens:
            by_block[token.get("block_id")].append(token)
        cross = len(by_block) > 1
        fragments = []
        for frag_idx, (block_id, frag_tokens) in enumerate(sorted(by_block.items(), key=lambda item: (-1 if item[0] is None else int(item[0])))):
            local_fragment_id = f"{sid}:frag{frag_idx}"
            for token in frag_tokens:
                token["local_fragment_id"] = local_fragment_id
                token["cross_block_span"] = cross
                token["num_fragments_per_span"] = len(by_block)
                token["order_unit_id"] = token["order_unit_id"] or (
                    f"tok:{token['answer_token_index']}" if token["order_unit_type"] == "token" else local_fragment_id
                )
            fragments.append(
                {
                    "local_fragment_id": local_fragment_id,
                    "block_id": block_id,
                    "token_indices": [t.get("answer_token_index") for t in frag_tokens],
                    "expanded_positions": [t.get("expanded_sequence_position") for t in frag_tokens],
                }
            )
        semantic_spans.append(
            {
                "semantic_span_id": sid,
                "text": span.get("text"),
                "char_start": span.get("char_start"),
                "char_end": span.get("char_end"),
                "span_type": span.get("span_type"),
                "cross_block_span": cross,
                "num_fragments_per_span": len(by_block),
                "exposure_weight": float(span.get("exposure_weight", 1.0)),
                "token_indices": indices,
                "fragments": fragments,
            }
        )

    assign_unit_ranks(tokens)
    if normalize_exposure:
        normalize_exposure_weights(tokens)
    blocks = build_block_summary(tokens, block_size)
    record = {
        "schema_version": SCHEMA_VERSION,
        "example_id": example_id,
        "block_size": block_size,
        "order_source": order_source,
        "teacher_metadata": {
            "phase": "phase1_offline",
            "source": "manual_char_span_or_word_fallback",
        },
        "tokenizer_hash": tokenizer_hash,
        "report_text": report_text,
        "tokens": tokens,
        "semantic_spans": semantic_spans,
        "blocks": blocks,
        "diagnostics": summarize_records([{"tokens": tokens, "semantic_spans": semantic_spans, "blocks": blocks}]),
    }
    return record


def cross_block_rate_for_block_size(records: list[dict[str, Any]], block_size: int) -> dict[str, Any]:
    rebuilt = []
    for record in records:
        rebuilt.append(
            build_record_from_text(
                example_id=record["example_id"],
                report_text=record["report_text"],
                spans=record.get("semantic_spans", []),
                block_size=block_size,
                expanded_position_start=0,
                include_assistant_format=any(t.get("token_role") == "assistant_format" for t in record.get("tokens", [])),
                align_eos_to_block=False,
            )
        )
    summary = summarize_records(rebuilt)
    return {
        "block_size": block_size,
        "cross_block_span_count": summary["cross_block_span_count"],
        "span_count": summary["span_count"],
        "cross_block_span_rate": summary["cross_block_span_rate"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, help="JSON list with example_id, report_text, optional spans.")
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--expanded-position-start", type=int, default=0)
    parser.add_argument("--include-assistant-format", action="store_true")
    parser.add_argument("--align-eos-to-block", action="store_true")
    args = parser.parse_args()

    examples = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    records = [
        build_record_from_text(
            example_id=str(row["example_id"]),
            report_text=row["report_text"],
            spans=row.get("spans"),
            block_size=args.block_size,
            expanded_position_start=args.expanded_position_start,
            include_assistant_format=args.include_assistant_format,
            align_eos_to_block=args.align_eos_to_block,
        )
        for row in examples
    ]
    write_jsonl(Path(args.out_jsonl), records)
    summary = summarize_records(records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary_out:
        path = Path(args.summary_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

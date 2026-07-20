#!/usr/bin/env python3
"""Diagnose Phase-1 block-local trajectory schema files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from DiffusionVLexer.span_to_token_mapping import cross_block_rate_for_block_size
    from DiffusionVLexer.trajectory_schema import adapt_legacy_row, read_jsonl, summarize_records, validate_record
except ImportError:  # pragma: no cover - script execution fallback.
    from span_to_token_mapping import cross_block_rate_for_block_size
    from trajectory_schema import adapt_legacy_row, read_jsonl, summarize_records, validate_record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--out-json", default="diagnostics/diffusionvlexer/block_local_ptd_diagnostic.json")
    parser.add_argument("--compare-block-sizes", default="8,16")
    args = parser.parse_args()

    raw_rows = read_jsonl(Path(args.trajectory))
    records = [adapt_legacy_row(row) for row in raw_rows]
    summary = summarize_records(records)
    validations = [validate_record(record) for record in records]
    summary["all_records_valid"] = all(v["valid"] for v in validations)
    summary["validation_issues"] = [v for v in validations if not v["valid"]]

    comparable = [record for record in records if record.get("report_text") and record.get("semantic_spans")]
    block_sizes = [int(x.strip()) for x in args.compare_block_sizes.split(",") if x.strip()]
    summary["cross_block_rate_by_block_size"] = [
        cross_block_rate_for_block_size(comparable, block_size) for block_size in block_sizes
    ] if comparable else []

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_records_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

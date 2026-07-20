#!/usr/bin/env python3
"""Validate DiffusionVL block-local teacher rollout JSONL records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from DiffusionVLexer.teacher_rollout_schema import read_jsonl, summarize_rollouts, validate_rollout_record
except ImportError:  # pragma: no cover
    from teacher_rollout_schema import read_jsonl, summarize_rollouts, validate_rollout_record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--summary-out", default=None)
    args = parser.parse_args()

    records = read_jsonl(Path(args.jsonl))
    per_record = [validate_rollout_record(record) for record in records]
    summary = summarize_rollouts(records)
    summary["per_record_valid"] = per_record
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.summary_out:
        path = Path(args.summary_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

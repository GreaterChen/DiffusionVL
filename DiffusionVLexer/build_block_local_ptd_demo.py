#!/usr/bin/env python3
"""Generate a synthetic block-local PTD demo trajectory and manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from DiffusionVLexer.span_to_token_mapping import build_record_from_text, find_span
    from DiffusionVLexer.trajectory_schema import summarize_records, write_jsonl
except ImportError:  # pragma: no cover - script execution fallback.
    from span_to_token_mapping import build_record_from_text, find_span
    from trajectory_schema import summarize_records, write_jsonl


def demo_examples() -> list[dict]:
    examples = []

    text = "No focal airspace opacity. No pleural effusion or pneumothorax."
    examples.append(
        {
            "example_id": "demo_normal",
            "report_text": text,
            "spans": [
                find_span(text, "No focal airspace opacity", span_id="demo_normal:s1", span_type="negated_finding"),
                find_span(text, "No pleural effusion", span_id="demo_normal:s2", span_type="negated_finding"),
                find_span(text, "pneumothorax", span_id="demo_normal:s3", span_type="negated_finding"),
            ],
        }
    )

    text = "Small bilateral pleural effusions are present with mild bibasilar atelectasis."
    examples.append(
        {
            "example_id": "demo_effusion",
            "report_text": text,
            "spans": [
                find_span(text, "Small bilateral pleural effusions", span_id="demo_effusion:s1", span_type="finding"),
                find_span(text, "mild bibasilar atelectasis", span_id="demo_effusion:s2", span_type="finding"),
            ],
        }
    )

    text = "A small left apical pneumothorax is unchanged."
    examples.append(
        {
            "example_id": "demo_pneumothorax",
            "report_text": text,
            "spans": [
                find_span(
                    text,
                    "small left apical pneumothorax",
                    span_id="demo_pneumothorax:s1",
                    span_type="finding_laterality",
                    exposure_weight=1.4,
                ),
            ],
        }
    )

    text = "Moderate pulmonary edema is present with enlarged cardiac silhouette."
    examples.append(
        {
            "example_id": "demo_edema",
            "report_text": text,
            "spans": [
                find_span(text, "Moderate pulmonary edema", span_id="demo_edema:s1", span_type="finding_severity", exposure_weight=1.5),
                find_span(text, "enlarged cardiac silhouette", span_id="demo_edema:s2", span_type="finding"),
            ],
        }
    )

    text = "Right IJ central venous catheter tip projects over the lower SVC without pneumothorax."
    examples.append(
        {
            "example_id": "demo_device_cross_block",
            "report_text": text,
            "spans": [
                find_span(
                    text,
                    "catheter tip projects over the lower SVC",
                    span_id="demo_device_cross_block:s1",
                    span_type="device_position",
                    exposure_weight=1.6,
                ),
                find_span(text, "without pneumothorax", span_id="demo_device_cross_block:s2", span_type="negated_finding"),
            ],
        }
    )
    return examples


def write_manifest(path: Path, *, input_path: Path, trajectory_path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Block-Local PTD Synthetic Demo Manifest

This fixture is fully synthetic and does not copy real MIMIC-CXR reports.

## Files

- Input JSON: `{input_path}`
- Trajectory JSONL: `{trajectory_path}`

## Coverage

- normal
- pleural effusion
- pneumothorax + laterality
- pulmonary edema + severity
- support device position
- at least one intentionally cross-block clinical span

## Summary

```json
{json.dumps(summary, ensure_ascii=False, indent=2)}
```
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-out", default="DiffusionVLexer/fixtures/block_local_ptd_demo_inputs.json")
    parser.add_argument("--trajectory-out", default="diagnostics/diffusionvlexer/block_local_ptd_demo.trajectory.jsonl")
    parser.add_argument("--summary-out", default="diagnostics/diffusionvlexer/block_local_ptd_demo.summary.json")
    parser.add_argument("--manifest-out", default="diagnostics/diffusionvlexer/block_local_ptd_demo.manifest.md")
    parser.add_argument("--block-size", type=int, default=8)
    args = parser.parse_args()

    examples = demo_examples()
    input_path = Path(args.input_out)
    input_path.parent.mkdir(parents=True, exist_ok=True)
    input_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    records = [
        build_record_from_text(
            example_id=row["example_id"],
            report_text=row["report_text"],
            spans=row["spans"],
            block_size=args.block_size,
            expanded_position_start=0,
            include_assistant_format=True,
            align_eos_to_block=True,
            order_source="phase1_synthetic_manual",
        )
        for row in examples
    ]
    trajectory_path = Path(args.trajectory_out)
    write_jsonl(trajectory_path, records)
    summary = summarize_records(records)
    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_manifest(Path(args.manifest_out), input_path=input_path, trajectory_path=trajectory_path, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

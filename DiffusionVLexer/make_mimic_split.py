#!/usr/bin/env python3
"""Create deterministic train/val/test splits for DiffusionVL MIMIC JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/mimic_cxr/diffusionvl_reportgen.json")
    parser.add_argument("--train-out", default="data/mimic_cxr/diffusionvl_reportgen_train.json")
    parser.add_argument("--val-out", default="data/mimic_cxr/diffusionvl_reportgen_val.json")
    parser.add_argument("--test-out", default="data/mimic_cxr/diffusionvl_reportgen_test.json")
    parser.add_argument("--manifest-out", default="data/mimic_cxr/diffusionvl_reportgen_split.manifest.md")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--train-count", type=int, default=0, help="0 means infer from ratios.")
    parser.add_argument("--val-count", type=int, default=0, help="0 means infer from ratios.")
    parser.add_argument("--test-count", type=int, default=0, help="0 means infer from ratios.")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    return parser.parse_args()


def read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return data


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_counts(n: int, args: argparse.Namespace) -> tuple[int, int, int]:
    counts = [args.train_count, args.val_count, args.test_count]
    if any(c < 0 for c in counts):
        raise ValueError("split counts must be non-negative")
    if any(counts):
        if not all(counts):
            raise ValueError("provide all of --train-count/--val-count/--test-count or none")
        if sum(counts) != n:
            raise ValueError(f"explicit split counts sum to {sum(counts)}, but dataset has {n} rows")
        return args.train_count, args.val_count, args.test_count

    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if total_ratio <= 0:
        raise ValueError("split ratios must sum to a positive value")
    train_n = int(round(n * args.train_ratio / total_ratio))
    val_n = int(round(n * args.val_ratio / total_ratio))
    test_n = n - train_n - val_n
    if test_n < 0:
        val_n += test_n
        test_n = 0
    return train_n, val_n, test_n


def require_unique_ids(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for idx, row in enumerate(rows):
        eid = str(row.get("id") or "")
        if not eid:
            raise ValueError(f"row {idx} is missing id")
        if eid in seen:
            duplicates.append(eid)
        seen.add(eid)
    if duplicates:
        sample = ", ".join(duplicates[:5])
        raise ValueError(f"duplicate ids found: {sample}")


def write_manifest(
    path: Path,
    *,
    input_path: Path,
    train_path: Path,
    val_path: Path,
    test_path: Path,
    seed: int,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# DiffusionVL MIMIC-CXR Split Manifest

## Source

- Input: `{input_path}`
- Input SHA256: `{sha256_file(input_path)}`
- Seed: `{seed}`

## Outputs

- Train: `{train_path}` ({len(train_rows)} examples)
- Val: `{val_path}` ({len(val_rows)} examples)
- Test: `{test_path}` ({len(test_rows)} examples)

## First IDs

- Train first 10: `{[row["id"] for row in train_rows[:10]]}`
- Val first 10: `{[row["id"] for row in val_rows[:10]]}`
- Test first 10: `{[row["id"] for row in test_rows[:10]]}`

## Notes

This split is deterministic and intended for pipeline validation. For formal
MIMIC-CXR experiments, prefer the official dataset split or a project-wide
patient/study-level split if available.
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    rows = read_json(input_path)
    require_unique_ids(rows)

    train_n, val_n, test_n = split_counts(len(rows), args)
    shuffled = list(rows)
    rng = random.Random(args.seed)
    rng.shuffle(shuffled)

    train_rows = shuffled[:train_n]
    val_rows = shuffled[train_n : train_n + val_n]
    test_rows = shuffled[train_n + val_n : train_n + val_n + test_n]

    train_path = Path(args.train_out)
    val_path = Path(args.val_out)
    test_path = Path(args.test_out)
    write_json(train_path, train_rows)
    write_json(val_path, val_rows)
    write_json(test_path, test_rows)
    write_manifest(
        Path(args.manifest_out),
        input_path=input_path,
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        seed=args.seed,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
    )

    summary = {
        "input": str(input_path),
        "seed": args.seed,
        "n_total": len(rows),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "train_out": str(train_path),
        "val_out": str(val_path),
        "test_out": str(test_path),
        "manifest_out": args.manifest_out,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

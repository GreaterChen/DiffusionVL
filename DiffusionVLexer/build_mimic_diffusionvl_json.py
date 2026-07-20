#!/usr/bin/env python3
"""Convert canonical MIMIC-CXR report rows to DiffusionVL training JSON.

Input format is the local canonical JSONL used by previous diagnostics:

  {"example_id", "image_path", "question", "answer", ...}

Output format is the official DiffusionVL/LLaVA training JSON array:

  [
    {
      "id": "...",
      "image": "...",
      "conversations": [
        {"from": "human", "value": "<image>\\n..."},
        {"from": "gpt", "value": "..."}
      ]
    }
  ]
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any


DEFAULT_PROMPT = "Generate a chest X-ray radiology report describing the findings and impression."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/mimic_cxr/reportgen.jsonl")
    parser.add_argument("--out", default="data/mimic_cxr/diffusionvl_reportgen.json")
    parser.add_argument(
        "--val-out",
        default=None,
        help="Optional validation JSON output. If set, --val-fraction is used.",
    )
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--prompt", default=None, help="Override the question/prompt in each row.")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means keep all rows.")
    parser.add_argument("--min-words", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.0)
    parser.add_argument(
        "--image-mode",
        default="as_is",
        choices=["as_is", "absolute", "relative_to_image_folder"],
        help=(
            "as_is preserves row['image_path']; absolute writes absolute paths; "
            "relative_to_image_folder writes paths relative to --image-folder."
        ),
    )
    parser.add_argument(
        "--image-folder",
        default=".",
        help="Base folder used only when --image-mode relative_to_image_folder.",
    )
    parser.add_argument(
        "--require-images",
        action="store_true",
        help="Skip rows whose image path cannot be found from the current machine.",
    )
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


def normalize_image_path(path_text: str, *, mode: str, image_folder: Path) -> str:
    path = Path(path_text)
    if mode == "as_is":
        return path_text
    if mode == "absolute":
        return str(path.expanduser().resolve())
    if mode == "relative_to_image_folder":
        base = image_folder.expanduser().resolve()
        full = path.expanduser().resolve()
        return os.path.relpath(full, base)
    raise ValueError(f"Unknown image mode: {mode}")


def image_exists(path_text: str, *, mode: str, image_folder: Path) -> bool:
    if mode == "relative_to_image_folder":
        return (image_folder / path_text).exists()
    return Path(path_text).exists()


def convert_row(row: dict[str, Any], *, prompt_override: str | None, image_mode: str, image_folder: Path) -> dict[str, Any]:
    example_id = str(row.get("example_id") or row.get("id") or "")
    if not example_id:
        raise ValueError("row missing example_id/id")
    answer = (row.get("answer") or "").strip()
    if not answer:
        raise ValueError(f"{example_id}: empty answer")
    question = (prompt_override or row.get("question") or DEFAULT_PROMPT).strip()
    image_path = row.get("image_path") or row.get("image")
    if not image_path:
        raise ValueError(f"{example_id}: missing image_path/image")
    image = normalize_image_path(str(image_path), mode=image_mode, image_folder=image_folder)
    return {
        "id": example_id,
        "image": image,
        "conversations": [
            {"from": "human", "value": f"<image>\n{question}"},
            {"from": "gpt", "value": answer},
        ],
    }


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    image_folder = Path(args.image_folder)
    rows: list[dict[str, Any]] = []
    skipped = {"short_answer": 0, "missing_image": 0}

    for _lineno, row in iter_jsonl(input_path):
        answer = (row.get("answer") or "").strip()
        if args.min_words and len(answer.split()) < args.min_words:
            skipped["short_answer"] += 1
            continue
        converted = convert_row(
            row,
            prompt_override=args.prompt,
            image_mode=args.image_mode,
            image_folder=image_folder,
        )
        if args.require_images and not image_exists(
            converted["image"],
            mode=args.image_mode,
            image_folder=image_folder,
        ):
            skipped["missing_image"] += 1
            continue
        rows.append(converted)
        if args.max_samples and len(rows) >= args.max_samples:
            break

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    val_rows: list[dict[str, Any]] = []
    train_rows = rows
    if args.val_out:
        if not 0.0 <= args.val_fraction < 1.0:
            raise ValueError("--val-fraction must be in [0, 1)")
        n_val = int(round(len(rows) * args.val_fraction))
        val_rows = rows[:n_val]
        train_rows = rows[n_val:]
        write_json(Path(args.val_out), val_rows)

    write_json(Path(args.out), train_rows)

    lengths = [len(r["conversations"][1]["value"].split()) for r in rows]
    summary = {
        "input": str(input_path),
        "out": args.out,
        "val_out": args.val_out,
        "n_total_written": len(rows),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "image_mode": args.image_mode,
        "image_folder": args.image_folder,
        "skipped": skipped,
        "answer_words_min": min(lengths) if lengths else None,
        "answer_words_median": sorted(lengths)[len(lengths) // 2] if lengths else None,
        "answer_words_max": max(lengths) if lengths else None,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.summary_out:
        out = Path(args.summary_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

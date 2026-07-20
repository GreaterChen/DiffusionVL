#!/usr/bin/env python3
"""Verify image paths referenced by a DiffusionVL training JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify image paths in a DiffusionVL supervised fine-tuning JSON file."
    )
    parser.add_argument("--json", required=True, help="DiffusionVL JSON array.")
    parser.add_argument(
        "--image-folder",
        default=".",
        help="Base folder used for relative image paths. Use the same value as training.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional limit for quick smoke checks.",
    )
    parser.add_argument(
        "--pil",
        action="store_true",
        help="Open each existing image with PIL and call verify().",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first missing or unreadable image.",
    )
    return parser.parse_args()


def resolve_image(image: str, image_folder: Path) -> Path:
    path = Path(image)
    if path.is_absolute():
        return path
    return image_folder / path


def main() -> int:
    args = parse_args()
    data: list[dict[str, Any]] = json.loads(Path(args.json).read_text(encoding="utf-8"))
    image_folder = Path(args.image_folder)

    image_verify = None
    if args.pil:
        try:
            from PIL import Image

            image_verify = Image
        except Exception as exc:  # pragma: no cover - depends on environment.
            raise SystemExit(f"--pil requested, but PIL could not be imported: {exc}") from exc

    rows = data[: args.max_samples] if args.max_samples is not None else data
    missing: list[str] = []
    unreadable: list[tuple[str, str]] = []
    existing = 0

    for row in rows:
        image = row.get("image")
        if not image:
            missing.append("<empty image field>")
            if args.fail_fast:
                break
            continue

        path = resolve_image(str(image), image_folder)
        if not path.exists():
            missing.append(str(path))
            if args.fail_fast:
                break
            continue

        existing += 1
        if image_verify is not None:
            try:
                with image_verify.open(path) as img:
                    img.verify()
            except Exception as exc:
                unreadable.append((str(path), str(exc)))
                if args.fail_fast:
                    break

    summary = {
        "json": args.json,
        "image_folder": str(image_folder),
        "rows_total": len(data),
        "rows_checked": len(rows),
        "existing": existing,
        "missing": len(missing),
        "unreadable": len(unreadable),
        "pil_verify": image_verify is not None,
        "first_missing": missing[:5],
        "first_unreadable": unreadable[:3],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if missing or unreadable else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""CPU-only exposure diagnostic for block-local trajectory ranks."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from DiffusionVLexer.trajectory_schema import adapt_legacy_row
except ImportError:  # pragma: no cover - script execution fallback.
    from trajectory_schema import adapt_legacy_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        action="append",
        required=True,
        help="Trajectory as label=path or plain path. Rows must contain blocks[].rank_in_block.",
    )
    parser.add_argument("--out-json", default="diagnostics/diffusionvlexer/rank_exposure_summary.json")
    parser.add_argument("--out-tsv", default="diagnostics/diffusionvlexer/rank_exposure_by_rank.tsv")
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--p-context", type=float, default=0.05)
    parser.add_argument("--p-future", type=float, default=0.95)
    parser.add_argument("--random-p-mask", default="matched")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=0)
    return parser.parse_args()


def stable_int(seed: int, *parts: object) -> int:
    text = ":".join([str(seed), *(str(p) for p in parts)])
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def rng_for(seed: int, *parts: object) -> random.Random:
    return random.Random(stable_int(seed, *parts))


def parse_labeled_path(text: str) -> tuple[str, Path]:
    if "=" in text:
        label, path = text.split("=", 1)
        return label.strip(), Path(path)
    path = Path(text)
    return path.stem, path


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_trajectory(path: Path, max_examples: int = 0) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        adapted = adapt_legacy_row(row)
        if adapted.get("blocks"):
            rows.append(adapted)
        if max_examples and len(rows) >= max_examples:
            break
    return rows


def f1_for_sets(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    precision = inter / len(a)
    recall = inter / len(b)
    return 2 * precision * recall / (precision + recall)


def prefix_score(visible: set[int], ranks: list[int]) -> float:
    if not ranks:
        return 0.0
    best = 0.0
    n = len(ranks)
    for visible_count in range(n + 1):
        target = {i for i, rank in enumerate(ranks) if rank < visible_count}
        best = max(best, f1_for_sets(visible, target))
    return best


def simulate_rank_policy(
    rows: list[dict[str, Any]],
    *,
    frames: int,
    p_context: float,
    p_future: float,
    seed: int,
) -> dict[str, Any]:
    rank_stats = defaultdict(lambda: {"tokens": 0, "masked": 0, "visible": 0})
    total_masked = 0
    total_tokens = 0
    prefix_scores: list[float] = []

    for row in rows:
        eid = str(row["example_id"])
        for block in row["blocks"]:
            block_id = block.get("block_id")
            block_key = f"{block_id}:{block.get('legacy_block_id', '')}"
            ranks = [int(unit["rank_in_block"]) for unit in block.get("units", []) if unit.get("rank_in_block") is not None]
            if not ranks:
                continue
            for frame_idx in range(frames):
                rng = rng_for(seed, "rank", eid, block_key, frame_idx)
                visible_count = rng.randrange(len(ranks) + 1)
                visible: set[int] = set()
                for i, rank in enumerate(ranks):
                    is_context = rank < visible_count
                    p_mask = p_context if is_context else p_future
                    masked = rng.random() < p_mask
                    stats = rank_stats[rank]
                    stats["tokens"] += 1
                    stats["masked"] += int(masked)
                    stats["visible"] += int(not masked)
                    total_masked += int(masked)
                    total_tokens += 1
                    if not masked:
                        visible.add(i)
                prefix_scores.append(prefix_score(visible, ranks))

    return {
        "rank_stats": rank_stats,
        "mask_rate": total_masked / total_tokens if total_tokens else 0.0,
        "prefix_score_mean": sum(prefix_scores) / len(prefix_scores) if prefix_scores else 0.0,
        "n_frames": len(prefix_scores),
        "n_tokens_sampled": total_tokens,
    }


def simulate_random_policy(
    rows: list[dict[str, Any]],
    *,
    frames: int,
    p_mask: float,
    seed: int,
) -> dict[str, Any]:
    rank_stats = defaultdict(lambda: {"tokens": 0, "masked": 0, "visible": 0})
    total_masked = 0
    total_tokens = 0
    prefix_scores: list[float] = []

    for row in rows:
        eid = str(row["example_id"])
        for block in row["blocks"]:
            block_id = block.get("block_id")
            block_key = f"{block_id}:{block.get('legacy_block_id', '')}"
            ranks = [int(unit["rank_in_block"]) for unit in block.get("units", []) if unit.get("rank_in_block") is not None]
            if not ranks:
                continue
            for frame_idx in range(frames):
                rng = rng_for(seed, "random", eid, block_key, frame_idx)
                visible: set[int] = set()
                for i, rank in enumerate(ranks):
                    masked = rng.random() < p_mask
                    stats = rank_stats[rank]
                    stats["tokens"] += 1
                    stats["masked"] += int(masked)
                    stats["visible"] += int(not masked)
                    total_masked += int(masked)
                    total_tokens += 1
                    if not masked:
                        visible.add(i)
                prefix_scores.append(prefix_score(visible, ranks))

    return {
        "rank_stats": rank_stats,
        "mask_rate": total_masked / total_tokens if total_tokens else 0.0,
        "prefix_score_mean": sum(prefix_scores) / len(prefix_scores) if prefix_scores else 0.0,
        "n_frames": len(prefix_scores),
        "n_tokens_sampled": total_tokens,
    }


def rank_rows(policy: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rank in sorted(result["rank_stats"]):
        stats = result["rank_stats"][rank]
        n = stats["tokens"]
        rows.append(
            {
                "policy": policy,
                "rank_in_block": rank,
                "n_token_frames": n,
                "masked_rate": stats["masked"] / n if n else 0.0,
                "visible_rate": stats["visible"] / n if n else 0.0,
            }
        )
    return rows


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["policy", "rank_in_block", "n_token_frames", "masked_rate", "visible_rate"]
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for row in rows:
            f.write("\t".join(str(row[field]) for field in fields) + "\n")


def public_summary(result: dict[str, Any], *, path: Path, n_examples: int, p_mask: float | None = None) -> dict[str, Any]:
    summary = {
        "trajectory_path": str(path),
        "n_examples": n_examples,
        "mask_rate": result["mask_rate"],
        "prefix_score_mean": result["prefix_score_mean"],
        "n_frames": result["n_frames"],
        "n_tokens_sampled": result["n_tokens_sampled"],
    }
    if p_mask is not None:
        summary["p_mask"] = p_mask
    return summary


def main() -> int:
    args = parse_args()
    all_summary: dict[str, Any] = {
        "frames_per_block": args.frames,
        "p_context": args.p_context,
        "p_future": args.p_future,
        "policies": {},
    }
    tsv_rows: list[dict[str, Any]] = []

    for trajectory_arg in args.trajectory:
        label, path = parse_labeled_path(trajectory_arg)
        rows = load_trajectory(path, max_examples=args.max_examples)
        rank_result = simulate_rank_policy(
            rows,
            frames=args.frames,
            p_context=args.p_context,
            p_future=args.p_future,
            seed=args.seed,
        )
        if args.random_p_mask == "matched":
            random_p = rank_result["mask_rate"]
        else:
            random_p = float(args.random_p_mask)
        random_result = simulate_random_policy(rows, frames=args.frames, p_mask=random_p, seed=args.seed)

        rank_policy = f"{label}:rank_trajectory"
        random_policy = f"{label}:random_matched"
        all_summary["policies"][rank_policy] = public_summary(
            rank_result,
            path=path,
            n_examples=len(rows),
        )
        all_summary["policies"][random_policy] = public_summary(
            random_result,
            path=path,
            n_examples=len(rows),
            p_mask=random_p,
        )
        tsv_rows.extend(rank_rows(rank_policy, rank_result))
        tsv_rows.extend(rank_rows(random_policy, random_result))

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_tsv(Path(args.out_tsv), tsv_rows)
    print(json.dumps(all_summary, ensure_ascii=False, indent=2))
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

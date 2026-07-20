#!/usr/bin/env python3
"""CPU-only diagnostic for target-trajectory subproblem exposure.

Given one or more trajectory bucket files, simulate training mask frames and
measure whether a policy increases masked exposure on late trajectory buckets
and samples states closer to the target reveal prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chain",
        action="append",
        required=True,
        help="Trajectory chain as label=path or plain path. JSONL rows need example_id and buckets.",
    )
    parser.add_argument("--out-json", default="diagnostics/diffusionvlexer/exposure_summary.json")
    parser.add_argument("--out-tsv", default="diagnostics/diffusionvlexer/exposure_by_bucket.tsv")
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--p-context", type=float, default=0.05)
    parser.add_argument("--p-future", type=float, default=0.95)
    parser.add_argument(
        "--random-p-mask",
        default="matched",
        help="'matched' uses the chain policy's observed mask rate; otherwise provide a float.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=0)
    return parser.parse_args()


def stable_int(seed: int, *parts: object) -> int:
    text = ":".join([str(seed), *(str(p) for p in parts)])
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def rng_for(seed: int, *parts: object) -> random.Random:
    return random.Random(stable_int(seed, *parts))


def parse_chain_arg(text: str) -> tuple[str, Path]:
    if "=" in text:
        label, path = text.split("=", 1)
        return label.strip(), Path(path)
    path = Path(text)
    return path.stem, path


def load_chains(path: Path, max_examples: int = 0) -> dict[str, list[int]]:
    chains: dict[str, list[int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            eid = str(row["example_id"])
            buckets = list(row["buckets"])
            if not buckets:
                continue
            chains[eid] = [int(b) for b in buckets]
            if max_examples and len(chains) >= max_examples:
                break
    return chains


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


def prefix_score(visible: set[int], buckets: list[int], K: int) -> float:
    best = 0.0
    for k in range(K):
        target = {i for i, b in enumerate(buckets) if b <= k}
        best = max(best, f1_for_sets(visible, target))
    return best


def simulate_chain_policy(
    chains: dict[str, list[int]],
    *,
    K: int,
    frames: int,
    p_context: float,
    p_future: float,
    seed: int,
) -> dict[str, Any]:
    bucket_stats = defaultdict(lambda: {"tokens": 0, "masked": 0, "visible": 0})
    total_masked = total_tokens = 0
    prefix_scores: list[float] = []

    for eid, buckets in chains.items():
        for frame_idx in range(frames):
            rng = rng_for(seed, "chain", eid, frame_idx)
            k = rng.randrange(K)
            visible: set[int] = set()
            for i, b in enumerate(buckets):
                is_context = b <= k
                p_mask = p_context if is_context else p_future
                masked = rng.random() < p_mask
                stats = bucket_stats[b]
                stats["tokens"] += 1
                stats["masked"] += int(masked)
                stats["visible"] += int(not masked)
                total_masked += int(masked)
                total_tokens += 1
                if not masked:
                    visible.add(i)
            prefix_scores.append(prefix_score(visible, buckets, K))

    return {
        "bucket_stats": bucket_stats,
        "mask_rate": total_masked / total_tokens if total_tokens else 0.0,
        "prefix_score_mean": sum(prefix_scores) / len(prefix_scores) if prefix_scores else 0.0,
        "n_frames": len(prefix_scores),
        "n_tokens_sampled": total_tokens,
    }


def simulate_random_policy(
    chains: dict[str, list[int]],
    *,
    K: int,
    frames: int,
    p_mask: float,
    seed: int,
) -> dict[str, Any]:
    bucket_stats = defaultdict(lambda: {"tokens": 0, "masked": 0, "visible": 0})
    total_masked = total_tokens = 0
    prefix_scores: list[float] = []

    for eid, buckets in chains.items():
        for frame_idx in range(frames):
            rng = rng_for(seed, "random", eid, frame_idx)
            visible: set[int] = set()
            for i, b in enumerate(buckets):
                masked = rng.random() < p_mask
                stats = bucket_stats[b]
                stats["tokens"] += 1
                stats["masked"] += int(masked)
                stats["visible"] += int(not masked)
                total_masked += int(masked)
                total_tokens += 1
                if not masked:
                    visible.add(i)
            prefix_scores.append(prefix_score(visible, buckets, K))

    return {
        "bucket_stats": bucket_stats,
        "mask_rate": total_masked / total_tokens if total_tokens else 0.0,
        "prefix_score_mean": sum(prefix_scores) / len(prefix_scores) if prefix_scores else 0.0,
        "n_frames": len(prefix_scores),
        "n_tokens_sampled": total_tokens,
    }


def bucket_rows(policy: str, result: dict[str, Any], K: int) -> list[dict[str, Any]]:
    rows = []
    for b in range(K):
        stats = result["bucket_stats"].get(b, {"tokens": 0, "masked": 0, "visible": 0})
        n = stats["tokens"]
        rows.append(
            {
                "policy": policy,
                "bucket": b,
                "n_token_frames": n,
                "masked_rate": stats["masked"] / n if n else 0.0,
                "visible_rate": stats["visible"] / n if n else 0.0,
            }
        )
    return rows


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["policy", "bucket", "n_token_frames", "masked_rate", "visible_rate"]
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for row in rows:
            f.write("\t".join(str(row[field]) for field in fields) + "\n")


def main() -> int:
    args = parse_args()
    all_summary: dict[str, Any] = {
        "frames_per_example": args.frames,
        "K": args.K,
        "p_context": args.p_context,
        "p_future": args.p_future,
        "policies": {},
    }
    tsv_rows: list[dict[str, Any]] = []

    for chain_arg in args.chain:
        label, path = parse_chain_arg(chain_arg)
        chains = load_chains(path, max_examples=args.max_examples)
        chain_result = simulate_chain_policy(
            chains,
            K=args.K,
            frames=args.frames,
            p_context=args.p_context,
            p_future=args.p_future,
            seed=args.seed,
        )
        if args.random_p_mask == "matched":
            random_p = chain_result["mask_rate"]
        else:
            random_p = float(args.random_p_mask)
        random_result = simulate_random_policy(
            chains,
            K=args.K,
            frames=args.frames,
            p_mask=random_p,
            seed=args.seed,
        )

        chain_policy = f"{label}:trajectory"
        random_policy = f"{label}:random_matched"
        all_summary["policies"][chain_policy] = {
            "chain_path": str(path),
            "n_examples": len(chains),
            "mask_rate": chain_result["mask_rate"],
            "prefix_score_mean": chain_result["prefix_score_mean"],
            "n_frames": chain_result["n_frames"],
            "n_tokens_sampled": chain_result["n_tokens_sampled"],
        }
        all_summary["policies"][random_policy] = {
            "chain_path": str(path),
            "n_examples": len(chains),
            "p_mask": random_p,
            "mask_rate": random_result["mask_rate"],
            "prefix_score_mean": random_result["prefix_score_mean"],
            "n_frames": random_result["n_frames"],
            "n_tokens_sampled": random_result["n_tokens_sampled"],
        }
        tsv_rows.extend(bucket_rows(chain_policy, chain_result, args.K))
        tsv_rows.extend(bucket_rows(random_policy, random_result, args.K))

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_tsv(Path(args.out_tsv), tsv_rows)
    print(json.dumps(all_summary, indent=2, ensure_ascii=False))
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Inspect real DiffusionVL multimodal expanded-label alignment.

Phase 2A only: this script verifies how synthetic report fixtures move through
the official DiffusionVL preprocessing and multimodal label expansion path. It
does not train, run teacher rollout, change masks, or modify external files.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
import time
from contextlib import nullcontext
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "diffusionvl_real_alignment.v1"
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
DEFAULT_PROMPT = "Generate a concise radiology report for this chest X-ray."


def locate_subsequence(haystack: list[int], needle: list[int]) -> int | None:
    """Return the first exact subsequence start, or None."""
    if not needle:
        return None
    if len(needle) > len(haystack):
        return None
    last = len(haystack) - len(needle) + 1
    for start in range(last):
        if haystack[start : start + len(needle)] == needle:
            return start
    return None


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def safe_decode_token(tokenizer: Any, token_id: int | None) -> str | None:
    if token_id is None or token_id < 0:
        return None
    try:
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    except Exception:
        return f"<decode_error:{token_id}>"
    return text.replace("\n", "\\n")


def token_ids_and_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int] | None], str]:
    """Tokenize report text and return token ids plus character offsets if available."""
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = [int(x) for x in encoded["input_ids"]]
        offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
        return ids, offsets, "tokenizer_offsets"
    except Exception:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = [int(x) for x in encoded["input_ids"]]
        return ids, [None for _ in ids], "tokenizer_no_offsets"


def assign_spans_to_answer_tokens(
    *,
    answer_offsets: list[tuple[int, int] | None],
    spans: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    token_to_span: dict[int, dict[str, Any]] = {}
    for idx, offset in enumerate(answer_offsets):
        if offset is None:
            continue
        tok_start, tok_end = offset
        for span in spans:
            if overlap(tok_start, tok_end, int(span["char_start"]), int(span["char_end"])):
                token_to_span[idx] = span
                break
    return token_to_span


def compute_text_to_expanded_map(
    *,
    input_ids: list[int],
    labels: list[int],
    base_new_labels: list[int],
    image_feature_token_count: int,
) -> tuple[dict[int, int], list[str]]:
    """Map original preprocess sequence positions to real expanded positions.

    This mirrors the official expansion: IMAGE_TOKEN_INDEX is replaced by the
    image feature block; all other text tokens keep their labels in order.
    The returned issues list is non-empty if this reconstruction disagrees with
    the real base new_labels.
    """
    text_to_expanded: dict[int, int] = {}
    reconstructed: list[int] = []
    cursor = 0
    issues: list[str] = []
    for text_pos, token_id in enumerate(input_ids):
        if int(token_id) == IMAGE_TOKEN_INDEX:
            reconstructed.extend([IGNORE_INDEX] * int(image_feature_token_count))
            cursor += int(image_feature_token_count)
        else:
            text_to_expanded[text_pos] = cursor
            reconstructed.append(int(labels[text_pos]))
            cursor += 1

    if reconstructed != [int(x) for x in base_new_labels[: len(reconstructed)]]:
        issues.append("text_to_expanded_reconstruction_mismatch")
    if len(reconstructed) != len(base_new_labels):
        issues.append(
            f"base_length_mismatch:reconstructed={len(reconstructed)}:real={len(base_new_labels)}"
        )
    return text_to_expanded, issues


def compute_aligned_eos_positions(
    *,
    base_length: int,
    aligned_labels: list[int],
    eos_token_id: int,
) -> list[int]:
    return [
        pos
        for pos, label in enumerate(aligned_labels)
        if pos >= base_length and int(label) == int(eos_token_id)
    ]


def classify_token_role(
    *,
    is_loss_target: bool,
    is_aligned_eos: bool,
    is_answer_content: bool,
    semantic_span_id: str | None,
    label_id: int | None,
    format_token_ids: set[int],
) -> tuple[str, bool, bool]:
    """Return token_role, is_trajectory_eligible, is_clinical_content."""
    if not is_loss_target:
        return "other_special", False, False
    if is_aligned_eos:
        return "aligned_eos", False, False
    if is_answer_content:
        is_clinical = semantic_span_id is not None
        return ("clinical_content" if is_clinical else "nonclinical_content"), is_clinical, is_clinical
    if label_id in format_token_ids:
        return "assistant_format", False, False
    return "assistant_format", False, False


def assign_real_blocks(rows: list[dict[str, Any]], block_size: int) -> None:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    for row in rows:
        pos = row.get("expanded_sequence_position")
        if pos is None:
            row["block_id"] = None
            row["position_in_block"] = None
        else:
            row["block_id"] = int(pos) // block_size
            row["position_in_block"] = int(pos) % block_size


def fragment_spans_after_real_expansion(
    *,
    rows: list[dict[str, Any]],
    spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_span_block: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    span_meta = {str(span["semantic_span_id"]): span for span in spans}

    for row in rows:
        sid = row.get("semantic_span_id")
        if sid is None:
            continue
        if not row.get("is_trajectory_eligible"):
            continue
        block_id = row.get("block_id")
        if block_id is None:
            continue
        by_span_block[str(sid)][int(block_id)].append(row)

    semantic_spans: list[dict[str, Any]] = []
    for sid in sorted(span_meta):
        block_groups = by_span_block.get(sid, {})
        fragments = []
        cross = len(block_groups) > 1
        num_fragments = len(block_groups)
        for frag_idx, block_id in enumerate(sorted(block_groups)):
            frag_rows = sorted(block_groups[block_id], key=lambda row: int(row["expanded_sequence_position"]))
            local_fragment_id = f"{sid}:real_frag{frag_idx}"
            for row in frag_rows:
                row["local_fragment_id"] = local_fragment_id
                row["cross_block_span"] = cross
                row["num_fragments_per_span"] = num_fragments
                row["order_unit_id"] = local_fragment_id
                row["order_unit_type"] = "local_fragment"
            fragments.append(
                {
                    "local_fragment_id": local_fragment_id,
                    "block_id": block_id,
                    "answer_token_indices": [row.get("answer_token_index") for row in frag_rows],
                    "expanded_positions": [row.get("expanded_sequence_position") for row in frag_rows],
                }
            )

        span = span_meta[sid]
        semantic_spans.append(
            {
                "semantic_span_id": sid,
                "text": span.get("text"),
                "char_start": span.get("char_start"),
                "char_end": span.get("char_end"),
                "span_type": span.get("span_type"),
                "cross_block_span": cross,
                "num_fragments_per_span": num_fragments,
                "fragments": fragments,
            }
        )
    return semantic_spans


def build_block_diagnostics(rows: list[dict[str, Any]], block_size: int) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        block_id = row.get("block_id")
        if block_id is not None:
            grouped[int(block_id)].append(row)

    blocks: list[dict[str, Any]] = []
    for block_id in sorted(grouped):
        block_rows = sorted(grouped[block_id], key=lambda row: int(row["expanded_sequence_position"]))
        eligible_units = {
            row.get("order_unit_id")
            for row in block_rows
            if row.get("is_trajectory_eligible") and row.get("order_unit_id")
        }
        blocks.append(
            {
                "block_id": block_id,
                "block_size": block_size,
                "num_loss_targets_in_block": sum(1 for row in block_rows if row.get("is_loss_target")),
                "num_trajectory_units": len(eligible_units),
                "target_positions": [
                    row["expanded_sequence_position"]
                    for row in block_rows
                    if row.get("is_trajectory_eligible")
                ],
                "non_target_positions": [
                    row["expanded_sequence_position"]
                    for row in block_rows
                    if row.get("is_loss_target") and not row.get("is_trajectory_eligible")
                ],
            }
        )
    return blocks


def build_alignment_rows(
    *,
    tokenizer: Any,
    input_ids: list[int],
    labels: list[int],
    base_new_labels: list[int],
    aligned_new_labels: list[int],
    report_text: str,
    spans: list[dict[str, Any]],
    block_size: int,
    eos_token_id: int,
    format_token_ids: set[int],
    image_feature_token_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    answer_ids, answer_offsets, offset_source = token_ids_and_offsets(tokenizer, report_text)
    content_start = locate_subsequence(labels, answer_ids)
    content_alignment_ok = content_start is not None

    token_to_span = assign_spans_to_answer_tokens(answer_offsets=answer_offsets, spans=spans)
    text_to_expanded, mapping_issues = compute_text_to_expanded_map(
        input_ids=input_ids,
        labels=labels,
        base_new_labels=base_new_labels,
        image_feature_token_count=image_feature_token_count,
    )
    aligned_eos_positions = set(
        compute_aligned_eos_positions(
            base_length=len(base_new_labels),
            aligned_labels=aligned_new_labels,
            eos_token_id=eos_token_id,
        )
    )

    expanded_to_text = {expanded: text_pos for text_pos, expanded in text_to_expanded.items()}
    text_to_answer_index = {
        content_start + idx: idx
        for idx in range(len(answer_ids))
    } if content_start is not None else {}

    rows: list[dict[str, Any]] = []
    loss_ordinal = 0
    for expanded_pos, label_id in enumerate(aligned_new_labels):
        label_id = int(label_id)
        is_loss_target = label_id != IGNORE_INDEX
        if not is_loss_target:
            continue

        text_pos = expanded_to_text.get(expanded_pos)
        answer_index = text_to_answer_index.get(text_pos)
        is_answer_content = answer_index is not None
        span = token_to_span.get(answer_index) if answer_index is not None else None
        semantic_span_id = str(span["semantic_span_id"]) if span is not None else None
        is_aligned_eos = expanded_pos in aligned_eos_positions
        role, eligible, is_clinical = classify_token_role(
            is_loss_target=is_loss_target,
            is_aligned_eos=is_aligned_eos,
            is_answer_content=is_answer_content,
            semantic_span_id=semantic_span_id,
            label_id=label_id,
            format_token_ids=format_token_ids,
        )

        char_start = None
        char_end = None
        if answer_index is not None and answer_index < len(answer_offsets):
            offset = answer_offsets[answer_index]
            if offset is not None:
                char_start, char_end = offset

        rows.append(
            {
                "expanded_sequence_position": expanded_pos,
                "input_token_id": int(input_ids[text_pos]) if text_pos is not None else None,
                "decoded_token": safe_decode_token(tokenizer, label_id),
                "new_label": label_id,
                "token_role": role,
                "is_loss_target": True,
                "is_trajectory_eligible": eligible,
                "answer_token_index": answer_index,
                "text_sequence_position": text_pos,
                "loss_target_ordinal": loss_ordinal,
                "block_id": None,
                "position_in_block": None,
                "semantic_span_id": semantic_span_id,
                "local_fragment_id": None,
                "is_aligned_eos": is_aligned_eos,
                "is_clinical_content": is_clinical,
                "char_start": char_start,
                "char_end": char_end,
                "order_unit_id": None,
                "order_unit_type": None,
                "cross_block_span": False,
                "num_fragments_per_span": None,
                "exposure_weight": float(span.get("exposure_weight", 1.0)) if span else 1.0,
            }
        )
        loss_ordinal += 1

    assign_real_blocks(rows, block_size)
    semantic_spans = fragment_spans_after_real_expansion(rows=rows, spans=spans)
    blocks = build_block_diagnostics(rows, block_size)

    content_rows = [row for row in rows if row.get("answer_token_index") is not None]
    label_content_ids = [row["new_label"] for row in sorted(content_rows, key=lambda row: int(row["answer_token_index"]))]
    ordinal_block_mismatch_count = sum(
        1
        for row in rows
        if row.get("block_id") is not None
        and row.get("loss_target_ordinal") is not None
        and int(row["block_id"]) != int(row["loss_target_ordinal"]) // block_size
    )

    validation = {
        "answer_content_subsequence_found_in_preprocess_labels": content_alignment_ok,
        "answer_content_labels_match_report_tokenization": label_content_ids == answer_ids,
        "text_to_expanded_reconstruction_ok": not mapping_issues,
        "text_to_expanded_issues": mapping_issues,
        "image_feature_shift_observed": image_feature_token_count > 1
        and bool(content_rows)
        and min(row["expanded_sequence_position"] for row in content_rows)
        > min(row["text_sequence_position"] for row in content_rows),
        "phase1_null_expanded_positions_refilled": all(
            row.get("expanded_sequence_position") is not None for row in content_rows
        ),
        "loss_ordinal_not_used_as_block_proxy": ordinal_block_mismatch_count > 0,
        "ordinal_block_mismatch_count": ordinal_block_mismatch_count,
        "aligned_eos_positions": sorted(aligned_eos_positions),
        "tokenizer_offset_source": offset_source,
    }
    return rows, semantic_spans, {"blocks": blocks, "validation": validation}


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    role_counts = Counter()
    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "num_records": len(records),
        "records": [],
    }
    for record in records:
        rows = record.get("alignment_table", [])
        role_counts.update(row.get("token_role") for row in rows)
        out["records"].append(
            {
                "example_id": record.get("example_id"),
                "input_length": record.get("input_length"),
                "base_expanded_length": record.get("base_expanded_length"),
                "aligned_expanded_length": record.get("aligned_expanded_length"),
                "image_feature_token_count": record.get("image_feature_token_count"),
                "loss_target_count": record.get("loss_target_count"),
                "aligned_eos_count": record.get("aligned_eos_count"),
                "cross_block_span_count": record.get("cross_block_span_count"),
                "validation": record.get("validation"),
            }
        )
    out["token_role_counts"] = dict(role_counts)
    out["all_validations_passed"] = all(
        all(
            bool(value)
            for key, value in (record.get("validation") or {}).items()
            if key
            in {
                "answer_content_subsequence_found_in_preprocess_labels",
                "answer_content_labels_match_report_tokenization",
                "text_to_expanded_reconstruction_ok",
                "image_feature_shift_observed",
                "phase1_null_expanded_positions_refilled",
                "loss_ordinal_not_used_as_block_proxy",
            }
        )
        for record in records
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=".models/DiffusionVL-Qwen2.5VL-7B")
    parser.add_argument("--fixtures", default="DiffusionVLexer/fixtures/block_local_ptd_demo_inputs.json")
    parser.add_argument("--out-jsonl", default="diagnostics/diffusionvlexer/real_multimodal_alignment.jsonl")
    parser.add_argument("--out-summary", default="diagnostics/diffusionvlexer/real_multimodal_alignment.summary.json")
    parser.add_argument("--max-examples", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument(
        "--vision-tower-path",
        default=None,
        help=(
            "Optional local path for DiffusionVL's Qwen vision tower. "
            "Defaults to --model-path because the released checkpoint contains "
            "preprocessor_config.json and sharded vision weights."
        ),
    )
    parser.add_argument("--image-size", type=int, default=384)
    return parser.parse_args()


def torch_dtype_from_name(torch_module: Any, name: str) -> Any:
    if name == "float16":
        return torch_module.float16
    if name == "bfloat16":
        return torch_module.bfloat16
    if name == "float32":
        return torch_module.float32
    raise ValueError(name)


def device_map_from_arg(value: str) -> Any:
    if value == "auto":
        return "auto"
    if value == "cpu":
        return {"": "cpu"}
    return {"": value}


def model_device(model: Any) -> Any:
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def model_float_dtype(model: Any) -> Any:
    for parameter in model.parameters():
        if getattr(parameter, "is_floating_point", lambda: False)():
            return parameter.dtype
    return None


def build_synthetic_cxr_like_image(size: int) -> Any:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (size, size), (17, 19, 22))
    draw = ImageDraw.Draw(image)
    draw.ellipse((size * 0.18, size * 0.22, size * 0.48, size * 0.78), fill=(74, 78, 83))
    draw.ellipse((size * 0.52, size * 0.22, size * 0.82, size * 0.78), fill=(74, 78, 83))
    draw.rectangle((size * 0.44, size * 0.18, size * 0.56, size * 0.82), fill=(54, 57, 62))
    draw.arc((size * 0.32, size * 0.55, size * 0.68, size * 0.94), 180, 360, fill=(110, 113, 118), width=3)
    return image


def official_diffusionvl_train_root(repo_root: Path) -> Path:
    """Find the official DiffusionVL train root in nested or fork-root layouts."""
    candidates = [
        repo_root / "external" / "DiffusionVL" / "train",
        repo_root / "train",
    ]
    for candidate in candidates:
        if (candidate / "llava").is_dir():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise RuntimeError(f"Could not locate official DiffusionVL train root. Checked: {checked}")


def import_official_diffusionvl(repo_root: Path) -> tuple[Any, Any, int, int, int]:
    train_root = official_diffusionvl_train_root(repo_root)
    if str(train_root) not in sys.path:
        sys.path.insert(0, str(train_root))
    try:
        from llava.constants import IMAGE_TOKEN_INDEX as official_image_token_index
        from llava.constants import IGNORE_INDEX as official_ignore_index
        from llava.model.builder import load_pretrained_model
    except Exception as exc:
        raise RuntimeError(
            "Failed to import official DiffusionVL model loading path. "
            "Activate the DiffusionVL environment with the official training "
            "dependencies before running Phase 2A."
        ) from exc
    preprocess_qwen = load_official_preprocess_qwen_from_source(repo_root)
    return (
        load_pretrained_model,
        preprocess_qwen,
        int(official_ignore_index),
        int(official_image_token_index),
        IMAGE_TOKEN_INDEX,
    )


def _strip_function_annotations(func: ast.FunctionDef) -> ast.FunctionDef:
    func.returns = None
    args = list(func.args.posonlyargs) + list(func.args.args) + list(func.args.kwonlyargs)
    if func.args.vararg is not None:
        args.append(func.args.vararg)
    if func.args.kwarg is not None:
        args.append(func.args.kwarg)
    for arg in args:
        arg.annotation = None
    return func


def load_official_preprocess_qwen_from_source(repo_root: Path) -> Any:
    """Load the exact official preprocess_qwen function without importing train.py.

    The official train module imports full training-only dependencies such as
    webdataset, deepspeed, and optional video libraries. Phase 2A only needs the
    source implementation of preprocess_qwen, so we execute that single function
    definition with the same constants instead of importing the whole module.
    """
    import torch

    train_py = official_diffusionvl_train_root(repo_root) / "llava" / "train" / "train.py"
    module_ast = ast.parse(train_py.read_text(encoding="utf-8"), filename=str(train_py))
    function_def = None
    for node in module_ast.body:
        if isinstance(node, ast.FunctionDef) and node.name == "preprocess_qwen":
            function_def = _strip_function_annotations(node)
            break
    if function_def is None:
        raise RuntimeError(f"preprocess_qwen not found in {train_py}")

    compiled = compile(ast.fix_missing_locations(ast.Module(body=[function_def], type_ignores=[])), str(train_py), "exec")
    namespace: dict[str, Any] = {
        "copy": copy,
        "torch": torch,
        "IGNORE_INDEX": IGNORE_INDEX,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
    }
    exec(compiled, namespace)
    return namespace["preprocess_qwen"]


def preprocess_image(processor: Any, image: Any, prompt: str) -> dict[str, Any]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return processor(text=[text], images=[image], return_tensors="pt", padding=True)


def run_prepare_multimodal(
    *,
    model: Any,
    input_ids: Any,
    labels: Any,
    images: Any,
    image_grid_thws: Any,
    train_mode: bool,
) -> tuple[list[int], int]:
    import torch

    was_training = model.training
    model.train(train_mode)
    try:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
        float_dtype = model_float_dtype(model)
        use_amp = (
            input_ids.device.type == "cuda"
            and float_dtype in {torch.float16, torch.bfloat16}
        )
        amp_context = (
            torch.autocast(device_type="cuda", dtype=float_dtype)
            if use_amp
            else nullcontext()
        )
        with torch.no_grad(), amp_context:
            (
                _input_ids,
                _position_ids,
                expanded_attention_mask,
                _past_key_values,
                _inputs_embeds,
                new_labels,
            ) = model.prepare_inputs_labels_for_multimodal(
                input_ids,
                None,
                attention_mask,
                None,
                labels,
                images,
                modalities=["image"],
                image_sizes=None,
                image_grid_thws=image_grid_thws,
            )
        if expanded_attention_mask is not None:
            real_length = int(expanded_attention_mask[0].sum().item())
        else:
            real_length = int(new_labels.shape[1])
        return [int(x) for x in new_labels[0, :real_length].detach().cpu().tolist()], real_length
    finally:
        model.train(was_training)


def inspect_one_example(
    *,
    example: dict[str, Any],
    tokenizer: Any,
    processor: Any,
    model: Any,
    preprocess_qwen: Any,
    prompt: str,
    block_size: int,
    image_size: int,
) -> dict[str, Any]:
    import torch

    image = build_synthetic_cxr_like_image(image_size)
    conversation = [
        {"from": "human", "value": f"<image>\n{prompt}"},
        {"from": "gpt", "value": example["report_text"]},
    ]
    preprocessed = preprocess_qwen([conversation], tokenizer, has_image=True)
    input_ids = preprocessed["input_ids"]
    labels = preprocessed["labels"]
    image_token_count = int((input_ids[0] == IMAGE_TOKEN_INDEX).sum().item())
    if image_token_count != 1:
        raise RuntimeError(f"Expected exactly one IMAGE_TOKEN_INDEX, got {image_token_count}")

    processor_inputs = preprocess_image(processor, image, prompt)
    device = model_device(model)
    float_dtype = model_float_dtype(model)
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    pixel_values = processor_inputs["pixel_values"].to(device)
    if float_dtype is not None:
        pixel_values = pixel_values.to(dtype=float_dtype)
    image_grid_thw_tensor = processor_inputs["image_grid_thw"]
    image_grid_thws = image_grid_thw_tensor.detach().cpu().tolist()
    images = [pixel_values]

    base_new_labels, base_length = run_prepare_multimodal(
        model=model,
        input_ids=input_ids,
        labels=labels,
        images=images,
        image_grid_thws=image_grid_thws,
        train_mode=False,
    )
    aligned_new_labels, aligned_length = run_prepare_multimodal(
        model=model,
        input_ids=input_ids,
        labels=labels,
        images=images,
        image_grid_thws=image_grid_thws,
        train_mode=True,
    )

    input_ids_list = [int(x) for x in input_ids[0].detach().cpu().tolist()]
    labels_list = [int(x) for x in labels[0].detach().cpu().tolist()]
    image_feature_token_count = base_length - (len(input_ids_list) - image_token_count)
    eos_token_id = int(getattr(model.config, "eos_token_id", 151645))
    additional_ids = getattr(tokenizer, "additional_special_tokens_ids", []) or []
    format_token_ids = {198, eos_token_id}
    format_token_ids.update(int(x) for x in additional_ids)

    rows, semantic_spans, extra = build_alignment_rows(
        tokenizer=tokenizer,
        input_ids=input_ids_list,
        labels=labels_list,
        base_new_labels=base_new_labels,
        aligned_new_labels=aligned_new_labels,
        report_text=example["report_text"],
        spans=example.get("spans", []),
        block_size=block_size,
        eos_token_id=eos_token_id,
        format_token_ids=format_token_ids,
        image_feature_token_count=image_feature_token_count,
    )

    aligned_eos_count = sum(1 for row in rows if row.get("is_aligned_eos"))
    cross_block_span_count = sum(1 for span in semantic_spans if span.get("cross_block_span"))
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase2a_real_multimodal_alignment",
        "example_id": example["example_id"],
        "prompt": prompt,
        "report_text": example["report_text"],
        "block_size": block_size,
        "input_length": len(input_ids_list),
        "base_expanded_length": base_length,
        "aligned_expanded_length": aligned_length,
        "image_feature_token_count": image_feature_token_count,
        "image_grid_thw": image_grid_thw_tensor.detach().cpu().tolist(),
        "loss_target_count": sum(1 for row in rows if row.get("is_loss_target")),
        "aligned_eos_count": aligned_eos_count,
        "semantic_spans": semantic_spans,
        "cross_block_span_count": cross_block_span_count,
        "blocks": extra["blocks"],
        "validation": extra["validation"],
        "alignment_table": rows,
    }


def main() -> int:
    args = parse_args()
    started = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    model_path = Path(args.model_path).expanduser()
    model_ref = str(model_path) if model_path.exists() else args.model_path

    try:
        import torch
        from transformers import AutoProcessor
    except Exception as exc:
        raise SystemExit(
            "Phase 2A requires torch and transformers in the DiffusionVL environment."
        ) from exc

    load_pretrained_model, preprocess_qwen, official_ignore_index, official_image_index, local_image_index = (
        import_official_diffusionvl(repo_root)
    )
    if official_ignore_index != IGNORE_INDEX:
        raise SystemExit(f"Unexpected IGNORE_INDEX: {official_ignore_index}")
    if official_image_index != local_image_index:
        raise SystemExit(f"Unexpected IMAGE_TOKEN_INDEX: {official_image_index}")

    fixtures = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
    fixtures = fixtures[: max(args.max_examples, 0)]
    if not fixtures:
        raise SystemExit("No fixtures selected.")

    processor = AutoProcessor.from_pretrained(model_ref, trust_remote_code=True)
    vision_tower_ref = args.vision_tower_path or model_ref
    vision_tower_path = Path(vision_tower_ref)
    if vision_tower_path.exists() and not (vision_tower_path / "preprocessor_config.json").exists():
        raise SystemExit(
            f"Vision tower path exists but lacks preprocessor_config.json: {vision_tower_ref}"
        )
    print(f"[Phase2A] Using vision tower path: {vision_tower_ref}")
    tokenizer, model, _image_processor, _context_len = load_pretrained_model(
        model_ref,
        model_name=Path(model_ref).name,
        device_map=device_map_from_arg(args.device_map),
        torch_dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        force_model_type="diffusionvl_qwenvl",
        overwrite_config={
            "mm_vision_tower": vision_tower_ref,
            "vision_tower": vision_tower_ref,
        },
    )
    model.eval()

    records = []
    for example in fixtures:
        records.append(
            inspect_one_example(
                example=example,
                tokenizer=tokenizer,
                processor=processor,
                model=model,
                preprocess_qwen=preprocess_qwen,
                prompt=args.prompt,
                block_size=args.block_size,
                image_size=args.image_size,
            )
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarize_records(records)
    summary["elapsed_s"] = round(time.time() - started, 3)
    summary["model_ref"] = model_ref
    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

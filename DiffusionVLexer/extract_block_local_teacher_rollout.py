#!/usr/bin/env python3
"""Extract minimal block-local DiffusionVL teacher rollout trajectories.

Phase 2B only. This script does not train, does not alter losses, and does not
modify upstream DiffusionVL. It wraps the same block-diffusion forward mechanics
used by official generate_with_bd3lm, but updates selected positions with gold
tokens for offline teacher-trajectory recording.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

try:
    from DiffusionVLexer.inspect_real_multimodal_alignment import (
        DEFAULT_PROMPT,
        IGNORE_INDEX,
        IMAGE_TOKEN_INDEX,
        build_alignment_rows,
        build_synthetic_cxr_like_image,
        device_map_from_arg,
        import_official_diffusionvl,
        model_device,
        model_float_dtype,
        preprocess_image,
    )
    from DiffusionVLexer.teacher_rollout_schema import (
        MASK_TOKEN_ID,
        make_block_rollout_record,
        make_step,
        select_argmax_position,
        summarize_rollouts,
        write_jsonl,
    )
except ImportError:  # pragma: no cover - direct script execution fallback.
    from inspect_real_multimodal_alignment import (
        DEFAULT_PROMPT,
        IGNORE_INDEX,
        IMAGE_TOKEN_INDEX,
        build_alignment_rows,
        build_synthetic_cxr_like_image,
        device_map_from_arg,
        import_official_diffusionvl,
        model_device,
        model_float_dtype,
        preprocess_image,
    )
    from teacher_rollout_schema import (
        MASK_TOKEN_ID,
        make_block_rollout_record,
        make_step,
        select_argmax_position,
        summarize_rollouts,
        write_jsonl,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=".models/DiffusionVL-Qwen2.5VL-7B")
    parser.add_argument("--vision-tower-path", default=None)
    parser.add_argument("--fixtures", default="DiffusionVLexer/fixtures/block_local_ptd_demo_inputs.json")
    parser.add_argument("--out-jsonl", default="diagnostics/diffusionvlexer/block_local_teacher_rollout.jsonl")
    parser.add_argument("--out-summary", default="diagnostics/diffusionvlexer/block_local_teacher_rollout.summary.json")
    parser.add_argument("--max-examples", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--tokens-per-step", type=int, default=1)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument(
        "--determinism-check",
        action="store_true",
        help="Repeat extraction once and compare reveal orders. This roughly doubles runtime.",
    )
    return parser.parse_args()


def checkpoint_fingerprint(model_ref: str) -> dict[str, Any]:
    path = Path(model_ref)
    config_path = path / "config.json"
    digest = None
    if config_path.exists():
        digest = hashlib.sha256(config_path.read_bytes()).hexdigest()[:16]
    return {
        "model_ref": model_ref,
        "config_sha256_16": digest,
    }


def rollout_signature(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "example_id": record.get("example_id"),
            "block_id": record.get("block_id"),
            "reveal_order_expanded": record.get("reveal_order_expanded", []),
        }
        for record in records
    ]


def logits_to_entropy(probs: Any) -> float:
    import torch

    safe = torch.clamp(probs, min=1e-12)
    return float((-(safe * torch.log(safe))).sum().detach().cpu().item())


def autocast_context_for_model(model: Any, device: Any) -> Any:
    import torch

    float_dtype = model_float_dtype(model)
    if device.type == "cuda" and float_dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type="cuda", dtype=float_dtype)
    return nullcontext()


def run_prepare_with_labels_and_embeds(
    *,
    model: Any,
    input_ids: Any,
    labels: Any,
    images: Any,
    image_grid_thws: Any,
    train_mode: bool,
) -> tuple[Any, list[int], int]:
    import torch

    was_training = model.training
    model.train(train_mode)
    try:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
        with torch.no_grad(), autocast_context_for_model(model, input_ids.device):
            (
                _input_ids,
                _position_ids,
                expanded_attention_mask,
                _past_key_values,
                inputs_embeds,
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
        return (
            inputs_embeds[:, :real_length].detach(),
            [int(x) for x in new_labels[0, :real_length].detach().cpu().tolist()],
            real_length,
        )
    finally:
        model.train(was_training)


def prepare_expanded_example(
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

    base_input_embeds, base_new_labels, base_length = run_prepare_with_labels_and_embeds(
        model=model,
        input_ids=input_ids,
        labels=labels,
        images=images,
        image_grid_thws=image_grid_thws,
        train_mode=False,
    )
    aligned_input_embeds, aligned_new_labels, aligned_length = run_prepare_with_labels_and_embeds(
        model=model,
        input_ids=input_ids,
        labels=labels,
        images=images,
        image_grid_thws=image_grid_thws,
        train_mode=True,
    )
    model.eval()

    input_ids_list = [int(x) for x in input_ids[0].detach().cpu().tolist()]
    labels_list = [int(x) for x in labels[0].detach().cpu().tolist()]
    image_feature_token_count = base_length - (len(input_ids_list) - image_token_count)
    eos_token_id = int(getattr(model.config, "eos_token_id", 151645))
    additional_ids = getattr(tokenizer, "additional_special_tokens_ids", []) or []
    format_token_ids = {198, eos_token_id}
    format_token_ids.update(int(x) for x in additional_ids)

    alignment_rows, semantic_spans, extra = build_alignment_rows(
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
    aligned_eos_positions = extra["validation"]["aligned_eos_positions"]

    return {
        "example_id": example["example_id"],
        "report_text": example["report_text"],
        "input_ids": input_ids,
        "labels": labels,
        "base_input_embeds": base_input_embeds,
        "aligned_input_embeds": aligned_input_embeds,
        "base_new_labels": base_new_labels,
        "aligned_new_labels": aligned_new_labels,
        "base_expanded_length": base_length,
        "aligned_expanded_length": aligned_length,
        "image_feature_token_count": image_feature_token_count,
        "image_grid_thw": image_grid_thw_tensor.detach().cpu().tolist(),
        "alignment_rows": alignment_rows,
        "semantic_spans": semantic_spans,
        "blocks": extra["blocks"],
        "aligned_eos_positions": aligned_eos_positions,
        "alignment_validation": extra["validation"],
    }


def build_official_block_attention_mask(
    *,
    seq_len: int,
    block_size: int,
    dtype: Any,
    device: Any,
) -> Any:
    import torch

    num_blocks = (seq_len + block_size - 1) // block_size
    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=device)).to(dtype)
    block_diffusion_mask_bool = (
        block_mask.repeat_interleave(block_size, dim=0)
        .repeat_interleave(block_size, dim=1)
        .unsqueeze(0)
    )
    block_diffusion_mask_bool = block_diffusion_mask_bool[:, :seq_len, :seq_len]
    block_diffusion_mask = block_diffusion_mask_bool.unsqueeze(1)
    return torch.where(
        block_diffusion_mask == 0.0,
        torch.full_like(block_diffusion_mask, float("-inf")),
        0.0,
    )


def sample_tokens_official(model: Any, logits: Any) -> tuple[Any, Any]:
    if hasattr(model, "_sample_with_temperature_topk_topp"):
        return model._sample_with_temperature_topk_topp(logits, temperature=0.0, top_k=0, top_p=1.0)
    if hasattr(model, "_sample_tokens"):
        return model._sample_tokens(logits, temperature=0.0, top_k=0, top_p=1.0)
    raise RuntimeError("DiffusionVL model lacks official token sampling helper.")


def extract_block_rollout(
    *,
    model: Any,
    tokenizer: Any,
    example_id: str,
    teacher_checkpoint: dict[str, Any],
    expanded_input_embeds: Any,
    aligned_new_labels: list[int],
    alignment_rows: list[dict[str, Any]],
    block_id: int,
    block_size: int,
    aligned_eos_positions: list[int],
) -> dict[str, Any] | None:
    import torch
    from transformers.cache_utils import DynamicCache

    eligible_rows = [
        row
        for row in alignment_rows
        if row.get("block_id") == block_id
        and row.get("is_loss_target")
        and row.get("is_trajectory_eligible")
        and not row.get("is_aligned_eos")
    ]
    if not eligible_rows:
        return None

    device = expanded_input_embeds.device
    dtype = expanded_input_embeds.dtype
    seq_len = int(expanded_input_embeds.shape[1])
    block_start = int(block_id) * int(block_size)
    block_end = min(block_start + int(block_size), seq_len)
    eligible_positions = sorted(int(row["expanded_sequence_position"]) for row in eligible_rows)
    eligible_local = [pos - block_start for pos in eligible_positions]
    if any(local < 0 or local >= block_end - block_start for local in eligible_local):
        raise RuntimeError(f"Eligible position outside block {block_id}: {eligible_positions}")

    embed_layer = model.get_input_embeddings()
    mask_embed = embed_layer(torch.tensor([MASK_TOKEN_ID], device=embed_layer.weight.device)).to(device=device, dtype=dtype)
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    block_diffusion_mask = build_official_block_attention_mask(
        seq_len=seq_len,
        block_size=block_size,
        dtype=dtype,
        device=device,
    )

    original_embeds = expanded_input_embeds.detach().clone()
    cur_block_embeds = expanded_input_embeds[:, block_start:block_end].detach().clone()
    state_ids = [
        int(aligned_new_labels[pos]) if int(aligned_new_labels[pos]) != IGNORE_INDEX else IGNORE_INDEX
        for pos in range(block_start, block_end)
    ]
    for local in eligible_local:
        cur_block_embeds[:, local] = mask_embed
        state_ids[local] = MASK_TOKEN_ID

    past_key_values = DynamicCache()
    prefill_forward_count = 0
    if block_start > 0:
        prefill_embeds = expanded_input_embeds[:, :block_start].detach().clone()
        prefill_mask = block_diffusion_mask[:, :, :block_start, :block_start]
        prefill_pos_ids = position_ids[:, :block_start]
        model_mask = {"full_attention": prefill_mask, "sliding_attention": prefill_mask}
        with torch.no_grad(), autocast_context_for_model(model, device):
            model.model(
                inputs_embeds=prefill_embeds,
                attention_mask=model_mask,
                position_ids=prefill_pos_ids,
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=True,
            )
        prefill_forward_count = 1

    cur_mask = block_diffusion_mask[:, :, block_start:block_end, :block_end]
    cur_pos_ids = position_ids[:, block_start:block_end]
    model_mask = {"full_attention": cur_mask, "sliding_attention": cur_mask}

    unrevealed = set(eligible_positions)
    steps: list[dict[str, Any]] = []
    first_logits_shape = None
    first_input_shape = list(cur_block_embeds.shape)

    while unrevealed:
        with torch.no_grad(), autocast_context_for_model(model, device):
            outputs = model.model(
                inputs_embeds=cur_block_embeds,
                attention_mask=model_mask,
                position_ids=cur_pos_ids,
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=False,
            )
            hidden_states = outputs[0]
            logits = model.lm_head(hidden_states).float()
            predicted_ids, predicted_confidences = sample_tokens_official(model, logits)

        if first_logits_shape is None:
            first_logits_shape = list(logits.shape)

        candidate_scores: list[dict[str, Any]] = []
        for expanded_pos in sorted(unrevealed):
            local = expanded_pos - block_start
            gold_id = int(aligned_new_labels[expanded_pos])
            probs = torch.softmax(logits[0, local], dim=-1)
            predicted_id = int(predicted_ids[0, local].detach().cpu().item())
            predicted_conf = float(predicted_confidences[0, local].detach().cpu().item())
            gold_conf = float(probs[gold_id].detach().cpu().item())
            candidate_scores.append(
                {
                    "expanded_position": int(expanded_pos),
                    "local_position": int(local),
                    "predicted_token_id": predicted_id,
                    "predicted_token_confidence": predicted_conf,
                    "gold_token_id": gold_id,
                    "gold_token_confidence": gold_conf,
                }
            )

        selected = select_argmax_position(candidate_scores)
        selected_pos = int(selected["expanded_position"])
        selected_local = selected_pos - block_start
        gold_token_id = int(aligned_new_labels[selected_pos])
        predicted_token_id = int(selected["predicted_token_id"])
        probs_selected = torch.softmax(logits[0, selected_local], dim=-1)
        entropy = logits_to_entropy(probs_selected)

        gold_embed = embed_layer(torch.tensor([gold_token_id], device=embed_layer.weight.device))
        gold_embed = gold_embed.to(device=device, dtype=cur_block_embeds.dtype)
        cur_block_embeds[:, selected_local] = gold_embed
        state_ids[selected_local] = gold_token_id
        unrevealed.remove(selected_pos)

        steps.append(
            make_step(
                step_index=len(steps),
                selected_expanded_position=selected_pos,
                block_size=block_size,
                gold_token_id=gold_token_id,
                predicted_token_id=predicted_token_id,
                predicted_token_confidence=float(selected["predicted_token_confidence"]),
                gold_token_confidence=float(selected["gold_token_confidence"]),
                entropy=entropy,
                correctness=predicted_token_id == gold_token_id,
                remaining_mask_count=len(unrevealed),
                candidate_scores=candidate_scores,
                state_after_selected_gold_token_id=state_ids[selected_local],
                unrevealed_positions_after=sorted(unrevealed),
            )
        )

    with torch.no_grad(), autocast_context_for_model(model, device):
        model.model(
            inputs_embeds=cur_block_embeds,
            attention_mask=model_mask,
            position_ids=cur_pos_ids,
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
        )

    noneligible_local = [
        local
        for local in range(block_end - block_start)
        if block_start + local not in set(eligible_positions)
    ]
    noneligible_unchanged = True
    if noneligible_local:
        noneligible_unchanged = bool(
            torch.allclose(
                cur_block_embeds[:, noneligible_local],
                original_embeds[:, block_start:block_end][:, noneligible_local],
                atol=1e-5,
                rtol=1e-5,
            )
        )
    previous_clean_blocks_unchanged = True
    if block_start > 0:
        previous_clean_blocks_unchanged = bool(
            torch.allclose(
                expanded_input_embeds[:, :block_start],
                original_embeds[:, :block_start],
                atol=0.0,
                rtol=0.0,
            )
        )

    return make_block_rollout_record(
        example_id=example_id,
        teacher_checkpoint=teacher_checkpoint,
        block_size=block_size,
        block_id=block_id,
        eligible_positions=eligible_positions,
        steps=steps,
        aligned_eos_positions=aligned_eos_positions,
        noneligible_unchanged=noneligible_unchanged,
        previous_clean_blocks_unchanged=previous_clean_blocks_unchanged,
        teacher_forward_count=len(steps),
        prefill_forward_count=prefill_forward_count,
        store_forward_count=1,
        teacher_forward_shapes={
            "cur_block_inputs_embeds": first_input_shape,
            "logits": first_logits_shape,
        },
    )


def extract_records_for_examples(
    *,
    fixtures: list[dict[str, Any]],
    tokenizer: Any,
    processor: Any,
    model: Any,
    preprocess_qwen: Any,
    prompt: str,
    block_size: int,
    image_size: int,
    teacher_checkpoint: dict[str, Any],
) -> list[dict[str, Any]]:
    import torch

    records: list[dict[str, Any]] = []
    for example in fixtures:
        expanded = prepare_expanded_example(
            example=example,
            tokenizer=tokenizer,
            processor=processor,
            model=model,
            preprocess_qwen=preprocess_qwen,
            prompt=prompt,
            block_size=block_size,
            image_size=image_size,
        )
        eligible_block_ids = sorted(
            {
                int(row["block_id"])
                for row in expanded["alignment_rows"]
                if row.get("is_loss_target")
                and row.get("is_trajectory_eligible")
                and not row.get("is_aligned_eos")
            }
        )
        for block_id in eligible_block_ids:
            record = extract_block_rollout(
                model=model,
                tokenizer=tokenizer,
                example_id=expanded["example_id"],
                teacher_checkpoint=teacher_checkpoint,
                expanded_input_embeds=expanded["aligned_input_embeds"],
                aligned_new_labels=expanded["aligned_new_labels"],
                alignment_rows=expanded["alignment_rows"],
                block_id=block_id,
                block_size=block_size,
                aligned_eos_positions=expanded["aligned_eos_positions"],
            )
            if record is not None:
                records.append(record)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return records


def main() -> int:
    args = parse_args()
    started = time.time()
    if args.block_size != 8:
        raise SystemExit("Phase 2B fixed definition requires --block-size 8.")
    if args.tokens_per_step != 1:
        raise SystemExit("Phase 2B fixed definition requires --tokens-per-step 1.")

    try:
        import torch
        from transformers import AutoProcessor
    except Exception as exc:
        raise SystemExit("Phase 2B requires torch and transformers in the DiffusionVL environment.") from exc

    repo_root = Path(__file__).resolve().parents[1]
    model_path = Path(args.model_path).expanduser()
    model_ref = str(model_path) if model_path.exists() else args.model_path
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
        raise SystemExit(f"Vision tower path exists but lacks preprocessor_config.json: {vision_tower_ref}")
    print(f"[Phase2B] Using vision tower path: {vision_tower_ref}")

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
            "bd3lm_block_size": args.block_size,
        },
    )
    model.eval()

    teacher_checkpoint = checkpoint_fingerprint(model_ref)
    records = extract_records_for_examples(
        fixtures=fixtures,
        tokenizer=tokenizer,
        processor=processor,
        model=model,
        preprocess_qwen=preprocess_qwen,
        prompt=args.prompt,
        block_size=args.block_size,
        image_size=args.image_size,
        teacher_checkpoint=teacher_checkpoint,
    )

    write_jsonl(Path(args.out_jsonl), records)
    summary = summarize_rollouts(records)
    summary["elapsed_s"] = round(time.time() - started, 3)
    summary["model_ref"] = model_ref
    summary["fixed_definition"] = {
        "block_size": args.block_size,
        "tokens_per_step": args.tokens_per_step,
        "trajectory_unit": "token",
        "temperature": 0,
        "model_mode_for_rollout": "eval",
        "state_update": "gold_reveal",
        "target_source": "ground_truth",
    }
    determinism_result = {"enabled": bool(args.determinism_check), "passed": None}
    if args.determinism_check:
        repeated_records = extract_records_for_examples(
            fixtures=fixtures,
            tokenizer=tokenizer,
            processor=processor,
            model=model,
            preprocess_qwen=preprocess_qwen,
            prompt=args.prompt,
            block_size=args.block_size,
            image_size=args.image_size,
            teacher_checkpoint=teacher_checkpoint,
        )
        determinism_result = {
            "enabled": True,
            "passed": rollout_signature(records) == rollout_signature(repeated_records),
            "first_signature": rollout_signature(records),
            "second_signature": rollout_signature(repeated_records),
        }
    summary["determinism_check"] = determinism_result
    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["valid"] and determinism_result.get("passed") is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())

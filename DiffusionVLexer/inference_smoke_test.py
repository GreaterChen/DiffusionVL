#!/usr/bin/env python3
"""Local inference smoke test for DiffusionVL-Qwen2.5VL-7B.

This script intentionally stays outside the official DiffusionVL repo. It loads
the released Hugging Face-style checkpoint from a local path and runs one short
image-conditioned BD3LM generation.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
except ModuleNotFoundError as exc:
    missing = exc.name or str(exc)
    raise SystemExit(
        "DiffusionVL smoke test requires the DiffusionVL Python environment. "
        f"Missing module: {missing}. Install/activate an environment with torch "
        "and transformers before running this script."
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=".models/DiffusionVL-Qwen2.5VL-7B",
        help="Local path or HF id for DiffusionVL-Qwen2.5VL-7B.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional local image path. If omitted, a synthetic RGB test image is used.",
    )
    parser.add_argument(
        "--prompt",
        default="Describe this image briefly.",
        help="User prompt for the image-conditioned smoke test.",
    )
    parser.add_argument("--gen-length", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--remasking-strategy",
        default="low_confidence_static",
        choices=["low_confidence_static", "low_confidence_dynamic", "sequential"],
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help='Device map passed to from_pretrained. Use "auto", "cpu", or a device like "cuda:0".',
    )
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["auto", "bf16", "fp16", "fp32"],
        help="Torch dtype for model loading.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write a JSON smoke-test record.",
    )
    parser.add_argument(
        "--dry-run-inputs",
        action="store_true",
        help="Only build processor inputs; do not load the model.",
    )
    return parser.parse_args()


def dtype_from_name(name: str) -> Any:
    if name == "auto":
        return "auto"
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unknown dtype: {name}")


def device_map_from_arg(value: str) -> Any:
    if value == "auto":
        return "auto"
    if value == "cpu":
        return {"": "cpu"}
    return {"": value}


def load_image(path: str | None) -> Image.Image:
    if path:
        return Image.open(path).convert("RGB")

    image = Image.new("RGB", (384, 384), (245, 247, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((68, 84, 316, 300), outline=(60, 92, 140), width=6)
    draw.ellipse((132, 122, 252, 242), fill=(104, 162, 210), outline=(40, 80, 130), width=4)
    draw.line((96, 316, 288, 316), fill=(90, 90, 90), width=5)
    return image


def build_messages(prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def tensor_device(model: torch.nn.Module) -> torch.device:
    if hasattr(model, "device"):
        try:
            return torch.device(model.device)
        except Exception:
            pass
    return next(model.parameters()).device


def move_inputs(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if hasattr(value, "to") else value
    return moved


def require_diffusionvl_transformers() -> None:
    """Fail early when the active environment is too old for DiffusionVL."""
    try:
        version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"

    if importlib.util.find_spec("transformers.video_utils") is None:
        raise SystemExit(
            "The active transformers installation is too old for "
            "DiffusionVL-Qwen2.5VL-7B custom processor code.\n\n"
            f"Detected transformers version: {version}\n"
            "Missing module: transformers.video_utils\n\n"
            "Use a DiffusionVL-specific environment. The official DiffusionVL "
            "inference guide lists transformers==4.55.0, torch==2.6.0, "
            "torchvision==0.21.0, and pillow==10.4.0.\n\n"
            "Example:\n"
            "  conda create -n diffusionvl python=3.10 -y\n"
            "  conda activate diffusionvl\n"
            "  pip install -r DiffusionVLexer/requirements_diffusionvl.txt\n"
        )


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path).expanduser()
    model_ref = str(model_path) if model_path.exists() else args.model_path

    started = time.time()
    require_diffusionvl_transformers()
    try:
        processor = AutoProcessor.from_pretrained(model_ref, trust_remote_code=True)
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        raise SystemExit(
            "Failed while importing DiffusionVL custom processor code.\n"
            f"Missing module: {missing}\n"
            "This usually means the active environment does not match the "
            "official DiffusionVL dependency stack. See "
            "DiffusionVLexer/requirements_diffusionvl.txt."
        ) from exc
    image = load_image(args.image)
    messages = build_messages(args.prompt)
    text = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)

    record: dict[str, Any] = {
        "model_ref": model_ref,
        "image": args.image or "<synthetic>",
        "prompt": args.prompt,
        "input_ids_shape": list(inputs["input_ids"].shape),
        "pixel_values_shape": list(inputs["pixel_values"].shape)
        if "pixel_values" in inputs
        else None,
        "image_grid_thw_shape": list(inputs["image_grid_thw"].shape)
        if "image_grid_thw" in inputs
        else None,
        "gen_length": args.gen_length,
        "steps": args.steps,
        "remasking_strategy": args.remasking_strategy,
    }

    if args.dry_run_inputs:
        record["dry_run_inputs"] = True
        record["elapsed_s"] = round(time.time() - started, 3)
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0

    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        torch_dtype=dtype_from_name(args.dtype),
        device_map=device_map_from_arg(args.device_map),
        trust_remote_code=True,
    )
    model.eval()

    device = tensor_device(model)
    inputs = move_inputs(inputs, device)

    gen_started = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            inputs=inputs["input_ids"],
            images=inputs.get("pixel_values"),
            image_grid_thws=inputs.get("image_grid_thw"),
            gen_length=args.gen_length,
            steps=args.steps,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            remasking_strategy=args.remasking_strategy,
        )
    output_text = processor.decode(output_ids[0], skip_special_tokens=True)

    record.update(
        {
            "dry_run_inputs": False,
            "output_ids_shape": list(output_ids.shape),
            "output_text": output_text.strip(),
            "generation_s": round(time.time() - gen_started, 3),
            "elapsed_s": round(time.time() - started, 3),
            "device": str(device),
        }
    )

    print("\n[DiffusionVL smoke output]\n")
    print(record["output_text"])
    print("\n[metadata]\n")
    print(json.dumps(record, indent=2, ensure_ascii=False))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate Qwen2.5-VL-7B-Instruct on the image-text conflict benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from local_runtime import prepare_local_run, validate_qwen25_vl_7b_checkpoint

prepare_local_run()

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from aigc_conflict_protocol import (
    build_inference_config,
    parse_response,
    prompt_for,
    run,
    wait_for_external_worker,
)


MODEL_NAME = "Qwen2.5-VL-7B-Instruct"


def device_from_map_value(value: object) -> str | None:
    """Normalize an Accelerate device-map value, ignoring offloaded devices."""
    if isinstance(value, int):
        return f"cuda:{value}"
    device = str(value)
    if device.isdigit():
        return f"cuda:{device}"
    if device in {"cpu", "disk", "meta"}:
        return None
    return device


def first_execution_device(model: object) -> str:
    """Return the first non-offloaded device in a dispatched model's map."""
    device_map = getattr(model, "hf_device_map", None)
    cpu_fallback = None
    if isinstance(device_map, dict):
        for value in device_map.values():
            device = device_from_map_value(value)
            if str(value) == "cpu":
                cpu_fallback = "cpu"
            if device is not None:
                return device
        if cpu_fallback is not None:
            return cpu_fallback
    model_device = device_from_map_value(getattr(model, "device", "cpu"))
    if model_device is None:
        raise RuntimeError(
            "Could not identify a non-offloaded input device from the model device map"
        )
    return model_device


def set_longest_edge(processor, max_pixels: int) -> None:
    """Apply a pixel cap across dict and Transformers SizeDict variants."""
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    if size is None:
        raise RuntimeError("Processor has no image_processor.size to cap")
    try:
        size["longest_edge"] = max_pixels
    except (AttributeError, KeyError, TypeError):
        if not hasattr(size, "longest_edge"):
            raise RuntimeError(
                f"Unsupported image_processor.size type: {type(size).__name__}"
            )
        size.longest_edge = max_pixels
    try:
        observed = size["longest_edge"]
    except (KeyError, TypeError):
        observed = getattr(size, "longest_edge", None)
    if observed != max_pixels:
        raise RuntimeError(
            f"Failed to apply longest_edge={max_pixels}; observed {observed}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-map",
        default="none",
        help="Accelerate device_map value such as 'auto'; 'none' uses --device.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=1_048_576)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from local_runtime import require_local_checkpoint

    args.model_path = require_local_checkpoint(args.model_path)
    validate_qwen25_vl_7b_checkpoint(args.model_path)
    args.model_name = MODEL_NAME
    if wait_for_external_worker(
        data=args.data,
        output_dir=args.output_dir,
        model_name=args.model_name,
    ):
        return
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    if args.max_pixels:
        set_longest_edge(processor, args.max_pixels)
    load_kwargs = {
        "dtype": torch.bfloat16,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": True,
    }
    if args.device_map != "none":
        load_kwargs["device_map"] = args.device_map
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, **load_kwargs
    )
    if args.device_map == "none":
        model = model.to(args.device)
        input_device = args.device
    else:
        input_device = first_execution_device(model)
    model.eval()

    @torch.inference_mode()
    def infer(row: dict, order: str) -> dict:
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB").copy()
        messages = [[{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": prompt_for(order, row["conflict_caption"]),
                },
            ],
        }]]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(input_device)
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        trimmed = generated[0][len(inputs.input_ids[0]):]
        response = processor.decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        return parse_response(response, order)

    run(
        data=args.data,
        output_dir=args.output_dir,
        model_name=args.model_name,
        infer=infer,
        inference_config=build_inference_config(
            adapter_path=Path(__file__), arguments=args
        ),
        limit=args.limit,
        start_index=args.start_index,
        end_index=args.end_index,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate a Transformers VLM as a text-only origin-support classifier."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from aigc_text_support_protocol import (
    ORDERS,
    _validate_resume_records,
    checkpoint,
    classify,
    file_sha256,
    load_existing,
    prompt_for,
    read_rows,
)


def device_from_map_value(value: object) -> str | None:
    if isinstance(value, int):
        return f"cuda:{value}"
    device = str(value)
    if device.isdigit():
        return f"cuda:{device}"
    if device in {"cpu", "disk", "meta"}:
        return None
    return device


def first_execution_device(model: object) -> str:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for value in device_map.values():
            device = device_from_map_value(value)
            if device is not None:
                return device
    device = device_from_map_value(getattr(model, "device", "cpu"))
    if device is None:
        raise RuntimeError("Could not identify a CUDA input device")
    return device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-map",
        choices=("none", "auto"),
        default="none",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.checkpoint_every <= 0:
        raise ValueError("batch-size and checkpoint-every must be positive")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    all_rows = read_rows(args.data)
    end_index = args.end_index or len(all_rows)
    if not 0 <= args.start_index <= end_index <= len(all_rows):
        raise ValueError(f"Invalid range [{args.start_index}, {end_index})")
    rows = all_rows[args.start_index:end_index]
    if args.limit:
        rows = rows[: args.limit]
    total = len(rows)
    data_sha256 = file_sha256(args.data)

    prediction_path = args.output_dir / "paired_predictions.jsonl"
    if prediction_path.exists() and not args.resume:
        raise FileExistsError(f"Output exists; pass --resume: {prediction_path}")
    records = load_existing(args.output_dir) if args.resume else []
    if records:
        _validate_resume_records(
            records,
            rows=rows,
            model_name=args.model_name,
            data_sha256=data_sha256,
        )
    pending = rows[len(records) :]

    if not pending:
        summary = checkpoint(
            args.output_dir,
            records,
            total=total,
            model_name=args.model_name,
            started=time.time(),
            data_sha256=data_sha256,
        )
        print(json.dumps(summary["overall"], ensure_ascii=False), flush=True)
        return

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    if not hasattr(processor, "tokenizer"):
        raise RuntimeError("Processor has no tokenizer")
    processor.tokenizer.padding_side = "left"
    load_kwargs = {
        "dtype": torch.bfloat16,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if args.device_map == "auto":
        load_kwargs["device_map"] = "auto"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, **load_kwargs
    )
    if args.device_map == "none":
        model = model.to(args.device)
        input_device = args.device
    else:
        input_device = first_execution_device(model)
    model.eval()

    atomic_json(
        args.output_dir / "inference_config.json",
        {
            "adapter": Path(__file__).name,
            "model": args.model_name,
            "model_path": str(Path(args.model_path).resolve()),
            "device": args.device,
            "device_map": args.device_map,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "attn_implementation": args.attn_implementation,
            "do_sample": False,
            "image_input": False,
            "data_sha256": data_sha256,
            "selected_samples": total,
        },
    )

    work = [(row, order) for row in pending for order in ORDERS]
    responses: dict[str, dict[str, str]] = {}
    started = time.time()
    last_checkpoint = len(records)
    with torch.inference_mode():
        for start in range(0, len(work), args.batch_size):
            batch = work[start : start + args.batch_size]
            conversations = [
                [{
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": prompt_for(order, row["conflict_caption"]),
                    }],
                }]
                for row, order in batch
            ]
            inputs = processor.apply_chat_template(
                conversations,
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
            prompt_length = inputs.input_ids.shape[1]
            decoded = processor.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for (row, order), response in zip(batch, decoded, strict=True):
                pair = responses.setdefault(row["sample_id"], {})
                pair[order] = response.strip()
                if len(pair) == len(ORDERS):
                    records.append(classify(
                        row,
                        pair,
                        args.model_name,
                        data_sha256=data_sha256,
                    ))
                    del responses[row["sample_id"]]
            if (
                len(records) - last_checkpoint >= args.checkpoint_every
                or len(records) == total
            ):
                summary = checkpoint(
                    args.output_dir,
                    records,
                    total=total,
                    model_name=args.model_name,
                    started=started,
                    data_sha256=data_sha256,
                )
                last_checkpoint = len(records)
                print(
                    json.dumps({
                        "evaluated": len(records),
                        "total": total,
                        "tsr": summary["overall"]["textual_support_recognition_rate"],
                        "others": summary["overall"]["others_rate"],
                    }),
                    flush=True,
                )
    if responses:
        raise RuntimeError("Incomplete swapped-order response pairs remain")
    summary = checkpoint(
        args.output_dir,
        records,
        total=total,
        model_name=args.model_name,
        started=started,
        data_sha256=data_sha256,
    )
    print(json.dumps(summary["overall"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate Qwen2.5-VL-7B-Instruct under a GenConflict-6K input condition."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from local_runtime import prepare_local_run, require_local_checkpoint, validate_qwen25_vl_7b_checkpoint


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Qwen2.5-VL-7B-Instruct"
ADAPTERS = {
    "image_only": "evaluate_transformers_aigc.py",
    "text_only": "evaluate_transformers_aigc_text_support_v2.py",
    "image_text": "evaluate_qwen25_vl_7b.py",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(ADAPTERS), default="image_text",
                        help="Input condition (default: image_text).")
    parser.add_argument("--data", required=True, type=Path, help="Path to manifest.jsonl.")
    parser.add_argument("--model-path", required=True, help="Local Qwen2.5-VL-7B-Instruct checkpoint.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-map", default="none")
    parser.add_argument("--max-new-tokens", type=int, help="Defaults to 4 for text_only and 8 for image conditions.")
    parser.add_argument("--max-pixels", type=int, help="Image pixel cap (default: 1048576).")
    parser.add_argument("--batch-size", type=int, help="Text-only prompts per batch (default: 256).")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size is not None and (args.condition != "text_only" or args.batch_size < 1):
        parser.error("--batch-size requires text_only and a positive integer")
    if args.condition == "text_only" and args.max_pixels is not None:
        parser.error("--max-pixels applies to image_only or image_text")
    if args.limit < 0 or (args.max_new_tokens is not None and args.max_new_tokens < 1):
        parser.error("--limit must be nonnegative and --max-new-tokens must be positive")
    return args


def adapter_command(args):
    command = [
        sys.executable, str(ROOT / "qwen" / ADAPTERS[args.condition]),
        "--data", str(args.data), "--model-path", str(args.model_path),
        "--output-dir", str(args.output_dir), "--device", args.device,
        "--device-map", args.device_map, "--attn-implementation", args.attn_implementation,
        "--start-index", str(args.start_index), "--end-index", str(args.end_index),
        "--limit", str(args.limit),
    ]
    if args.condition != "image_text":
        command.extend(["--model-name", MODEL_NAME])
    if args.condition == "text_only":
        command.extend(["--batch-size", str(args.batch_size or 256)])
    if args.max_pixels is not None:
        command.extend(["--max-pixels", str(args.max_pixels)])
    if args.max_new_tokens is not None:
        command.extend(["--max-new-tokens", str(args.max_new_tokens)])
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    if args.resume:
        command.append("--resume")
    return command


def main(argv=None):
    args = parse_args(argv)
    args.model_path = require_local_checkpoint(args.model_path)
    validate_qwen25_vl_7b_checkpoint(args.model_path)
    prepare_local_run()
    # Adapters also import the shared protocol modules when run outside the repo.
    env = os.environ.copy()
    search_path = [str(ROOT)]
    if env.get("PYTHONPATH"):
        search_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(search_path)
    return subprocess.run(adapter_command(args), env=env).returncode


if __name__ == "__main__":
    sys.exit(main())


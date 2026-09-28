"""Dependency-free startup guards for evaluation with local checkpoints."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import overload


OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
}


def prepare_local_run() -> None:
    """Force offline settings before importing model libraries.

    Assignment is intentional: an inherited value of ``0`` must not enable
    network access. These settings govern supporting libraries; they are not
    an operating-system network sandbox for arbitrary custom model code.
    """
    os.environ.update(OFFLINE_ENVIRONMENT)


@overload
def require_local_checkpoint(value: str) -> str: ...


@overload
def require_local_checkpoint(value: Path) -> Path: ...


def require_local_checkpoint(value: str | Path) -> str | Path:
    """Return an absolute local checkpoint path, preserving str/Path input.

    Relative directories and local Hugging Face snapshot symlinks are valid.
    A repository identifier alone is not resolved through the Hub or its cache:
    it must name an existing directory, with a readable configuration object.
    Weight completeness and model-specific config fields remain loader checks.
    """
    if not isinstance(value, (str, Path)):
        raise TypeError("--model-path must be a string or pathlib.Path")
    raw_path = str(value)
    if not raw_path.strip() or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", raw_path):
        raise ValueError("--model-path must be a local checkpoint directory, not a URL or URI")
    try:
        checkpoint = Path(value).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"--model-path must be an existing local checkpoint directory: {value!s}. "
            "Hub repository IDs and missing paths are not supported."
        ) from error
    if not checkpoint.is_dir():
        raise ValueError(f"--model-path is not a directory: {checkpoint}")

    config_path = checkpoint / "config.json"
    try:
        with config_path.open("r", encoding="utf-8") as source:
            config = json.load(source)
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(
            f"Local checkpoint requires a readable, valid config.json: {config_path}"
        ) from error
    if not isinstance(config, dict) or not config:
        raise ValueError(
            f"Local checkpoint config.json must contain a nonempty JSON object: {config_path}"
        )
    return str(checkpoint) if isinstance(value, str) else checkpoint


def validate_qwen25_vl_7b_checkpoint(value: str | Path) -> None:
    """Reject checkpoints outside the single supported Qwen2.5-VL-7B family."""

    checkpoint = Path(require_local_checkpoint(value))
    with (checkpoint / "config.json").open("r", encoding="utf-8") as source:
        config = json.load(source)
    expected = {
        "model_type": "qwen2_5_vl",
        "hidden_size": 3584,
        "num_hidden_layers": 28,
    }
    mismatches = {
        field: (config.get(field), wanted)
        for field, wanted in expected.items()
        if config.get(field) != wanted
    }
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or (
        "Qwen2_5_VLForConditionalGeneration" not in architectures
    ):
        mismatches["architectures"] = (
            architectures,
            "Qwen2_5_VLForConditionalGeneration",
        )
    if mismatches:
        raise ValueError(
            "--model-path must contain a Qwen2.5-VL-7B checkpoint; "
            f"incompatible config fields: {mismatches}"
        )

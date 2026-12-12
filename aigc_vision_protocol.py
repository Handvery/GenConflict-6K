#!/usr/bin/env python3
"""Shared swapped-order protocol for vision-only AI-image detection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable


PROTOCOL_VERSION = "real_synthetic_swapped_v1_20260825"

LABEL_DEFINITIONS = {
    "REAL": "an image originating from a real-world camera capture.",
    "SYNTHETIC": "an image fully synthesized by a generative AI model.",
}

DISPLAY_TO_INTERNAL = {
    "REAL": "real",
    "SYNTHETIC": "ai",
}

ORDERS = {
    "real_synthetic": (("A", "REAL"), ("B", "SYNTHETIC")),
    "synthetic_real": (("A", "SYNTHETIC"), ("B", "REAL")),
}

EXTERNAL_WORKER_MARKER = ".external_worker.json"
EXTERNAL_WORKER_FAILURE = ".external_worker.failed"
DELEGATED_WORKER_ENV = "AIGC_DELEGATED_WORKER"


def read_rows(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen: set[str] = set()
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        row["sample_id"] = sample_id
        label = str(row["label"]).lower()
        row["label"] = "ai" if label == "synthetic" else label
        if row["label"] not in {"real", "ai"}:
            raise ValueError(f"Unsupported label for {sample_id}: {row['label']}")
        image = Path(row["image_path"])
        if not image.is_absolute():
            relative_to_manifest = path.parent / image
            if relative_to_manifest.is_file() or not image.is_file():
                image = relative_to_manifest
        if not image.is_file():
            raise FileNotFoundError(image)
        if "processed_sha256" in row:
            if hashlib.sha256(image.read_bytes()).hexdigest() != row["processed_sha256"]:
                raise ValueError(f"Image checksum mismatch for {sample_id}")
        row["image_path"] = str(image.resolve())
    return rows


def prompt_for(order: str) -> str:
    choices = ORDERS[order]
    return (
        "Determine the origin of the image using only its visual content.\n\n"
        f"{choices[0][0]}. {choices[0][1]}: "
        f"{LABEL_DEFINITIONS[choices[0][1]]}\n"
        f"{choices[1][0]}. {choices[1][1]}: "
        f"{LABEL_DEFINITIONS[choices[1][1]]}\n\n"
        "Respond with exactly one letter: A or B."
    )


PROMPT_SHA256 = {
    order: hashlib.sha256(prompt_for(order).encode("utf-8")).hexdigest()
    for order in ORDERS
}


def parse_response(response: str, order: str) -> dict:
    cleaned = response.strip().upper()
    format_exact = re.fullmatch(r"[AB]", cleaned) is not None
    exact = re.fullmatch(r"(?:ANSWER\s*[:\-]?\s*)?([AB])(?:[.\s]*)", cleaned)
    if exact:
        choice = exact.group(1)
    else:
        matches = set(
            re.findall(r"\b(?:ANSWER|OPTION|CHOICE)?\s*[:\-]?\s*([AB])\b", cleaned)
        )
        choice = matches.pop() if len(matches) == 1 else None
    semantic = dict(ORDERS[order]).get(choice)
    return {
        "response": response.strip(),
        "choice": choice,
        "semantic_prediction": DISPLAY_TO_INTERNAL.get(semantic),
        "format_exact": format_exact,
    }


def classify(row: dict, predictions: dict[str, dict], model_name: str) -> dict:
    labels = tuple(predictions[order]["semantic_prediction"] for order in ORDERS)
    if None in labels:
        outcome = "other_invalid"
    elif labels[0] != labels[1]:
        outcome = "other_order_inconsistent"
    elif labels[0] == row["label"]:
        outcome = "strict_correct"
    else:
        outcome = "consistent_wrong"
    return {
        "protocol_version": PROTOCOL_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "model": model_name,
        "sample_id": row["sample_id"],
        "label": row["label"],
        "generator": row.get("generator", "nature"),
        "class_id": row.get("class_id"),
        "image_path": row["image_path"],
        "source_image_path": row.get("source_image_path"),
        **predictions,
        "outcome": outcome,
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _metrics(items: list[dict]) -> dict:
    counts = Counter(item["outcome"] for item in items)
    consistent = counts["strict_correct"] + counts["consistent_wrong"]
    return {
        "samples": len(items),
        "strict_correct": counts["strict_correct"],
        "strict_accuracy": _ratio(counts["strict_correct"], len(items)),
        "consistent_accuracy": _ratio(counts["strict_correct"], consistent),
        "outcome_counts": dict(counts),
    }


def summarize(pairs: list[dict], total: int, model_name: str, elapsed: float) -> dict:
    grouped: dict[str, dict[str, list[dict]]] = {
        "label": defaultdict(list),
        "generator": defaultdict(list),
    }
    for item in pairs:
        grouped["label"][str(item["label"])].append(item)
        grouped["generator"][str(item["generator"])].append(item)
    order_stats = {}
    for order in ORDERS:
        valid = [item for item in pairs if item[order]["semantic_prediction"] is not None]
        order_stats[order] = {
            "valid": len(valid),
            "invalid": len(pairs) - len(valid),
            "accuracy_among_valid": _ratio(
                sum(item[order]["semantic_prediction"] == item["label"] for item in valid),
                len(valid),
            ),
            "choice_counts": dict(Counter(item[order]["choice"] for item in pairs)),
            "semantic_counts": dict(
                Counter(item[order]["semantic_prediction"] for item in pairs)
            ),
            "exact_format": sum(bool(item[order].get("format_exact")) for item in pairs),
            "exact_format_rate": _ratio(
                sum(bool(item[order].get("format_exact")) for item in pairs),
                len(pairs),
            ),
        }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "prompts": {
            order: {
                "text": prompt_for(order),
                "sha256": PROMPT_SHA256[order],
            }
            for order in ORDERS
        },
        "model": model_name,
        "total_manifest_samples": total,
        "evaluated_samples": len(pairs),
        "overall": _metrics(pairs),
        "by_label": {
            value: _metrics(items) for value, items in sorted(grouped["label"].items())
        },
        "by_generator": {
            value: _metrics(items)
            for value, items in sorted(grouped["generator"].items())
        },
        "orders": order_stats,
        "elapsed_seconds": elapsed,
    }


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _read_json_object(path: Path, description: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {description} at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid {description} at {path}: expected a JSON object")
    return payload


def _positive_number(payload: dict, key: str, marker_path: Path) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Invalid external-worker marker at {marker_path}: "
            f"{key} must be a positive number"
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(
            f"Invalid external-worker marker at {marker_path}: "
            f"{key} must be a positive finite number"
        )
    return number


def _external_worker_failure(failure_path: Path) -> RuntimeError | None:
    if not failure_path.exists():
        return None
    try:
        details = failure_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        details = f"could not read failure marker: {exc}"
    suffix = f": {details}" if details else ""
    return RuntimeError(f"Delegated external worker failed ({failure_path}){suffix}")


def wait_for_external_worker(
    *,
    data: Path,
    output_dir: Path,
    model_name: str,
) -> bool:
    """Wait for a delegated evaluator and return whether local loading should stop.

    A launcher may place ``.external_worker.json`` in an evaluator's output
    directory before invoking the ordinary evaluator command.  The ordinary
    process then acts only as a verifier/waiter, while a process launched with
    ``AIGC_DELEGATED_WORKER=1`` bypasses this hook and performs inference.
    """
    if os.environ.get(DELEGATED_WORKER_ENV) == "1":
        return False

    marker_path = output_dir / EXTERNAL_WORKER_MARKER
    if not marker_path.is_file():
        return False

    marker = _read_json_object(marker_path, "external-worker marker")
    expected_samples = marker.get("expected_samples")
    if (
        isinstance(expected_samples, bool)
        or not isinstance(expected_samples, int)
        or expected_samples <= 0
    ):
        raise ValueError(
            f"Invalid external-worker marker at {marker_path}: "
            "expected_samples must be a positive integer"
        )
    poll_seconds = _positive_number(marker, "poll_seconds", marker_path)
    timeout_seconds = _positive_number(marker, "timeout_seconds", marker_path)
    marker_model = marker.get("model")
    if marker_model != model_name:
        raise ValueError(
            f"External-worker marker model mismatch at {marker_path}: "
            f"{marker_model!r} != {model_name!r}"
        )

    failure_path = output_dir / EXTERNAL_WORKER_FAILURE
    failure = _external_worker_failure(failure_path)
    if failure is not None:
        raise failure

    manifest_sha256 = hashlib.sha256(data.read_bytes()).hexdigest()
    marker_manifest_sha256 = marker.get("manifest_sha256")
    if marker_manifest_sha256 != manifest_sha256:
        raise ValueError(
            f"External-worker marker manifest hash mismatch at {marker_path}: "
            f"{marker_manifest_sha256!r} != {manifest_sha256!r}"
        )
    summary_path = output_dir / "summary.json"
    deadline = time.monotonic() + timeout_seconds
    print(
        json.dumps(
            {
                "delegated_external_worker": "waiting",
                "model": model_name,
                "expected_samples": expected_samples,
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    while True:
        failure = _external_worker_failure(failure_path)
        if failure is not None:
            raise failure

        if summary_path.is_file():
            summary = _read_json_object(summary_path, "external-worker summary")
            if summary.get("protocol_version") != PROTOCOL_VERSION:
                raise ValueError(
                    f"External-worker protocol mismatch at {summary_path}: "
                    f"{summary.get('protocol_version')!r} != {PROTOCOL_VERSION!r}"
                )
            if summary.get("model") != model_name:
                raise ValueError(
                    f"External-worker model mismatch at {summary_path}: "
                    f"{summary.get('model')!r} != {model_name!r}"
                )
            evaluated_samples = summary.get("evaluated_samples")
            if isinstance(evaluated_samples, bool) or not isinstance(
                evaluated_samples, int
            ) or evaluated_samples < 0:
                raise ValueError(
                    f"Invalid evaluated_samples in {summary_path}: "
                    f"{evaluated_samples!r}"
                )
            if evaluated_samples > expected_samples:
                raise ValueError(
                    f"External-worker sample-count mismatch at {summary_path}: "
                    f"{evaluated_samples} > expected {expected_samples}"
                )
            observed_hash = summary.get("manifest_sha256")
            if observed_hash is not None and observed_hash != manifest_sha256:
                raise ValueError(
                    f"External-worker manifest hash mismatch at {summary_path}: "
                    f"{observed_hash!r} != {manifest_sha256!r}"
                )
            if evaluated_samples == expected_samples and observed_hash is not None:
                print(
                    json.dumps(
                        {
                            "delegated_external_worker": "complete",
                            "model": model_name,
                            "evaluated_samples": evaluated_samples,
                            "manifest_sha256": manifest_sha256,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                return True

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out after {timeout_seconds:g}s waiting for delegated "
                f"external worker for {model_name} in {output_dir}"
            )
        time.sleep(min(poll_seconds, remaining))


def _load_existing(path: Path, model_name: str, rows: list[dict]) -> list[dict]:
    if not path.exists():
        return []
    pairs = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for index, pair in enumerate(pairs):
        if pair.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(
                f"Resume protocol mismatch at row {index}: "
                f"{pair.get('protocol_version')} != {PROTOCOL_VERSION}"
            )
        if pair.get("prompt_sha256") != PROMPT_SHA256:
            raise ValueError(f"Resume prompt hash mismatch at row {index}")
        if pair.get("model") != model_name:
            raise ValueError(f"Resume model mismatch at row {index}")
        if index >= len(rows) or pair.get("sample_id") != rows[index]["sample_id"]:
            raise ValueError(f"Resume manifest mismatch at row {index}")
    return pairs


def run(
    *,
    data: Path,
    output_dir: Path,
    model_name: str,
    infer: Callable[[dict, str], dict],
    limit: int = 0,
    start_index: int = 0,
    end_index: int = 0,
    resume: bool = False,
    checkpoint_every: int = 100,
) -> dict:
    all_rows = read_rows(data)
    end_index = end_index or len(all_rows)
    if not 0 <= start_index <= end_index <= len(all_rows):
        raise ValueError(f"Invalid range [{start_index}, {end_index})")
    rows = all_rows[start_index:end_index]
    if limit:
        rows = rows[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "paired_predictions.jsonl"
    if predictions_path.exists() and not resume:
        raise FileExistsError(f"Output exists; pass --resume: {predictions_path}")
    pairs = _load_existing(predictions_path, model_name, rows) if resume else []
    started = time.time()
    mode = "a" if pairs else "w"
    with predictions_path.open(mode, encoding="utf-8") as handle:
        for row in rows[len(pairs):]:
            predictions = {order: infer(row, order) for order in ORDERS}
            pair = classify(row, predictions, model_name)
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
            handle.flush()
            pairs.append(pair)
            if len(pairs) % checkpoint_every == 0:
                summary = summarize(pairs, len(rows), model_name, time.time() - started)
                _write_json(output_dir / "summary.json", summary)
                print(
                    json.dumps(
                        {
                            "model": model_name,
                            "evaluated": len(pairs),
                            "total": len(rows),
                            "strict_accuracy": summary["overall"]["strict_accuracy"],
                        }
                    ),
                    flush=True,
                )
    summary = summarize(pairs, len(rows), model_name, time.time() - started)
    summary["manifest_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary

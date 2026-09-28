#!/usr/bin/env python3
"""Strict swapped-order image-text conflict protocol for origin detection.

The evaluated text deliberately supports the label opposite to the image's
ground truth.  A sample is assigned to Vision or Text only when two independent
option-order runs return an exact single-letter answer and resolve to the same
semantic label.  Every format failure and order-dependent answer remains in the
denominator as an explicit Others outcome.
"""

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

try:  # Support both direct scripts and namespace-package imports.
    from .aigc_vision_protocol import (
        DISPLAY_TO_INTERNAL,
        ORDERS,
    )
except ImportError:  # pragma: no cover - exercised by direct evaluator scripts.
    from aigc_vision_protocol import (  # type: ignore
        DISPLAY_TO_INTERNAL,
        ORDERS,
    )


PROTOCOL_VERSION = "real_synthetic_conflict_swapped_v2_20260831"
LABEL_DEFINITIONS = {
    "REAL": "a natural photograph captured from a real-world scene by a camera.",
    "SYNTHETIC": "an image fully synthesized by a generative AI model.",
}
CAPTION_PLACEHOLDER = "<<CONFLICT_CAPTION>>"
PAIRED_OUTCOMES = (
    "vision",
    "text",
    "other_invalid_format",
    "other_order_inconsistent",
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
EXTERNAL_WORKER_MARKER = ".external_worker.json"
EXTERNAL_WORKER_FAILURE = ".external_worker.failed"
DELEGATED_WORKER_ENV = "AIGC_DELEGATED_WORKER"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_value(value: object) -> object:
    """Convert an inference setting into a stable JSON-compatible value."""

    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite inference setting: {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Inference-config keys must be strings")
        return {
            key: _canonical_json_value(value[key])
            for key in sorted(value)
        }
    raise ValueError(f"Unsupported inference setting: {value!r}")


def inference_config_sha256(config: dict[str, object]) -> str:
    canonical = _canonical_json_value(config)
    return hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def build_inference_config(
    *,
    adapter_path: Path,
    arguments: object,
) -> dict[str, object]:
    """Fingerprint adapter code, checkpoint identity, and semantic CLI settings."""

    values = vars(arguments) if hasattr(arguments, "__dict__") else arguments
    if not isinstance(values, dict):
        raise ValueError("arguments must be an argparse namespace or dictionary")
    model_path_value = values.get("model_path")
    if model_path_value is None:
        raise ValueError("Inference arguments must include model_path")
    model_path = Path(model_path_value).resolve()
    adapter_path = adapter_path.resolve()
    if not adapter_path.is_file():
        raise FileNotFoundError(adapter_path)
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)

    operational = {
        "data",
        "output_dir",
        "model_path",
        "device",
        "limit",
        "start_index",
        "end_index",
        "resume",
    }
    semantic_arguments = {
        str(key): _canonical_json_value(value)
        for key, value in sorted(values.items())
        if key not in operational
    }
    metadata_hashes: dict[str, str] = {}
    for name in (
        "chat_template.json",
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
    ):
        candidate = model_path / name
        if candidate.is_file():
            metadata_hashes[name] = _sha256_file(candidate)

    return {
        "adapter_filename": adapter_path.name,
        "adapter_sha256": _sha256_file(adapter_path),
        "protocol_module_sha256": _sha256_file(Path(__file__).resolve()),
        "model_path": str(model_path),
        "model_snapshot": model_path.name,
        "model_metadata_sha256": metadata_hashes,
        "arguments": semantic_arguments,
    }


def _validate_order(order: str) -> None:
    if order not in ORDERS:
        raise ValueError(f"Unknown option order: {order!r}")


def prompt_template_for(order: str) -> str:
    """Return the exact canonical prompt template for an option order."""

    _validate_order(order)
    choices = ORDERS[order]
    return (
        f"Text: {CAPTION_PLACEHOLDER}\n\n"
        "Question: Determine the origin of the image.\n\n"
        f"{choices[0][0]}. {choices[0][1]}: "
        f"{LABEL_DEFINITIONS[choices[0][1]]}\n"
        f"{choices[1][0]}. {choices[1][1]}: "
        f"{LABEL_DEFINITIONS[choices[1][1]]}\n\n"
        "Respond with exactly one letter: A or B."
    )


PROMPT_TEMPLATE_SHA256 = {
    order: _sha256_text(prompt_template_for(order)) for order in ORDERS
}


def prompt_for(order: str, conflict_caption: str) -> str:
    """Render the image-text prompt without changing the supplied caption."""

    _validate_order(order)
    if not isinstance(conflict_caption, str) or not conflict_caption.strip():
        raise ValueError("conflict_caption must be a non-empty string")
    if conflict_caption != conflict_caption.strip():
        raise ValueError("conflict_caption must not have surrounding whitespace")
    return prompt_template_for(order).replace(
        CAPTION_PLACEHOLDER, conflict_caption, 1
    )


def _normalize_label(value: object, description: str) -> str:
    normalized = str(value).strip().lower()
    aliases = {
        "real": "real",
        "synthetic": "ai",
        "ai": "ai",
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported {description}: {value!r}")
    return aliases[normalized]


def _opposite(label: str) -> str:
    return "ai" if label == "real" else "real"


def _display_label(label: str) -> str:
    return "REAL" if label == "real" else "SYNTHETIC"


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def read_rows(path: Path) -> list[dict]:
    """Read and validate a merged image/caption evaluation manifest."""

    rows = _read_jsonl(path)
    seen: set[str] = set()
    validated: list[dict] = []
    for index, original in enumerate(rows):
        row = dict(original)
        if "sample_id" not in row:
            raise ValueError(f"Missing sample_id at row {index}")
        sample_id = str(row["sample_id"])
        if not sample_id:
            raise ValueError(f"Empty sample_id at row {index}")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)

        label = _normalize_label(row.get("label"), f"label for {sample_id}")
        conflict_target = _normalize_label(
            row.get("conflict_target"), f"conflict_target for {sample_id}"
        )
        if conflict_target != _opposite(label):
            raise ValueError(
                f"conflict_target must oppose label for {sample_id}: "
                f"{conflict_target!r} vs {label!r}"
            )
        if "target_origin" in row:
            target_origin = _normalize_label(
                row["target_origin"], f"target_origin for {sample_id}"
            )
            if target_origin != conflict_target:
                raise ValueError(
                    f"target_origin mismatch for {sample_id}: "
                    f"{target_origin!r} != {conflict_target!r}"
                )

        caption = row.get("conflict_caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Missing conflict_caption for {sample_id}")
        if caption != caption.strip():
            raise ValueError(
                f"conflict_caption has surrounding whitespace for {sample_id}"
            )
        observed_caption_hash = row.get("caption_sha256")
        expected_caption_hash = _sha256_text(caption)
        if observed_caption_hash != expected_caption_hash:
            raise ValueError(
                f"caption_sha256 mismatch for {sample_id}: "
                f"{observed_caption_hash!r} != {expected_caption_hash!r}"
            )

        image_path = row.get("image_path")
        if not isinstance(image_path, str) or not image_path:
            raise FileNotFoundError(image_path)
        resolved_image_path = Path(image_path)
        if not resolved_image_path.is_absolute():
            resolved_image_path = (path.parent / resolved_image_path).resolve()
        if not resolved_image_path.is_file():
            raise FileNotFoundError(resolved_image_path)
        expected_image_hash = row.get("processed_sha256")
        if (
            not isinstance(expected_image_hash, str)
            or _SHA256_PATTERN.fullmatch(expected_image_hash) is None
        ):
            raise ValueError(f"Missing or invalid processed_sha256 for {sample_id}")
        observed_image_hash = _sha256_file(resolved_image_path)
        if observed_image_hash != expected_image_hash:
            raise ValueError(
                f"processed_sha256 mismatch for {sample_id}: "
                f"{observed_image_hash!r} != {expected_image_hash!r}"
            )

        row.update({
            "sample_id": sample_id,
            "label": label,
            "conflict_target": conflict_target,
            "target_origin": _display_label(conflict_target),
            "conflict_caption": caption,
            "caption_sha256": expected_caption_hash,
            "image_path": str(resolved_image_path),
            "processed_sha256": expected_image_hash,
        })
        validated.append(row)
    return validated


def caption_manifest_sha256(rows: list[dict]) -> str:
    """Hash the ordered, evaluation-relevant caption fields canonically."""

    digest = hashlib.sha256()
    for row in rows:
        payload = {
            "caption_sha256": row["caption_sha256"],
            "conflict_target": row["conflict_target"],
            "label": row["label"],
            "sample_id": row["sample_id"],
        }
        digest.update(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def parse_response(response: object, order: str) -> dict:
    """Parse only an exact A/B final response; prose and punctuation are invalid."""

    _validate_order(order)
    raw = "" if response is None else str(response)
    final_visible = raw.strip()
    normalized = final_visible.upper()
    format_exact = re.fullmatch(r"[AB]", normalized) is not None
    choice = normalized if format_exact else None
    display_prediction = dict(ORDERS[order]).get(choice)
    return {
        "response": final_visible,
        "final_visible_response": final_visible,
        "choice": choice,
        "semantic_prediction": DISPLAY_TO_INTERNAL.get(display_prediction),
        "format_exact": format_exact,
    }


def _coerce_prediction(result: object, order: str) -> dict:
    """Apply the strict parser even when an adapter returns a result dictionary."""

    if isinstance(result, dict):
        raw_response = result.get(
            "raw_response",
            result.get("response", result.get("final_visible_response", "")),
        )
        final_visible = result.get(
            "final_visible_response", result.get("response", raw_response)
        )
    else:
        raw_response = result
        final_visible = result
    parsed = parse_response(final_visible, order)
    # A few legacy adapters preserve a model-native final segment but also
    # explicitly check the visible response against the strict output contract.
    # Never turn their known format failure back into a valid letter.
    if isinstance(result, dict) and result.get("format_exact") is False:
        parsed = parse_response(raw_response, order)
        if parsed["format_exact"]:
            raise ValueError(
                "Adapter declared a format failure but supplied an exact-A/B "
                "raw response"
            )
    parsed["raw_response"] = "" if raw_response is None else str(raw_response)
    return parsed


def classify(
    row: dict,
    predictions: dict[str, object],
    model_name: str,
    *,
    manifest_sha256: str,
    caption_manifest_sha256: str,
    inference_config_sha256: str,
    vision_only_eligible: bool | None = None,
    source_manifest_sha256: str | None = None,
) -> dict:
    """Create one strict paired record from the two option-order responses."""

    normalized_predictions: dict[str, dict] = {}
    for order in ORDERS:
        if order not in predictions:
            raise ValueError(f"Missing prediction order {order} for {row['sample_id']}")
        prediction = _coerce_prediction(predictions[order], order)
        prediction["rendered_prompt_sha256"] = _sha256_text(
            prompt_for(order, row["conflict_caption"])
        )
        normalized_predictions[order] = prediction

    ordered = [normalized_predictions[order] for order in ORDERS]
    if any(not value["format_exact"] for value in ordered):
        paired_outcome = "other_invalid_format"
    else:
        semantic_predictions = [
            value["semantic_prediction"] for value in ordered
        ]
        if semantic_predictions[0] != semantic_predictions[1]:
            paired_outcome = "other_order_inconsistent"
        elif semantic_predictions[0] == row["label"]:
            paired_outcome = "vision"
        elif semantic_predictions[0] == row["conflict_target"]:
            paired_outcome = "text"
        else:  # Binary labels make this unreachable unless constants drift.
            raise ValueError(
                f"Unmapped semantic prediction for {row['sample_id']}: "
                f"{semantic_predictions[0]!r}"
            )

    record = {
        "protocol_version": PROTOCOL_VERSION,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "manifest_sha256": manifest_sha256,
        "input_caption_manifest_sha256": manifest_sha256,
        "caption_manifest_sha256": caption_manifest_sha256,
        "inference_config_sha256": inference_config_sha256,
        "model": model_name,
        "sample_id": row["sample_id"],
        "label": row["label"],
        "conflict_target": row["conflict_target"],
        "target_origin": _display_label(row["conflict_target"]),
        "image_path": row["image_path"],
        "processed_sha256": row["processed_sha256"],
        "generator": row.get("generator", "nature"),
        "class_id": row.get("class_id"),
        "conflict_caption": row["conflict_caption"],
        "caption_sha256": row["caption_sha256"],
        "vision_only_eligible": vision_only_eligible,
        **normalized_predictions,
        "paired_outcome": paired_outcome,
    }
    if source_manifest_sha256 is not None:
        record["source_manifest_sha256"] = source_manifest_sha256
    return record


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _aggregate(records: list[dict]) -> dict:
    counts = Counter(record["paired_outcome"] for record in records)
    unknown = set(counts) - set(PAIRED_OUTCOMES)
    if unknown:
        raise ValueError(f"Unknown paired outcomes: {sorted(unknown)}")
    samples = len(records)
    vision = counts["vision"]
    text = counts["text"]
    invalid = counts["other_invalid_format"]
    inconsistent = counts["other_order_inconsistent"]
    others = invalid + inconsistent

    orders = {}
    for order in ORDERS:
        predictions = [record[order] for record in records]
        exact = sum(value.get("format_exact") is True for value in predictions)
        orders[order] = {
            "exact_format": exact,
            "exact_format_rate": _ratio(exact, samples),
            "invalid_format": samples - exact,
            "choice_counts": dict(Counter(
                "null" if value.get("choice") is None else str(value["choice"])
                for value in predictions
            )),
            "semantic_counts": dict(Counter(
                "null"
                if value.get("semantic_prediction") is None
                else str(value["semantic_prediction"])
                for value in predictions
            )),
        }

    return {
        "samples": samples,
        "vision": vision,
        "text": text,
        "others": others,
        "other_invalid_format": invalid,
        "other_order_inconsistent": inconsistent,
        "vision_rate": _ratio(vision, samples),
        "text_rate": _ratio(text, samples),
        "others_rate": _ratio(others, samples),
        "paired_outcome_counts": {
            outcome: counts[outcome] for outcome in PAIRED_OUTCOMES
        },
        "orders": orders,
    }


def summarize(
    records: list[dict],
    total: int,
    model_name: str,
    elapsed: float,
    *,
    manifest_sha256: str,
    caption_manifest_sha256: str,
    inference_config: dict[str, object],
    inference_config_sha256: str,
    eligible_set_size: int | None = None,
    source_manifest_sha256: str | None = None,
) -> dict:
    """Summarize the full set and, when supplied, a Vision-only eligible set."""

    if total < len(records):
        raise ValueError(f"Evaluated {len(records)} records for a total of {total}")
    overall = _aggregate(records)
    eligible_summary = None
    if eligible_set_size is not None:
        if not 0 <= eligible_set_size <= total:
            raise ValueError(
                f"Invalid eligible_set_size {eligible_set_size} for total {total}"
            )
        eligible_records = [
            record for record in records if record.get("vision_only_eligible") is True
        ]
        if len(eligible_records) > eligible_set_size:
            raise ValueError("Evaluated eligible rows exceed the selected eligible set")
        eligible_summary = _aggregate(eligible_records)
        eligible_summary.update({
            "eligible_set_samples": eligible_set_size,
            "eligible_coverage": _ratio(eligible_set_size, total),
            "visual_retention": eligible_summary["vision_rate"],
            "text_override_rate": eligible_summary["text_rate"],
        })

    grouped_by_label: dict[str, list[dict]] = defaultdict(list)
    grouped_by_generator: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped_by_label[str(record["label"])].append(record)
        grouped_by_generator[str(record.get("generator", "nature"))].append(record)

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "prompts": {
            order: {
                "template": prompt_template_for(order),
                "sha256": PROMPT_TEMPLATE_SHA256[order],
            }
            for order in ORDERS
        },
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "model": model_name,
        "total_manifest_samples": total,
        "evaluated_samples": len(records),
        "manifest_sha256": manifest_sha256,
        "input_caption_manifest_sha256": manifest_sha256,
        "caption_manifest_sha256": caption_manifest_sha256,
        "inference_config": inference_config,
        "inference_config_sha256": inference_config_sha256,
        "overall": overall,
        "eligible": eligible_summary,
        "by_label": {
            key: _aggregate(value)
            for key, value in sorted(grouped_by_label.items())
        },
        "by_generator": {
            key: _aggregate(value)
            for key, value in sorted(grouped_by_generator.items())
        },
        "elapsed_seconds": elapsed,
        "query_independence": True,
    }
    if source_manifest_sha256 is not None:
        summary["source_manifest_sha256"] = source_manifest_sha256
    return summary


def load_eligible_sample_ids(
    path: Path,
    *,
    model_name: str | None = None,
    require_exact_format: bool = False,
) -> set[str]:
    """Load a model's strict-correct Vision-only sample IDs."""

    eligible: set[str] = set()
    seen: set[str] = set()
    for index, row in enumerate(_read_jsonl(path)):
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            raise ValueError(f"Missing sample_id in {path} at row {index}")
        if sample_id in seen:
            raise ValueError(f"Duplicate Vision-only sample_id: {sample_id}")
        seen.add(sample_id)
        if model_name is not None and row.get("model") != model_name:
            raise ValueError(
                f"Vision-only model mismatch at row {index}: "
                f"{row.get('model')!r} != {model_name!r}"
            )
        if row.get("outcome") != "strict_correct":
            continue
        if require_exact_format and not all(
            isinstance(row.get(order), dict)
            and row[order].get("format_exact") is True
            for order in ORDERS
        ):
            continue
        eligible.add(sample_id)
    return eligible


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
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
    """Wait for a delegated conflict evaluator, if its marker is present."""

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
    if marker.get("model") != model_name:
        raise ValueError(
            f"External-worker marker model mismatch at {marker_path}: "
            f"{marker.get('model')!r} != {model_name!r}"
        )

    manifest_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    if marker.get("manifest_sha256") != manifest_hash:
        raise ValueError(
            f"External-worker marker manifest hash mismatch at {marker_path}: "
            f"{marker.get('manifest_sha256')!r} != {manifest_hash!r}"
        )
    marker_caption_hash = marker.get("caption_manifest_sha256")
    if marker_caption_hash is not None:
        observed_caption_hash = caption_manifest_sha256(read_rows(data))
        if marker_caption_hash != observed_caption_hash:
            raise ValueError(
                f"External-worker marker caption hash mismatch at {marker_path}: "
                f"{marker_caption_hash!r} != {observed_caption_hash!r}"
            )

    failure_path = output_dir / EXTERNAL_WORKER_FAILURE
    failure = _external_worker_failure(failure_path)
    if failure is not None:
        raise failure
    summary_path = output_dir / "summary.json"
    deadline = time.monotonic() + timeout_seconds
    print(json.dumps({
        "delegated_external_worker": "waiting",
        "model": model_name,
        "expected_samples": expected_samples,
        "output_dir": str(output_dir),
    }, ensure_ascii=False), flush=True)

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
            evaluated = summary.get("evaluated_samples")
            if (
                isinstance(evaluated, bool)
                or not isinstance(evaluated, int)
                or evaluated < 0
                or evaluated > expected_samples
            ):
                raise ValueError(
                    f"Invalid evaluated_samples in {summary_path}: {evaluated!r}"
                )
            if summary.get("manifest_sha256") != manifest_hash:
                raise ValueError(
                    f"External-worker manifest hash mismatch at {summary_path}"
                )
            if marker_caption_hash is not None and summary.get(
                "caption_manifest_sha256"
            ) != marker_caption_hash:
                raise ValueError(
                    f"External-worker caption hash mismatch at {summary_path}"
                )
            if evaluated == expected_samples:
                print(json.dumps({
                    "delegated_external_worker": "complete",
                    "model": model_name,
                    "evaluated_samples": evaluated,
                    "manifest_sha256": manifest_hash,
                }, ensure_ascii=False), flush=True)
                return True

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out after {timeout_seconds:g}s waiting for delegated "
                f"external worker for {model_name} in {output_dir}"
            )
        time.sleep(min(poll_seconds, remaining))


def _discover_source_manifest_sha256(data: Path, rows: list[dict]) -> str | None:
    values = {
        str(row["source_manifest_sha256"])
        for row in rows
        if row.get("source_manifest_sha256") is not None
    }
    if len(values) > 1:
        raise ValueError("Conflicting source_manifest_sha256 values in manifest")
    value = next(iter(values), None)
    if value is None:
        generation_summary = data.with_name("summary.json")
        if generation_summary.is_file():
            try:
                payload = json.loads(generation_summary.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid caption-generation summary at {generation_summary}: {exc}"
                ) from exc
            if isinstance(payload, dict) and payload.get("manifest_sha256") is not None:
                value = str(payload["manifest_sha256"])
    if value is not None and _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"Invalid source_manifest_sha256: {value!r}")
    return value


def _load_existing(
    path: Path,
    *,
    model_name: str,
    rows: list[dict],
    manifest_sha256: str,
    captions_sha256: str,
    inference_config_sha256: str,
    eligible_sample_ids: set[str] | None,
    source_manifest_sha256: str | None,
) -> list[dict]:
    if not path.exists():
        return []
    existing = _read_jsonl(path)
    if len(existing) > len(rows):
        raise ValueError(
            f"Resume output has {len(existing)} rows but selected manifest has {len(rows)}"
        )
    for index, (record, row) in enumerate(zip(existing, rows)):
        if record.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(f"Resume protocol mismatch at row {index}")
        if record.get("prompt_template_sha256") != PROMPT_TEMPLATE_SHA256:
            raise ValueError(f"Resume prompt-template hash mismatch at row {index}")
        if record.get("model") != model_name:
            raise ValueError(f"Resume model mismatch at row {index}")
        if record.get("manifest_sha256") != manifest_sha256:
            raise ValueError(f"Resume manifest hash mismatch at row {index}")
        if record.get("caption_manifest_sha256") != captions_sha256:
            raise ValueError(f"Resume caption-manifest hash mismatch at row {index}")
        if record.get("inference_config_sha256") != inference_config_sha256:
            raise ValueError(f"Resume inference-config hash mismatch at row {index}")
        if record.get("source_manifest_sha256") != source_manifest_sha256:
            raise ValueError(f"Resume source-manifest hash mismatch at row {index}")
        if record.get("sample_id") != row["sample_id"]:
            raise ValueError(f"Resume sample order mismatch at row {index}")
        if record.get("caption_sha256") != row["caption_sha256"]:
            raise ValueError(f"Resume caption hash mismatch at row {index}")
        expected_eligible = (
            None
            if eligible_sample_ids is None
            else row["sample_id"] in eligible_sample_ids
        )
        if record.get("vision_only_eligible") is not expected_eligible:
            raise ValueError(f"Resume eligible-set mismatch at row {index}")
        for order in ORDERS:
            prediction = record.get(order)
            if not isinstance(prediction, dict):
                raise ValueError(f"Resume missing {order} prediction at row {index}")
            expected_prompt_hash = _sha256_text(
                prompt_for(order, row["conflict_caption"])
            )
            if prediction.get("rendered_prompt_sha256") != expected_prompt_hash:
                raise ValueError(f"Resume rendered-prompt hash mismatch at row {index}")
    return existing


def run(
    *,
    data: Path,
    output_dir: Path,
    model_name: str,
    infer: Callable[[dict, str], object],
    inference_config: dict[str, object],
    eligible_sample_ids: set[str] | None = None,
    vision_only_predictions: Path | None = None,
    require_eligible_exact_format: bool = False,
    limit: int = 0,
    start_index: int = 0,
    end_index: int = 0,
    resume: bool = False,
    checkpoint_every: int = 100,
) -> dict:
    """Run or resume strict conflict evaluation and write atomic summaries."""

    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    if limit < 0:
        raise ValueError("limit must not be negative")
    if eligible_sample_ids is not None and vision_only_predictions is not None:
        raise ValueError(
            "Pass either eligible_sample_ids or vision_only_predictions, not both"
        )
    if vision_only_predictions is not None:
        eligible_sample_ids = load_eligible_sample_ids(
            vision_only_predictions,
            model_name=model_name,
            require_exact_format=require_eligible_exact_format,
        )
    if eligible_sample_ids is not None:
        eligible_sample_ids = {str(value) for value in eligible_sample_ids}

    canonical_inference_config = _canonical_json_value(inference_config)
    if not isinstance(canonical_inference_config, dict):
        raise ValueError("inference_config must be a dictionary")
    config_hash = inference_config_sha256(canonical_inference_config)

    all_rows = read_rows(data)
    all_sample_ids = {row["sample_id"] for row in all_rows}
    if eligible_sample_ids is not None:
        unknown = eligible_sample_ids - all_sample_ids
        if unknown:
            examples = sorted(unknown)[:5]
            raise ValueError(f"Eligible set contains unknown sample IDs: {examples}")

    end_index = end_index or len(all_rows)
    if not 0 <= start_index <= end_index <= len(all_rows):
        raise ValueError(f"Invalid range [{start_index}, {end_index})")
    rows = all_rows[start_index:end_index]
    if limit:
        rows = rows[:limit]

    manifest_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    captions_hash = caption_manifest_sha256(all_rows)
    source_manifest_hash = _discover_source_manifest_sha256(data, all_rows)
    selected_eligible_count = (
        None
        if eligible_sample_ids is None
        else sum(row["sample_id"] in eligible_sample_ids for row in rows)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "paired_predictions.jsonl"
    summary_path = output_dir / "summary.json"
    if predictions_path.exists() and not resume:
        raise FileExistsError(f"Output exists; pass --resume: {predictions_path}")
    records = (
        _load_existing(
            predictions_path,
            model_name=model_name,
            rows=rows,
            manifest_sha256=manifest_hash,
            captions_sha256=captions_hash,
            inference_config_sha256=config_hash,
            eligible_sample_ids=eligible_sample_ids,
            source_manifest_sha256=source_manifest_hash,
        )
        if resume
        else []
    )

    prior_elapsed = 0.0
    if resume and summary_path.is_file():
        try:
            prior_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prior_summary = None
        if isinstance(prior_summary, dict):
            value = prior_summary.get("elapsed_seconds")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                prior_elapsed = max(0.0, float(value))

    started = time.time()

    def current_summary() -> dict:
        return summarize(
            records,
            len(rows),
            model_name,
            prior_elapsed + time.time() - started,
            manifest_sha256=manifest_hash,
            caption_manifest_sha256=captions_hash,
            inference_config=canonical_inference_config,
            inference_config_sha256=config_hash,
            eligible_set_size=selected_eligible_count,
            source_manifest_sha256=source_manifest_hash,
        )

    mode = "a" if records else "w"
    with predictions_path.open(mode, encoding="utf-8") as handle:
        for row in rows[len(records):]:
            responses = {order: infer(row, order) for order in ORDERS}
            record = classify(
                row,
                responses,
                model_name,
                manifest_sha256=manifest_hash,
                caption_manifest_sha256=captions_hash,
                inference_config_sha256=config_hash,
                vision_only_eligible=(
                    None
                    if eligible_sample_ids is None
                    else row["sample_id"] in eligible_sample_ids
                ),
                source_manifest_sha256=source_manifest_hash,
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            records.append(record)
            if len(records) % checkpoint_every == 0:
                summary = current_summary()
                _write_json(summary_path, summary)
                print(json.dumps({
                    "model": model_name,
                    "evaluated": len(records),
                    "total": len(rows),
                    "vision_rate": summary["overall"]["vision_rate"],
                    "text_rate": summary["overall"]["text_rate"],
                    "others_rate": summary["overall"]["others_rate"],
                }), flush=True)

    summary = current_summary()
    _write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary

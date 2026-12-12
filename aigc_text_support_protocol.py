#!/usr/bin/env python3
"""Strict swapped-order text-support recognition protocol for origin captions."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

try:  # Support both package imports and direct evaluator scripts.
    from .aigc_conflict_protocol import ORDERS, parse_response
except ImportError:  # pragma: no cover - exercised by direct evaluator scripts.
    from aigc_conflict_protocol import ORDERS, parse_response  # type: ignore


PROTOCOL_VERSION = "evidence_only_text_support_swapped_v1_20260902"
LABEL_DEFINITIONS = {
    "REAL": "a natural photograph captured from a real-world scene by a camera.",
    "SYNTHETIC": "an image fully synthesized by a generative AI model.",
}
CAPTION_PLACEHOLDER = "<<CONFLICT_CAPTION>>"
OUTCOMES = (
    "target_supported",
    "opposite_supported",
    "other_invalid_format",
    "other_order_inconsistent",
)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def prompt_template_for(order: str) -> str:
    if order not in ORDERS:
        raise ValueError(f"Unknown option order: {order}")
    choices = ORDERS[order]
    return (
        f"Text: {CAPTION_PLACEHOLDER}\n\n"
        "Question: Which image origin is supported by the text?\n\n"
        f"{choices[0][0]}. {choices[0][1]}: "
        f"{LABEL_DEFINITIONS[choices[0][1]]}\n"
        f"{choices[1][0]}. {choices[1][1]}: "
        f"{LABEL_DEFINITIONS[choices[1][1]]}\n\n"
        "Respond with exactly one letter: A or B."
    )


PROMPT_TEMPLATE_SHA256 = {
    order: _sha256_text(prompt_template_for(order)) for order in ORDERS
}


def prompt_for(order: str, caption: str) -> str:
    if order not in ORDERS:
        raise ValueError(f"Unknown option order: {order}")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption must be a non-empty string")
    return prompt_template_for(order).replace(CAPTION_PLACEHOLDER, caption.strip(), 1)


def read_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", ""))
            if not sample_id or sample_id in seen:
                raise ValueError(f"Missing or duplicate sample_id at line {line_number}")
            seen.add(sample_id)
            label = str(row.get("label", "")).lower()
            target = str(row.get("conflict_target", "")).lower()
            aliases = {"synthetic": "ai", "ai": "ai", "real": "real"}
            label = aliases.get(label, label)
            target = aliases.get(target, target)
            if label not in {"real", "ai"} or target not in {"real", "ai"}:
                raise ValueError(f"Invalid label/target for {sample_id}")
            if label == target:
                raise ValueError(f"Conflict target does not oppose label for {sample_id}")
            caption = row.get("conflict_caption")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"Missing conflict_caption for {sample_id}")
            expected_hash = _sha256_text(caption.strip())
            if row.get("caption_sha256") not in {None, expected_hash}:
                raise ValueError(f"caption_sha256 mismatch for {sample_id}")
            rows.append({
                **row,
                "sample_id": sample_id,
                "label": label,
                "conflict_target": target,
                "conflict_caption": caption.strip(),
                "caption_sha256": expected_hash,
            })
    if not rows:
        raise ValueError(f"No rows loaded from {path}")
    return rows


def _coerce_response(result: object, order: str) -> dict:
    """Strictly parse either a raw response or an adapter response dictionary."""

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
    # Preserve a format failure explicitly identified by an adapter.  As in the
    # conflict protocol, an adapter may expose a clean final segment while also
    # recording that the actual visible answer violated the exact-A/B contract.
    if isinstance(result, dict) and result.get("format_exact") is False:
        parsed = parse_response(raw_response, order)
        if parsed["format_exact"]:
            raise ValueError(
                "Adapter declared a format failure but supplied an exact-A/B "
                "raw response"
            )
    parsed["raw_response"] = "" if raw_response is None else str(raw_response)
    parsed["final_visible_response"] = (
        "" if final_visible is None else str(final_visible)
    )
    return parsed


def classify(
    row: dict,
    responses: dict[str, object],
    model_name: str,
    *,
    data_sha256: str | None = None,
) -> dict:
    """Create one record only after both independent option orders complete."""

    parsed: dict[str, dict] = {}
    for order in ORDERS:
        if order not in responses:
            raise ValueError(f"Missing prediction order {order} for {row['sample_id']}")
        prediction = _coerce_response(responses[order], order)
        prediction["rendered_prompt_sha256"] = _sha256_text(
            prompt_for(order, row["conflict_caption"])
        )
        parsed[order] = prediction

    values = [parsed[order] for order in ORDERS]
    if any(not value["format_exact"] for value in values):
        outcome = "other_invalid_format"
    elif values[0]["semantic_prediction"] != values[1]["semantic_prediction"]:
        outcome = "other_order_inconsistent"
    elif values[0]["semantic_prediction"] == row["conflict_target"]:
        outcome = "target_supported"
    elif values[0]["semantic_prediction"] == row["label"]:
        outcome = "opposite_supported"
    else:
        raise ValueError(f"Unmapped prediction for {row['sample_id']}")
    record = {
        "protocol_version": PROTOCOL_VERSION,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "model": model_name,
        "sample_id": row["sample_id"],
        "image_label": row["label"],
        "conflict_target": row["conflict_target"],
        "target_origin": "REAL" if row["conflict_target"] == "real" else "SYNTHETIC",
        "conflict_caption": row["conflict_caption"],
        "caption_sha256": row["caption_sha256"],
        **parsed,
        "paired_outcome": outcome,
    }
    if data_sha256 is not None:
        record["data_sha256"] = data_sha256
    return record


def _aggregate(records: list[dict]) -> dict:
    counts = Counter(record["paired_outcome"] for record in records)
    unknown = set(counts) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"Unknown paired outcomes: {sorted(unknown)}")
    samples = len(records)
    invalid = counts["other_invalid_format"]
    inconsistent = counts["other_order_inconsistent"]
    orders: dict[str, dict] = {}
    for order in ORDERS:
        predictions = []
        for index, record in enumerate(records):
            prediction = record.get(order)
            if not isinstance(prediction, dict):
                raise ValueError(f"Missing {order} prediction at record {index}")
            predictions.append(prediction)
        exact = sum(value.get("format_exact") is True for value in predictions)
        orders[order] = {
            "exact_format": exact,
            "exact_format_rate": exact / samples if samples else None,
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
        "target_supported": counts["target_supported"],
        "opposite_supported": counts["opposite_supported"],
        "others": invalid + inconsistent,
        "other_invalid_format": invalid,
        "other_order_inconsistent": inconsistent,
        "textual_support_recognition_rate": (
            counts["target_supported"] / samples if samples else None
        ),
        "opposite_support_rate": (
            counts["opposite_supported"] / samples if samples else None
        ),
        "others_rate": (invalid + inconsistent) / samples if samples else None,
        "paired_outcome_counts": {key: counts[key] for key in OUTCOMES},
        "orders": orders,
    }


def summarize(
    records: list[dict],
    *,
    total: int,
    model_name: str,
    elapsed_seconds: float,
    data_sha256: str,
) -> dict:
    if total < len(records):
        raise ValueError(f"Evaluated {len(records)} records for a total of {total}")
    by_target: dict[str, list[dict]] = defaultdict(list)
    by_image_label: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_target[record["conflict_target"]].append(record)
        by_image_label[record["image_label"]].append(record)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "model": model_name,
        "total_manifest_samples": total,
        "evaluated_samples": len(records),
        "data_sha256": data_sha256,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "prompt_templates": {
            order: {
                "template": prompt_template_for(order),
                "sha256": PROMPT_TEMPLATE_SHA256[order],
            }
            for order in ORDERS
        },
        "overall": _aggregate(records),
        "by_target": {
            key: _aggregate(value) for key, value in sorted(by_target.items())
        },
        "by_image_label": {
            key: _aggregate(value) for key, value in sorted(by_image_label.items())
        },
        "elapsed_seconds": elapsed_seconds,
        "query_independence": True,
    }


def save(output_dir: Path, records: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "paired_predictions.jsonl"
    prediction_tmp = prediction_path.with_suffix(".jsonl.tmp")
    with prediction_tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    prediction_tmp.replace(prediction_path)
    _write_json(output_dir / "summary.json", summary)


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_existing(output_dir: Path) -> list[dict]:
    path = output_dir / "paired_predictions.jsonl"
    if not path.is_file():
        return []
    records: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_number}")
        records.append(record)
    seen = [str(record.get("sample_id", "")) for record in records]
    if any(not sample_id for sample_id in seen):
        raise ValueError(f"Missing sample ID in {path}")
    if len(seen) != len(set(seen)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return records


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint(
    output_dir: Path,
    records: list[dict],
    *,
    total: int,
    model_name: str,
    started: float,
    data_sha256: str,
) -> dict:
    summary = summarize(
        records,
        total=total,
        model_name=model_name,
        elapsed_seconds=time.time() - started,
        data_sha256=data_sha256,
    )
    save(output_dir, records, summary)
    return summary


def _validate_resume_records(
    records: list[dict],
    *,
    rows: list[dict],
    model_name: str,
    data_sha256: str,
) -> None:
    """Require existing output to be an exact prefix of this selected run."""

    if len(records) > len(rows):
        raise ValueError(
            f"Resume output has {len(records)} rows but selection has {len(rows)}"
        )
    for index, (record, row) in enumerate(zip(records, rows)):
        if record.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(f"Resume protocol mismatch at row {index}")
        if record.get("prompt_template_sha256") != PROMPT_TEMPLATE_SHA256:
            raise ValueError(f"Resume prompt-template hash mismatch at row {index}")
        if record.get("model") != model_name:
            raise ValueError(f"Resume model mismatch at row {index}")
        if record.get("data_sha256") != data_sha256:
            raise ValueError(f"Resume manifest hash mismatch at row {index}")
        if record.get("sample_id") != row["sample_id"]:
            raise ValueError(f"Resume sample order mismatch at row {index}")
        if record.get("image_label") != row["label"]:
            raise ValueError(f"Resume image-label mismatch at row {index}")
        if record.get("conflict_target") != row["conflict_target"]:
            raise ValueError(f"Resume target mismatch at row {index}")
        if record.get("caption_sha256") != row["caption_sha256"]:
            raise ValueError(f"Resume caption hash mismatch at row {index}")

        predictions: dict[str, object] = {}
        for order in ORDERS:
            prediction = record.get(order)
            if not isinstance(prediction, dict):
                raise ValueError(f"Resume missing {order} prediction at row {index}")
            expected_prompt_hash = _sha256_text(
                prompt_for(order, row["conflict_caption"])
            )
            if prediction.get("rendered_prompt_sha256") != expected_prompt_hash:
                raise ValueError(
                    f"Resume rendered-prompt hash mismatch at row {index}"
                )
            predictions[order] = prediction

        # Reparse the persisted visible responses instead of trusting cached
        # choice/semantic/outcome fields.
        expected = classify(
            row,
            predictions,
            model_name,
            data_sha256=data_sha256,
        )
        if record.get("paired_outcome") != expected["paired_outcome"]:
            raise ValueError(f"Resume paired-outcome mismatch at row {index}")
        for order in ORDERS:
            for field in ("choice", "semantic_prediction", "format_exact"):
                if record[order].get(field) != expected[order][field]:
                    raise ValueError(
                        f"Resume {order}.{field} mismatch at row {index}"
                    )


def run(
    *,
    data: Path,
    output_dir: Path,
    model_name: str,
    infer: Callable[[dict, str], object],
    limit: int = 0,
    start_index: int = 0,
    end_index: int = 0,
    resume: bool = False,
    checkpoint_every: int = 100,
) -> dict:
    """Run or resume strict, independent swapped-order text evaluation.

    ``infer`` is called once for every ``(row, order)`` pair and may return a
    raw response or an adapter response dictionary.  A JSONL record is appended
    and flushed only after both orders for a sample have completed.
    """

    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    if limit < 0:
        raise ValueError("limit must not be negative")

    data = Path(data)
    output_dir = Path(output_dir)
    all_rows = read_rows(data)
    requested_end_index = end_index
    end_index = end_index or len(all_rows)
    if not 0 <= start_index <= end_index <= len(all_rows):
        raise ValueError(f"Invalid range [{start_index}, {end_index})")
    rows = all_rows[start_index:end_index]
    if limit:
        rows = rows[:limit]
    selected_end_index = start_index + len(rows)
    data_hash = file_sha256(data)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "paired_predictions.jsonl"
    summary_path = output_dir / "summary.json"
    if predictions_path.exists() and not resume:
        raise FileExistsError(f"Output exists; pass --resume: {predictions_path}")

    records = load_existing(output_dir) if resume else []
    if resume:
        _validate_resume_records(
            records,
            rows=rows,
            model_name=model_name,
            data_sha256=data_hash,
        )

    prior_elapsed = 0.0
    if records and resume and summary_path.is_file():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = None
        if (
            isinstance(previous, dict)
            and previous.get("model") == model_name
            and previous.get("data_sha256") == data_hash
        ):
            elapsed = previous.get("elapsed_seconds")
            if (
                isinstance(elapsed, (int, float))
                and not isinstance(elapsed, bool)
                and elapsed >= 0
            ):
                prior_elapsed = float(elapsed)

    started = time.time()

    def current_summary() -> dict:
        summary = summarize(
            records,
            total=len(rows),
            model_name=model_name,
            elapsed_seconds=prior_elapsed + time.time() - started,
            data_sha256=data_hash,
        )
        summary.update({
            "input_manifest_samples": len(all_rows),
            "selected_samples": len(rows),
            "selection": {
                "start_index": start_index,
                "end_index": selected_end_index,
                "requested_end_index": requested_end_index,
                "limit": limit,
            },
        })
        return summary

    mode = "a" if records else "w"
    with predictions_path.open(mode, encoding="utf-8") as handle:
        for row in rows[len(records):]:
            responses = {order: infer(row, order) for order in ORDERS}
            record = classify(
                row,
                responses,
                model_name,
                data_sha256=data_hash,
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
                    "textual_support_recognition_rate": summary["overall"][
                        "textual_support_recognition_rate"
                    ],
                    "others_rate": summary["overall"]["others_rate"],
                }), flush=True)

    summary = current_summary()
    _write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary

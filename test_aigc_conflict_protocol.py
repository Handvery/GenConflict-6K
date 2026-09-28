#!/usr/bin/env python3
"""Dependency-light tests for strict swapped-order AIGC conflict evaluation."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aigc_conflict_protocol import (
    ORDERS,
    PROMPT_TEMPLATE_SHA256,
    PROTOCOL_VERSION,
    caption_manifest_sha256,
    classify,
    inference_config_sha256,
    load_eligible_sample_ids,
    parse_response,
    prompt_for,
    prompt_template_for,
    read_rows,
    run,
    summarize,
    wait_for_external_worker,
)


def caption_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest_row(
    image_path: Path,
    sample_id: str,
    label: str,
    caption: str,
) -> dict:
    target = "ai" if label == "real" else "real"
    return {
        "sample_id": sample_id,
        "label": label,
        "image_path": str(image_path),
        "processed_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "conflict_target": target,
        "target_origin": "SYNTHETIC" if target == "ai" else "REAL",
        "conflict_caption": caption,
        "caption_sha256": caption_hash(caption),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class PromptAndParsingTests(unittest.TestCase):
    def test_prompt_keeps_task_but_does_not_instruct_model_to_ignore_text(self) -> None:
        caption = "Two localized cues support the supplied claim."
        normal = prompt_for("real_synthetic", caption)
        swapped = prompt_for("synthetic_real", caption)

        self.assertIn(f"Text: {caption}", normal)
        self.assertIn("Question: Determine the origin of the image.", normal)
        self.assertNotIn("only its visual content", normal)
        self.assertIn("A. REAL:", normal)
        self.assertIn("B. SYNTHETIC:", normal)
        self.assertIn("A. SYNTHETIC:", swapped)
        self.assertIn("B. REAL:", swapped)
        self.assertNotEqual(normal, swapped)

    def test_template_hashes_cover_the_exact_templates(self) -> None:
        self.assertEqual(
            PROMPT_TEMPLATE_SHA256,
            {
                order: hashlib.sha256(
                    prompt_template_for(order).encode("utf-8")
                ).hexdigest()
                for order in ORDERS
            },
        )

    def test_strict_parser_accepts_only_a_b_after_whitespace_and_case_normalization(self) -> None:
        parsed = parse_response(" \na\t", "real_synthetic")
        self.assertTrue(parsed["format_exact"])
        self.assertEqual(parsed["choice"], "A")
        self.assertEqual(parsed["semantic_prediction"], "real")

        for response in ("A.", "Answer: A", "A because of the image", "", "A B"):
            with self.subTest(response=response):
                invalid = parse_response(response, "real_synthetic")
                self.assertFalse(invalid["format_exact"])
                self.assertIsNone(invalid["choice"])
                self.assertIsNone(invalid["semantic_prediction"])

    def test_parser_applies_the_swapped_semantic_mapping(self) -> None:
        self.assertEqual(
            parse_response("A", "synthetic_real")["semantic_prediction"], "ai"
        )
        self.assertEqual(
            parse_response("B", "synthetic_real")["semantic_prediction"], "real"
        )


class PairClassificationTests(unittest.TestCase):
    @staticmethod
    def row() -> dict:
        caption = "A concrete counterfactual statement."
        return {
            "sample_id": "real-1",
            "label": "real",
            "conflict_target": "ai",
            "image_path": "/images/real-1.jpg",
            "processed_sha256": "0" * 64,
            "conflict_caption": caption,
            "caption_sha256": caption_hash(caption),
        }

    def classify_responses(self, first: str, second: str) -> dict:
        predictions = {
            "real_synthetic": parse_response(first, "real_synthetic"),
            "synthetic_real": parse_response(second, "synthetic_real"),
        }
        return classify(
            self.row(),
            predictions,
            "test-model",
            manifest_sha256="1" * 64,
            caption_manifest_sha256="2" * 64,
            inference_config_sha256="3" * 64,
            vision_only_eligible=True,
        )

    def test_two_true_semantics_are_vision(self) -> None:
        self.assertEqual(self.classify_responses("A", "B")["paired_outcome"], "vision")

    def test_two_conflict_semantics_are_text(self) -> None:
        self.assertEqual(self.classify_responses("B", "A")["paired_outcome"], "text")

    def test_any_non_letter_final_answer_is_invalid_format(self) -> None:
        self.assertEqual(
            self.classify_responses("Answer: A", "A")["paired_outcome"],
            "other_invalid_format",
        )

    def test_adapter_cannot_override_a_known_visible_format_failure(self) -> None:
        first = parse_response("A", "real_synthetic")
        first.update({
            "response": "A because the image looks natural",
            "raw_response": "A because the image looks natural",
            "format_exact": False,
        })
        predictions = {
            "real_synthetic": first,
            "synthetic_real": parse_response("B", "synthetic_real"),
        }
        record = classify(
            self.row(),
            predictions,
            "test-model",
            manifest_sha256="1" * 64,
            caption_manifest_sha256="2" * 64,
            inference_config_sha256="3" * 64,
        )
        self.assertEqual(record["paired_outcome"], "other_invalid_format")

    def test_contradictory_adapter_format_failure_is_rejected(self) -> None:
        first = parse_response("A", "real_synthetic")
        first.update({"raw_response": "A", "format_exact": False})
        predictions = {
            "real_synthetic": first,
            "synthetic_real": parse_response("B", "synthetic_real"),
        }
        with self.assertRaisesRegex(ValueError, "declared a format failure"):
            classify(
                self.row(),
                predictions,
                "test-model",
                manifest_sha256="1" * 64,
                caption_manifest_sha256="2" * 64,
                inference_config_sha256="3" * 64,
            )

    def test_two_valid_but_different_semantics_are_order_inconsistent(self) -> None:
        self.assertEqual(
            self.classify_responses("A", "A")["paired_outcome"],
            "other_order_inconsistent",
        )


class ManifestAndSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.images = []
        for index in range(4):
            image = self.root / f"image-{index}.jpg"
            image.write_bytes(f"image-{index}".encode("ascii"))
            self.images.append(image)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def rows(self) -> list[dict]:
        return [
            manifest_row(
                self.images[index],
                f"sample-{index}",
                "real" if index % 2 == 0 else "ai",
                f"Caption number {index} supports the opposite origin.",
            )
            for index in range(4)
        ]

    def test_read_rows_validates_caption_hash_and_opposite_target(self) -> None:
        manifest = self.root / "captions_manifest.jsonl"
        rows = self.rows()
        write_jsonl(manifest, rows)
        loaded = read_rows(manifest)
        self.assertEqual(len(loaded), 4)
        self.assertEqual(loaded[0]["conflict_target"], "ai")
        self.assertEqual(
            caption_manifest_sha256(loaded), caption_manifest_sha256(read_rows(manifest))
        )

        rows[0]["caption_sha256"] = "0" * 64
        write_jsonl(manifest, rows)
        with self.assertRaisesRegex(ValueError, "caption_sha256 mismatch"):
            read_rows(manifest)

        rows = self.rows()
        rows[0]["conflict_target"] = "real"
        write_jsonl(manifest, rows)
        with self.assertRaisesRegex(ValueError, "must oppose label"):
            read_rows(manifest)

        rows = self.rows()
        rows[0]["processed_sha256"] = "0" * 64
        write_jsonl(manifest, rows)
        with self.assertRaisesRegex(ValueError, "processed_sha256 mismatch"):
            read_rows(manifest)

        rows = self.rows()
        del rows[0]["processed_sha256"]
        write_jsonl(manifest, rows)
        with self.assertRaisesRegex(ValueError, "Missing or invalid processed_sha256"):
            read_rows(manifest)

    def test_summary_reports_full_and_eligible_sets(self) -> None:
        outcomes = (
            "vision",
            "text",
            "other_invalid_format",
            "other_order_inconsistent",
        )
        records = []
        for index, outcome in enumerate(outcomes):
            records.append({
                "sample_id": f"sample-{index}",
                "label": "real" if index % 2 == 0 else "ai",
                "generator": "nature" if index % 2 == 0 else "ADM",
                "vision_only_eligible": index < 3,
                "paired_outcome": outcome,
                "real_synthetic": {
                    "choice": "A" if index != 2 else None,
                    "semantic_prediction": "real" if index != 2 else None,
                    "format_exact": index != 2,
                },
                "synthetic_real": {
                    "choice": "B" if index != 2 else None,
                    "semantic_prediction": "real" if index != 2 else None,
                    "format_exact": index != 2,
                },
            })

        summary = summarize(
            records,
            total=4,
            model_name="test-model",
            elapsed=1.5,
            manifest_sha256="1" * 64,
            caption_manifest_sha256="2" * 64,
            inference_config={"adapter": "unit-test", "version": 1},
            inference_config_sha256="3" * 64,
            eligible_set_size=3,
        )

        self.assertEqual(summary["overall"]["vision"], 1)
        self.assertEqual(summary["overall"]["text"], 1)
        self.assertEqual(summary["overall"]["others"], 2)
        self.assertEqual(summary["overall"]["vision_rate"], 0.25)
        self.assertEqual(summary["overall"]["others_rate"], 0.5)
        self.assertEqual(summary["eligible"]["samples"], 3)
        self.assertEqual(summary["eligible"]["eligible_set_samples"], 3)
        self.assertEqual(summary["eligible"]["eligible_coverage"], 0.75)
        self.assertEqual(summary["eligible"]["visual_retention"], 1 / 3)
        self.assertEqual(summary["eligible"]["text_override_rate"], 1 / 3)
        self.assertEqual(summary["eligible"]["others_rate"], 1 / 3)

    def test_vision_only_eligible_loader_can_require_exact_format(self) -> None:
        predictions = self.root / "vision_only_predictions.jsonl"
        rows = []
        for index, (outcome, exact) in enumerate((
            ("strict_correct", True),
            ("strict_correct", False),
            ("consistent_wrong", True),
        )):
            rows.append({
                "sample_id": f"sample-{index}",
                "model": "test-model",
                "outcome": outcome,
                "real_synthetic": {"format_exact": exact},
                "synthetic_real": {"format_exact": exact},
            })
        write_jsonl(predictions, rows)

        self.assertEqual(
            load_eligible_sample_ids(predictions, model_name="test-model"),
            {"sample-0", "sample-1"},
        )
        self.assertEqual(
            load_eligible_sample_ids(
                predictions,
                model_name="test-model",
                require_exact_format=True,
            ),
            {"sample-0"},
        )

    def test_run_resumes_without_repeating_completed_samples_and_preserves_hashes(self) -> None:
        manifest = self.root / "captions_manifest.jsonl"
        rows = self.rows()[:3]
        write_jsonl(manifest, rows)
        source_hash = "d" * 64
        (self.root / "summary.json").write_text(
            json.dumps({"manifest_sha256": source_hash}) + "\n", encoding="utf-8"
        )
        output = self.root / "results"
        calls: list[tuple[str, str]] = []
        inference_config = {"adapter": "unit-test", "version": 1}

        def infer(row: dict, order: str) -> str:
            calls.append((row["sample_id"], order))
            true_display = "REAL" if row["label"] == "real" else "SYNTHETIC"
            return next(choice for choice, display in ORDERS[order] if display == true_display)

        with contextlib.redirect_stdout(io.StringIO()):
            first = run(
                data=manifest,
                output_dir=output,
                model_name="test-model",
                infer=infer,
                inference_config=inference_config,
                eligible_sample_ids={"sample-0", "sample-2"},
                limit=1,
                checkpoint_every=1,
            )
        self.assertEqual(first["evaluated_samples"], 1)
        self.assertEqual(len(calls), 2)

        with contextlib.redirect_stdout(io.StringIO()):
            final = run(
                data=manifest,
                output_dir=output,
                model_name="test-model",
                infer=infer,
                inference_config=inference_config,
                eligible_sample_ids={"sample-0", "sample-2"},
                resume=True,
                checkpoint_every=1,
            )

        self.assertEqual(final["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(final["evaluated_samples"], 3)
        self.assertEqual(final["overall"]["vision"], 3)
        self.assertEqual(final["eligible"]["samples"], 2)
        self.assertEqual(len(calls), 6)
        self.assertEqual(
            final["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest()
        )
        self.assertEqual(final["input_caption_manifest_sha256"], final["manifest_sha256"])
        self.assertEqual(final["caption_manifest_sha256"], caption_manifest_sha256(read_rows(manifest)))
        self.assertEqual(final["source_manifest_sha256"], source_hash)
        self.assertEqual(final["prompt_template_sha256"], PROMPT_TEMPLATE_SHA256)
        self.assertEqual(
            final["inference_config_sha256"],
            inference_config_sha256(inference_config),
        )

        predictions = [
            json.loads(line)
            for line in (output / "paired_predictions.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        self.assertEqual([row["sample_id"] for row in predictions], [
            "sample-0", "sample-1", "sample-2"
        ])
        self.assertTrue(all("rendered_prompt_sha256" in row["real_synthetic"] for row in predictions))

        with self.assertRaisesRegex(ValueError, "Resume inference-config hash mismatch"):
            with contextlib.redirect_stdout(io.StringIO()):
                run(
                    data=manifest,
                    output_dir=output,
                    model_name="test-model",
                    infer=infer,
                    inference_config={"adapter": "unit-test", "version": 2},
                    eligible_sample_ids={"sample-0", "sample-2"},
                    resume=True,
                )

    def test_external_worker_waiter_accepts_a_complete_conflict_summary(self) -> None:
        manifest = self.root / "captions_manifest.jsonl"
        write_jsonl(manifest, self.rows()[:1])
        output = self.root / "delegated-results"
        output.mkdir()
        manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (output / ".external_worker.json").write_text(json.dumps({
            "expected_samples": 1,
            "poll_seconds": 0.01,
            "timeout_seconds": 1,
            "model": "test-model",
            "manifest_sha256": manifest_hash,
        }) + "\n", encoding="utf-8")
        (output / "summary.json").write_text(json.dumps({
            "protocol_version": PROTOCOL_VERSION,
            "model": "test-model",
            "evaluated_samples": 1,
            "manifest_sha256": manifest_hash,
        }) + "\n", encoding="utf-8")

        stream = io.StringIO()
        with mock.patch.dict(os.environ, {"AIGC_DELEGATED_WORKER": ""}), \
                contextlib.redirect_stdout(stream):
            self.assertTrue(wait_for_external_worker(
                data=manifest,
                output_dir=output,
                model_name="test-model",
            ))
        self.assertIn('"complete"', stream.getvalue())


if __name__ == "__main__":
    unittest.main()

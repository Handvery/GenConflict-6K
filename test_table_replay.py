"""Regression tests for joining native Qwen outputs and scoring the paper tables."""
import json
import tempfile
import unittest
from pathlib import Path

import reproduce_tables as replay


class TableReplayTests(unittest.TestCase):
    def test_joins_native_outputs_by_id_and_counts_invalid_answers(self):
        manifest = {
            "r": {"label": "real", "conflict_target": "synthetic",
                  "caption_sha256": "caption-r", "processed_sha256": "image-r"},
            "s": {"label": "synthetic", "conflict_target": "real",
                  "caption_sha256": "caption-s", "processed_sha256": "image-s"},
        }
        answers = {
            "image_only": {"r": ["A", "B"], "s": ["B", "A"]},
            "text_only": {"r": ["B", "A"], "s": ["A", "B"]},
            "image_text": {"r": ["B", "A"], "s": ["A", "A"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for condition, responses in answers.items():
                folder = directory / condition
                folder.mkdir()
                version, field, hashes = replay.RUN_PROTOCOLS[condition]
                rows = []
                for sid in (("s", "r") if condition == "text_only" else ("r", "s")):
                    item = manifest[sid]
                    label_key = "image_label" if condition == "text_only" else "label"
                    record = {
                        "sample_id": sid, "model": "Qwen2.5-VL-7B-Instruct",
                        "protocol_version": version, field: hashes,
                        label_key: "real" if sid == "r" else "ai",
                        "caption_sha256": item["caption_sha256"],
                        "processed_sha256": item["processed_sha256"],
                    }
                    for order, answer in zip(replay.ORDERS, responses[sid]):
                        record[order] = {"response": answer}
                    rows.append(json.dumps(record))
                (folder / "paired_predictions.jsonl").write_text("\n".join(rows) + "\n")
            records = replay.qwen_predictions(directory, manifest)
            counts = replay.model_counts("Qwen2.5-VL-7B", manifest, records)
            self.assertEqual(counts["full"]["text_correct"], 2)
            self.assertEqual((counts["real"]["eligible"], counts["real"]["T"]), (1, 1))
            self.assertEqual((counts["synthetic"]["eligible"], counts["synthetic"]["O"]), (1, 1))
            path = directory / "text_only" / "paired_predictions.jsonl"
            path.write_text(path.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(ValueError, "expected 2 distinct benchmark IDs"):
                replay.qwen_predictions(directory, manifest)

    def test_preserves_the_archived_punctuation_rules(self):
        self.assertEqual(replay.paired_answer(["A.", "B."], "image_only", "Qwen2-VL-7B"), "real")
        self.assertIsNone(replay.paired_answer(["A.", "B."], "image_text", "Qwen2-VL-7B"))
        self.assertEqual(replay.paired_answer(["A.", "B."], "image_text", "mPLUG-Owl3-7B"), "real")

    def test_kimi_uses_the_final_segment_and_handles_incomplete_output(self):
        model = "Kimi-VL-A3B-Thinking"
        outputs = ["◁think▷B◁/think▷A<|im_end|>[EOS]", "◁think▷A◁/think▷B[EOS]"]
        self.assertEqual(replay.paired_answer(outputs, "image_text", model), "real")
        padded = [s + "[PAD][PAD]" for s in outputs]
        self.assertEqual(replay.paired_answer(padded, "text_only", model), "real")
        self.assertIsNone(replay.paired_answer(padded, "image_text", model))
        for condition in replay.CONDITIONS:
            with self.subTest(condition=condition):
                self.assertIsNone(replay.paired_answer(["◁think▷A", "B"], condition, model))


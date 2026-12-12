"""Dependency-light checks for the single-model Qwen release."""

from __future__ import annotations

from contextlib import redirect_stderr
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path

from evaluate_qwen25_vl_7b import MODEL_NAME, adapter_command, parse_args
from local_runtime import require_local_checkpoint, validate_qwen25_vl_7b_checkpoint


ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / "evaluate_qwen25_vl_7b.py"


class SingleModelEntryTests(unittest.TestCase):
    def test_only_one_model_entry_point(self) -> None:
        self.assertEqual(
            sorted(path.name for path in ROOT.glob("evaluate_*.py")),
            [ENTRY.name],
        )

    def test_model_name_is_fixed_and_generic_cli_flag_is_absent(self) -> None:
        common = ["--data", "manifest.jsonl", "--model-path", "checkpoint", "--output-dir", "runs"]
        self.assertEqual(MODEL_NAME, "Qwen2.5-VL-7B-Instruct")
        self.assertEqual(parse_args(common).condition, "image_text")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args([*common, "--model-name", "another-model"])

    def test_routes_each_condition_and_preserves_image_text_defaults(self) -> None:
        common = ["--data", "manifest.jsonl", "--model-path", "checkpoint", "--output-dir", "runs"]
        for condition, filename in (
            ("image_only", "evaluate_transformers_aigc.py"),
            ("text_only", "evaluate_transformers_aigc_text_support_v2.py"),
            ("image_text", "evaluate_qwen25_vl_7b.py"),
        ):
            with self.subTest(condition=condition):
                command = adapter_command(parse_args([*common, "--condition", condition, "--resume"]))
                self.assertEqual(Path(command[1]), ROOT / "qwen" / filename)
                self.assertIn("--resume", command)
                self.assertNotIn("--condition", command)
                if condition == "text_only":
                    self.assertEqual(command[command.index("--batch-size") + 1], "256")
                if condition == "image_text":
                    self.assertNotIn("--model-name", command)
                    self.assertNotIn("--batch-size", command)

    def test_checkpoint_guard_accepts_only_qwen25_vl_7b_dimensions(self) -> None:
        base = {
            "model_type": "qwen2_5_vl",
            "architectures": ["Qwen2_5_VLForConditionalGeneration"],
            "hidden_size": 3584,
            "num_hidden_layers": 28,
        }
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            config_path = checkpoint / "config.json"
            config_path.write_text(json.dumps(base), encoding="utf-8")
            self.assertEqual(require_local_checkpoint(checkpoint), checkpoint.resolve())
            validate_qwen25_vl_7b_checkpoint(checkpoint)
            for field, wrong in (
                ("model_type", "qwen3_vl"),
                ("architectures", ["OtherModel"]),
                ("hidden_size", 1536),
                ("num_hidden_layers", 12),
            ):
                bad = dict(base)
                bad[field] = wrong
                config_path.write_text(json.dumps(bad), encoding="utf-8")
                with self.subTest(field=field), self.assertRaisesRegex(
                    ValueError, "Qwen2.5-VL-7B"
                ):
                    validate_qwen25_vl_7b_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()

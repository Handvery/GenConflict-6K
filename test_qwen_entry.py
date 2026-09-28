"""Dependency-light checks for the single-model Qwen release."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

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
        source = ENTRY.read_text(encoding="utf-8")
        module = ast.parse(source)
        assignments = {
            target.id: node.value
            for node in module.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertEqual(
            ast.literal_eval(assignments["MODEL_NAME"]), "Qwen2.5-VL-7B-Instruct"
        )
        self.assertNotIn('"--model-name"', source)
        self.assertIn("validate_qwen25_vl_7b_checkpoint(args.model_path)", source)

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

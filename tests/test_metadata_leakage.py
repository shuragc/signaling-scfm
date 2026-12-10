"""Automated unit tests verifying metadata schema & zero patient/donor leakage."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_PATH = PROJECT_ROOT / "scripts" / "04_validate_metadata_and_splits.py"

spec = importlib.util.spec_from_file_location("validator", VALIDATOR_PATH)
assert spec and spec.loader
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class TestPhase0MetadataTemplates(unittest.TestCase):
    def test_templates_pass_strict_audit(self) -> None:
        meta_dir = PROJECT_ROOT / "data" / "metadata" / "templates"
        errors, _warnings, tables = validator.validate_tables(meta_dir, "_template")
        self.assertEqual(errors, [], f"Template validation failed with errors: {errors}")
        self.assertGreater(len(tables["cohort"]), 0)
        self.assertGreater(len(tables["patient"]), 0)
        self.assertGreater(len(tables["sample"]), 0)
        self.assertGreater(len(tables["pairing"]), 0)


if __name__ == "__main__":
    unittest.main()

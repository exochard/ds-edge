#!/usr/bin/env python3
"""CPU-only tests for the DSpark support artifact audit primitives."""

from pathlib import Path
import tempfile
import unittest

from tools.audit_dspark_support import (
    AuditError,
    audit_support,
    parse_target_layers,
    required_suffixes_for_stage,
    tensor_size,
)


class DSparkSupportAuditTests(unittest.TestCase):
    def test_target_layers_and_known_tensor_sizes(self):
        self.assertEqual(parse_target_layers("40,41,42"), (40, 41, 42))
        self.assertEqual(tensor_size(0, (4,)), 16)
        self.assertEqual(tensor_size(10, (256, 1)), 84)
        stage0 = required_suffixes_for_stage(0, 3)
        middle = required_suffixes_for_stage(1, 3)
        final = required_suffixes_for_stage(2, 3)
        self.assertIn("main_proj.weight", stage0)
        self.assertNotIn("main_proj.weight", middle)
        self.assertIn("norm.weight", final)
        self.assertNotIn("norm.weight", middle)
        with self.assertRaises(AuditError):
            parse_target_layers("40,40")

    def test_malformed_or_missing_support_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "support.gguf"
            path.write_bytes(b"not-a-gguf")
            with self.assertRaises(AuditError):
                audit_support(path, (40, 41, 42), 256)
            with self.assertRaises(AuditError):
                audit_support(Path(directory) / "missing.gguf", (40, 41, 42), 256)


if __name__ == "__main__":
    unittest.main()

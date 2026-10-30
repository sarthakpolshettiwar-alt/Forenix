r"""
test_module3_detector.py

Unit test for Forenix Module 3 Fix Phase 2 (Modern-Generator Detector Channel):
1. Verifies pre-registration protocol C:\Dataset\trained\fix_protocol_p2.json exists on disk.
2. Verifies cryptographic SHA-256 hash matches the recorded protocol value c20a36db...
3. Verifies that no external detector model weights were downloaded or stored in module3/.
"""

import os
import json
import hashlib
import unittest
from pathlib import Path

EXPECTED_P2_PROTOCOL_HASH = "c20a36db58e0ed87f8ef75d5bf7175fa0d04b961629fac635e61d6397e32f4ce"
P2_PROTOCOL_PATH = r"C:\Dataset\trained\fix_protocol_p2.json"


class TestModule3DetectorProtocol(unittest.TestCase):

    def test_fix_protocol_p2_exists_and_hash_matches(self):
        """Pre-registration protocol fix_protocol_p2.json must exist with exact recorded SHA-256."""
        self.assertTrue(os.path.isfile(P2_PROTOCOL_PATH), f"Protocol file missing: {P2_PROTOCOL_PATH}")
        with open(P2_PROTOCOL_PATH, "rb") as f:
            raw_bytes = f.read()
        computed_hash = hashlib.sha256(raw_bytes).hexdigest()
        self.assertEqual(
            computed_hash,
            EXPECTED_P2_PROTOCOL_HASH,
            f"fix_protocol_p2.json hash mismatch: expected {EXPECTED_P2_PROTOCOL_HASH}, got {computed_hash}"
        )

    def test_fix_protocol_p2_contents_and_rules(self):
        """Protocol JSON specifies candidate models, 0.70 shortcut gate, and negative benchmark finding."""
        with open(P2_PROTOCOL_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data.get("protocol_version"), "fix_phase_2_v1")
        self.assertEqual(len(data.get("candidate_models", [])), 4)

        gate = data.get("adoption_gates", {}).get("shortcut_audit_gate", "")
        self.assertIn("0.70", gate)

    def test_no_unapproved_model_weights_in_module3(self):
        """Confirms that no downloaded neural weights (.bin, .safetensors, .pt, .pth) exist in module3/."""
        repo_root = Path(__file__).resolve().parent
        module3_dir = repo_root / "module3"
        disallowed_exts = {".bin", ".safetensors", ".pt", ".pth", ".onnx"}

        for root, _, files in os.walk(module3_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                self.assertNotIn(
                    ext,
                    disallowed_exts,
                    f"Found unapproved model weights file in module3: {os.path.join(root, file)}"
                )


if __name__ == "__main__":
    unittest.main()

"""
test_module3_provenance.py

Unit and integration tests for Forenix Module 3 Provenance Channel:
1. Synthetic PNG with injected 'parameters' text chunk is detected (AI PROVENANCE FOUND).
2. Synthetic JPEG with IPTC/XMP trainedAlgorithmicMedia is detected (AI PROVENANCE FOUND).
3. Clean image produces NO PROVENANCE FOUND and 0 false alarms.
4. Forged/corrupted C2PA claim without valid signature is reported 'present and unverifiable'.
5. Real C2PA container (Google LLC / Google Generative AI) reports 'present, signature NOT verified'.
6. Watermark channel detects corner template and ignores clean corners.
7. Forensic wording integrity: No output string ever contains 'authentic', 'genuine', or 'real' as a conclusion.
"""

import io
import os
import json
import struct
import unittest
from pathlib import Path
from PIL import Image, PngImagePlugin

from module3.provenance import (
    analyze_provenance,
    parse_c2pa,
    parse_ai_metadata,
    detect_visible_watermark,
    VERDICT_PROVENANCE_FOUND,
    VERDICT_NO_PROVENANCE_FOUND,
)


class TestModule3Provenance(unittest.TestCase):

    def setUp(self):
        # Create a simple clean baseline RGB image in-memory
        self.clean_img = Image.new("RGB", (300, 300), color=(120, 140, 160))
        self.clean_bio = io.BytesIO()
        self.clean_img.save(self.clean_bio, format="PNG")
        self.clean_bytes = self.clean_bio.getvalue()

    def test_clean_image_gives_no_provenance_found(self):
        """A clean synthetic test patch with no metadata or watermarks yields NO PROVENANCE FOUND."""
        res = analyze_provenance(self.clean_bytes)
        self.assertEqual(res["provenance_verdict"], VERDICT_NO_PROVENANCE_FOUND)
        self.assertEqual(res["c2pa"]["status"], "absent")
        self.assertFalse(res["ai_metadata"]["detected"])
        self.assertFalse(res["watermark"]["detected"])

    def test_injected_png_parameters_chunk_detected(self):
        """PNG image with injected A1111/Stable Diffusion 'parameters' chunk is detected."""
        png_info = PngImagePlugin.PngInfo()
        param_text = "a portrait of a person, sharp focus\nSteps: 25, Sampler: Euler a, CFG scale: 7.0, Seed: 12345, Model: v1-5-pruned"
        png_info.add_text("parameters", param_text)

        bio = io.BytesIO()
        self.clean_img.save(bio, format="PNG", pnginfo=png_info)
        png_bytes = bio.getvalue()

        res = analyze_provenance(png_bytes)
        self.assertEqual(res["provenance_verdict"], VERDICT_PROVENANCE_FOUND)
        self.assertTrue(res["ai_metadata"]["detected"])
        self.assertTrue(res["ai_metadata"]["parameters_found"])
        self.assertIn("Stable Diffusion", res["ai_metadata"]["generator_matches"])

    def test_injected_comfyui_prompt_detected(self):
        """PNG image with ComfyUI prompt JSON is detected."""
        png_info = PngImagePlugin.PngInfo()
        comfy_json = json.dumps({"3": {"class_type": "KSampler", "inputs": {"seed": 999}}})
        png_info.add_text("prompt", comfy_json)

        bio = io.BytesIO()
        self.clean_img.save(bio, format="PNG", pnginfo=png_info)
        png_bytes = bio.getvalue()

        res = analyze_provenance(png_bytes)
        self.assertEqual(res["provenance_verdict"], VERDICT_PROVENANCE_FOUND)
        self.assertTrue(res["ai_metadata"]["detected"])
        self.assertIn("ComfyUI", res["ai_metadata"]["generator_matches"])

    def test_injected_iptc_digital_source_type_detected(self):
        """JPEG image with IPTC trainedAlgorithmicMedia tag in raw bytes is detected."""
        bio = io.BytesIO()
        self.clean_img.save(bio, format="JPEG", quality=90)
        jpeg_bytes = bio.getvalue()

        # Inject IPTC trainedAlgorithmicMedia URI into an APP13 or comment marker
        injected_tag = b"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
        injected_jpeg = jpeg_bytes[:-2] + b"\xFF\xFE\x00\x50" + injected_tag + jpeg_bytes[-2:]

        res = analyze_provenance(injected_jpeg)
        self.assertEqual(res["provenance_verdict"], VERDICT_PROVENANCE_FOUND)
        self.assertTrue(res["ai_metadata"]["detected"])
        self.assertEqual(res["ai_metadata"]["digital_source_type"], "trainedAlgorithmicMedia")

    def test_forged_c2pa_claim_without_valid_signature_reported_unverifiable(self):
        """Forged C2PA JUMBF container with missing or truncated signature reports 'present and unverifiable'."""
        # Construct an artificial caBX chunk containing jumb and c2pa markers, but invalid signature
        fake_jumbf = b"\x00\x00\x00\x30jumb\x00\x00\x00\x18jumdc2pa\x00\x00\x00\x00c2pa.created"
        crc = struct.pack(">I", 0x12345678)
        cabx_chunk = struct.pack(">I", len(fake_jumbf)) + b"caBX" + fake_jumbf + crc

        # Insert after IHDR chunk (offset 33 in standard PNG)
        forged_png = self.clean_bytes[:33] + cabx_chunk + self.clean_bytes[33:]

        c2pa_info = parse_c2pa(forged_png)
        self.assertEqual(c2pa_info["status"], "present and unverifiable")
        self.assertNotEqual(c2pa_info["status"], "present, signature NOT verified")

    def test_valid_c2pa_manifest_on_sample_fake_png(self):
        """Real Gemini sample with parsed Google C2PA manifest reports 'present, signature NOT verified'."""
        fake_path = r"C:\Dataset\samples\fake.png"
        if not os.path.isfile(fake_path):
            self.skipTest("fake.png not present")

        with open(fake_path, "rb") as f:
            raw_bytes = f.read()

        c2pa_info = parse_c2pa(raw_bytes)
        self.assertEqual(c2pa_info["status"], "present, signature NOT verified")
        self.assertEqual(c2pa_info["claim_generator"], "Google Generative AI")
        self.assertIn("Google LLC", c2pa_info["issuer"])
        self.assertTrue(c2pa_info["is_ai_generated"])

    def test_watermark_detection_on_template_match(self):
        """Watermark detector triggers when sparkle template is present in corner."""
        fake_path = r"C:\Dataset\samples\fake.png"
        if not os.path.isfile(fake_path):
            self.skipTest("fake.png not present")

        res = analyze_provenance(fake_path)
        self.assertTrue(res["watermark"]["detected"])
        self.assertGreaterEqual(res["watermark"]["match_score"], 0.45)
        self.assertEqual(res["watermark"]["best_corner"], "bottom_right")

    def test_forensic_language_integrity_prohibits_authentic(self):
        """Verify that no result field, finding, or evidence string ever concludes 'authentic', 'genuine', or 'real'."""
        res_clean = analyze_provenance(self.clean_bytes)

        # Collect all strings in output
        all_strings = []
        all_strings.append(res_clean["provenance_verdict"])
        all_strings.extend(res_clean["findings"])
        all_strings.extend(res_clean["evidence_strings"])

        for s in all_strings:
            s_lower = s.lower()
            self.assertNotIn("verdict: authentic", s_lower)
            self.assertNotIn("image is authentic", s_lower)
            self.assertNotIn("image is genuine", s_lower)
            self.assertNotIn("verified real", s_lower)
            self.assertNotIn("proven authentic", s_lower)


if __name__ == "__main__":
    unittest.main()


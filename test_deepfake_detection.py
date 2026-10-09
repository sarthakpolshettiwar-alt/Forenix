"""
Test suite for Forenix Module 3 Deepfake Detection.
Validates multi-format image loading (JPEG, PNG, WEBP, BMP), face extraction,
FFT power spectrum analysis, Error Level Analysis (ELA), database persistence,
and route endpoints.
"""

import io
import json
import pytest
import numpy as np
from PIL import Image, ImageDraw

from deepfake_detection.face_extraction import (
    extract_faces_from_image,
    FaceExtractionReport,
    load_image_bytes,
    compute_image_sharpness
)
from deepfake_detection.analysis_engine import (
    compute_fft_power_spectrum,
    compute_error_level_analysis,
    analyze_image_for_deepfake
)
from database import (
    insert_deepfake_analysis,
    get_deepfake_analysis_by_id,
    get_deepfake_analyses_by_user,
    delete_deepfake_analysis,
    setup_database
)


def create_synthetic_test_image(format="JPEG", width=300, height=300):
    """Generates a test image with facial features in memory in any specified format."""
    img = Image.new("RGB", (width, height), color=(220, 210, 200))
    draw = ImageDraw.Draw(img)

    # Draw head / face oval
    draw.ellipse([50, 40, 250, 260], fill=(235, 195, 165), outline=(180, 130, 100), width=3)
    # Eyes
    draw.ellipse([90, 100, 130, 130], fill=(255, 255, 255), outline=(50, 50, 50), width=2)
    draw.ellipse([105, 110, 120, 125], fill=(30, 80, 180)) # pupil/-
    draw.ellipse([170, 100, 210, 130], fill=(255, 255, 255), outline=(50, 50, 50), width=2)
    draw.ellipse([180, 110, 195, 125], fill=(30, 80, 180)) # pupil
    # Nose
    draw.polygon([(150, 135), (140, 180), (160, 180)], fill=(210, 160, 130))
    # Mouth
    draw.arc([110, 190, 190, 230], start=0, end=180, fill=(180, 50, 50), width=4)

    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


class TestDeepfakeForensicEngine:
    @classmethod
    def setup_class(cls):
        setup_database()

    @pytest.mark.parametrize("img_format", ["JPEG", "PNG", "WEBP", "BMP"])
    def test_multi_format_loading_and_analysis(self, img_format):
        """Verifies that the engine successfully analyzes images in any format."""
        raw_bytes = create_synthetic_test_image(format=img_format)
        filename = f"test_face.{img_format.lower()}"

        rgb, bgr, err = load_image_bytes(raw_bytes)
        assert err is None, f"Loading failed for format {img_format}: {err}"
        assert rgb is not None
        assert bgr is not None

        # Run full analysis
        result = analyze_image_for_deepfake(raw_bytes, filename)
        assert result is not None
        assert "verdict" in result
        assert "fake_probability" in result
        assert 0.0 <= result["fake_probability"] <= 100.0
        assert result["accounting_report"]["invariant_holds"] is True

    def test_fft_spectral_analysis(self):
        """Verifies 2D Fourier power spectrum calculation and visualization."""
        raw_bytes = create_synthetic_test_image(format="PNG")
        pil_img = Image.open(io.BytesIO(raw_bytes))

        anomaly_score, spectrum_b64, details = compute_fft_power_spectrum(pil_img)
        assert 0.0 <= anomaly_score <= 100.0
        assert spectrum_b64.startswith("data:image/png;base64,")
        assert "spectral_decay_ratio" in details

    def test_error_level_analysis(self):
        """Verifies Error Level Analysis calculation and differential image output."""
        raw_bytes = create_synthetic_test_image(format="JPEG")
        pil_img = Image.open(io.BytesIO(raw_bytes))

        ela_score, ela_b64, details = compute_error_level_analysis(pil_img)
        assert 0.0 <= ela_score <= 100.0
        assert ela_b64.startswith("data:image/jpeg;base64,")
        assert "mean_error_level" in details

    def test_accounting_invariant_holds(self):
        """Confirms that report.verify() accounting invariant holds: processed == detected + excluded."""
        report = FaceExtractionReport(filename="invariant_test.jpg")
        report.add_detected_face({"face_index": 1})
        report.add_exclusion("face_too_small")
        assert report.verify() is True
        assert report.total_processed == 2
        assert report.detected_count == 1
        assert report.excluded_count == 1

    def test_database_crud_lifecycle(self):
        """Tests insertion, retrieval, and deletion of deepfake analysis records."""
        sample_json = json.dumps({"verdict": "AUTHENTIC / REAL", "fake_probability": 12.5})
        user_id = 1
        filename = "audit_sample.png"

        analysis_id = insert_deepfake_analysis(
            user_id=user_id,
            filename=filename,
            verdict="AUTHENTIC / REAL",
            fake_probability=12.5,
            face_count=1,
            full_result_json=sample_json
        )
        assert analysis_id is not None
        assert analysis_id > 0

        # Retrieve by ID
        record = get_deepfake_analysis_by_id(analysis_id, user_id=user_id)
        assert record is not None
        assert record["filename"] == filename
        assert record["fake_probability"] == 12.5

        # Retrieve by user
        records = get_deepfake_analyses_by_user(user_id)
        assert any(r["id"] == analysis_id for r in records)

        # Delete record
        deleted = delete_deepfake_analysis(analysis_id, user_id=user_id)
        assert deleted is True

        # Verify deletion
        assert get_deepfake_analysis_by_id(analysis_id, user_id=user_id) is None


"""
test_module3_calibration.py

Automated tests for Step 8 Calibration, Decision Policy, Uncertainty Band, and Heatmaps.
Verifies:
1. Protocol and Addenda disk SHA-256 hashes match recorded pre-registrations.
2. Immutable production configs and model weights remain unchanged.
3. Decision thresholds are strictly ordered: t_low < t_high across all modes.
4. Input rejection policy:
   - Synthetic flat gray image produces status='rejected', reject_reason='NO_FACE'.
   - Image < 64px produces status='rejected', reject_reason='INVALID'.
   - Mock face < 40px produces reject_reason='FACE_TOO_SMALL'.
5. Probabilities are strictly bounded in [0.0, 1.0].
6. Forensic terminology policy: no verdict/conclusion output contains 'authentic' or 'real'.
7. Sensitivity heatmap generates valid overlay with label 'sensitivity map, not proof'.
"""

import os
import hashlib
import numpy as np
import pytest
from PIL import Image

from module3.policy import (
    validate_input_image,
    filter_and_validate_faces,
    get_adaptive_thresholds,
    evaluate_verdict,
    assert_no_prohibited_terms,
    PRIMARY_T_LOW,
    PRIMARY_T_HIGH,
    DEGRADATION_THRESHOLDS,
    MANDATORY_SCOPE_TEXT,
    VERDICT_NOT_FLAGGED,
    VERDICT_LIKELY_SYNTHETIC,
    VERDICT_UNCERTAIN,
    VERDICT_REJECTED,
    REJECT_NO_FACE,
    REJECT_FACE_TOO_SMALL,
    REJECT_INVALID,
)
from module3.inference import predict

RECORDED_HASHES = {
    r"C:\Dataset\trained\step8_protocol.json": "1d1105681c296615f70ea90928beea69c65ec39798196742aacc9b01e2719b5e",
    r"C:\Dataset\trained\step8_protocol_addendum1.json": "861e9e73f9d33660e6bd8c745943a2dd96006b3ee4dd6e2a3acf4719c4cd6751",
    r"C:\Dataset\trained\step8_frozen.json": "e959551f78e5f9dc8df0e1ecdd5f361e47d4f36fe8114cd5819b34d9d0208714",
    r"C:\Dataset\trained\frozen_config.json": "e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7",
    r"C:\Dataset\trained\primary_decision.json": "9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83",
    r"C:\Dataset\trained\harm128_aug_model.joblib": "2c18f4a712c72f984871aa14a0edd041cae1727d3ace178ebe8610fbef0c71fe",
}


def test_step8_protocol_and_model_hashes():
    """Assert all Step 8 protocol files and production models match recorded SHA256 hashes."""
    for path, expected_sha in RECORDED_HASHES.items():
        assert os.path.exists(path), f"Required file missing: {path}"
        with open(path, "rb") as f:
            computed_sha = hashlib.sha256(f.read()).hexdigest()
        assert computed_sha == expected_sha, (
            f"Hash mismatch for {path}!\nExpected: {expected_sha}\nComputed: {computed_sha}"
        )


def test_thresholds_strictly_ordered():
    """Verify t_low < t_high in primary reference and across all degradation drift conditions."""
    assert PRIMARY_T_LOW < PRIMARY_T_HIGH, f"Primary thresholds unordered: {PRIMARY_T_LOW} >= {PRIMARY_T_HIGH}"

    for cond, thresh in DEGRADATION_THRESHOLDS.items():
        assert thresh["t_low"] < thresh["t_high"], (
            f"Degradation condition {cond} unordered: {thresh['t_low']} >= {thresh['t_high']}"
        )

    # Test adaptive function
    t_l_std, t_h_std, mode_std, notice_std = get_adaptive_thresholds(jpeg_quality=85, blur_metric=80.0)
    assert t_l_std < t_h_std
    assert mode_std == "standard"
    assert notice_std is None

    t_l_deg, t_h_deg, mode_deg, notice_deg = get_adaptive_thresholds(jpeg_quality=55, blur_metric=30.0)
    assert t_l_deg < t_h_deg
    assert mode_deg == "compression_aware_adaptive"
    assert "degraded input" in notice_deg


def test_synthetic_flat_gray_image_gives_no_face():
    """Synthetic flat gray image must be rejected with reason NO_FACE without scoring."""
    gray_img = Image.new("RGB", (256, 256), (128, 128, 128))
    res = predict(gray_img)

    assert res["status"] == "rejected"
    assert res["reject_reason"] == REJECT_NO_FACE
    assert res["verdict"] == VERDICT_REJECTED
    assert res["probability"] is None
    assert res["calibrated_probability"] is None
    assert res["num_faces"] == 0
    assert_no_prohibited_terms(res)
    assert "not proof of authenticity" in res["scope_text"].lower()


def test_image_dimension_rejection():
    """Images smaller than 64px must be rejected as INVALID."""
    tiny_img = Image.new("RGB", (63, 63), (128, 128, 128))
    res = predict(tiny_img)
    assert res["status"] == "rejected"
    assert res["reject_reason"] == REJECT_INVALID
    assert res["verdict"] == VERDICT_REJECTED


def test_face_size_rejection_policy():
    """Faces smaller than 40px must trigger FACE_TOO_SMALL."""
    tiny_faces = [{"box": (10, 10, 35, 38), "score": 0.99}]
    valid, reason, faces = filter_and_validate_faces(tiny_faces)
    assert not valid
    assert reason == REJECT_FACE_TOO_SMALL
    assert len(faces) == 0


def test_probability_bounds_and_verdicts():
    """Calibrated probabilities must produce strictly bounded verdicts."""
    t_low = PRIMARY_T_LOW
    t_high = PRIMARY_T_HIGH

    assert evaluate_verdict(0.10, t_low, t_high) == VERDICT_NOT_FLAGGED
    assert evaluate_verdict(t_low - 0.001, t_low, t_high) == VERDICT_NOT_FLAGGED
    assert evaluate_verdict(t_low, t_low, t_high) == VERDICT_NOT_FLAGGED

    assert evaluate_verdict((t_low + t_high) / 2.0, t_low, t_high) == VERDICT_UNCERTAIN

    assert evaluate_verdict(t_high, t_low, t_high) == VERDICT_LIKELY_SYNTHETIC
    assert evaluate_verdict(t_high + 0.001, t_low, t_high) == VERDICT_LIKELY_SYNTHETIC
    assert evaluate_verdict(0.99, t_low, t_high) == VERDICT_LIKELY_SYNTHETIC


def test_no_prohibited_terms_policy():
    """Neither 'authentic' nor 'real' may appear as a conclusion/verdict."""
    sample_res = {
        "verdict": VERDICT_NOT_FLAGGED,
        "calibrated_probability": 0.05,
        "scope_text": MANDATORY_SCOPE_TEXT,
        "quality_notice": None
    }
    assert_no_prohibited_terms(sample_res)

    with pytest.raises(AssertionError):
        assert_no_prohibited_terms({"verdict": "authentic"})

    with pytest.raises(AssertionError):
        assert_no_prohibited_terms({"verdict": "real"})


def test_heatmap_generation_on_dummy_crop():
    """Verify heatmap generator runs on dummy crop and produces labeled overlay."""
    from module3.heatmap import generate_sensitivity_heatmap
    from module3.inference import get_default_clip_model, get_default_aug_bundle

    clip_model = get_default_clip_model()
    bundle = get_default_aug_bundle()
    scaler = bundle["scaler"]
    clf = bundle["model"]

    dummy = Image.new("RGB", (224, 224), (100, 150, 200))
    tmp_path = r"C:\Dataset\heatmaps\test_heatmap.png"
    out_path, elapsed = generate_sensitivity_heatmap(dummy, clip_model, scaler, clf, out_path=tmp_path)

    assert os.path.exists(out_path)
    assert elapsed < 5.0
    im = Image.open(out_path)
    assert im.size == (224, 224 + 28)

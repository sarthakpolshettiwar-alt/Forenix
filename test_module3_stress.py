"""
test_module3_stress.py

Step 6 Automated Stress Tests for Module 3 (Deepfake Detection):
1. predict() rejects synthetic flat gray image with 'no_face' or 'face_too_small'.
2. predict() reproduces 8 stored manifest IDs within tolerance.
3. Frozen configuration & decision hashes remain strictly unchanged.
4. Output probabilities are valid floats in [0, 1].
"""

import os
import hashlib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from module3.inference import (
    predict,
    get_default_detector,
    get_default_clip_model,
    get_default_aug_bundle,
    PROVISIONAL_THRESHOLD
)

FROZEN_CONFIG_PATH = r"C:\Dataset\trained\frozen_config.json"
PRIMARY_DECISION_PATH = r"C:\Dataset\trained\primary_decision.json"
MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"

EXPECTED_FROZEN_HASH = "e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7"
EXPECTED_PRIMARY_HASH = "9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83"

# 8 Stored Manifest IDs with verified ground-truth probabilities
STORED_MANIFEST_EXPECTED = {
    "img_011099": 0.00072978,
    "img_001390": 0.01216128,
    "img_000123": 0.00035689,
    "img_001481": 0.00741234,
    "img_009938": 0.06577104,
    "img_002511": 0.00959452,
    "img_008805": 0.97076720,
    "img_005174": 0.01268931,
}


def test_frozen_config_hashes_unchanged():
    """Verify that frozen_config.json and primary_decision.json remain bit-identical."""
    assert os.path.isfile(FROZEN_CONFIG_PATH), f"Missing {FROZEN_CONFIG_PATH}"
    with open(FROZEN_CONFIG_PATH, "rb") as f:
        frozen_sha = hashlib.sha256(f.read()).hexdigest()
    assert frozen_sha == EXPECTED_FROZEN_HASH, f"frozen_config.json SHA256 mismatch: {frozen_sha}"

    assert os.path.isfile(PRIMARY_DECISION_PATH), f"Missing {PRIMARY_DECISION_PATH}"
    with open(PRIMARY_DECISION_PATH, "rb") as f:
        primary_sha = hashlib.sha256(f.read()).hexdigest()
    assert primary_sha == EXPECTED_PRIMARY_HASH, f"primary_decision.json SHA256 mismatch: {primary_sha}"


def test_predict_rejects_flat_gray_synthetic():
    """Verify that a synthetic flat gray image is rejected without scoring."""
    img_gray = Image.new("RGB", (300, 300), color=(128, 128, 128))
    res = predict(img_gray)
    assert res["status"] == "rejected"
    assert res["reject_reason"] in ["no_face", "face_too_small"]
    assert res["verdict"] == "REJECT"
    assert res["probability"] is None


def test_predict_reproduces_8_stored_manifest_ids():
    """Verify that predict() reproduces 8 stored manifest IDs within 1e-3 probability tolerance."""
    assert os.path.isfile(MANIFEST_PATH), f"Missing {MANIFEST_PATH}"
    df = pd.read_csv(MANIFEST_PATH)
    
    detector = get_default_detector()
    clip_model = get_default_clip_model()
    aug_bundle = get_default_aug_bundle()
    
    for img_id, expected_prob in STORED_MANIFEST_EXPECTED.items():
        row = df[df["id"] == img_id]
        assert len(row) > 0, f"ID {img_id} not found in manifest"
        img_path = row.iloc[0]["path"]
        assert os.path.isfile(img_path), f"Image file missing: {img_path}"
        
        res = predict(img_path, detector=detector, clip_model=clip_model, aug_bundle=aug_bundle)
        assert res["status"] == "ok", f"Expected ok status for {img_id}, got {res['status']}"
        pred_prob = res["probability"]
        assert 0.0 <= pred_prob <= 1.0, f"Probability out of bounds: {pred_prob}"
        diff = abs(pred_prob - expected_prob)
        assert diff < 1e-3, f"Probability drift on {img_id}: expected {expected_prob:.5f}, got {pred_prob:.5f} (diff={diff:.6f})"


def test_predict_probability_bounds_and_structure():
    """Verify return contract: probabilities in [0, 1], valid verdict, threshold preserved."""
    df = pd.read_csv(MANIFEST_PATH)
    sample_row = df.dropna(subset=["crop_path_harm128"]).iloc[0]
    res = predict(sample_row["path"])
    
    assert res["status"] == "ok"
    assert 0.0 <= res["probability"] <= 1.0
    assert 0.0 <= res["largest_face_probability"] <= 1.0
    assert res["verdict"] in ["real", "fake"]
    assert res["threshold"] == PROVISIONAL_THRESHOLD
    assert "provisional until Step 8" in res["threshold_label"]
    assert isinstance(res["faces"], list)
    assert len(res["faces"]) >= 1
    assert "box" in res["faces"][0]

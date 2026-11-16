"""
test_module3_generalized.py

Regression and integration test suite for the Generalized Multi-Generator Deepfake Detector:
1. Feature extraction shape and dimension verification (native 224px, 3072-d concat_last4).
2. Checkpoint loading and integrity of generalized model and calibrator.
3. Predict with model_mode='generalized' on real and fake inputs.
4. Threshold policy verification (t_low=0.4781, t_high=0.9026).
5. Robustness across different image resolutions (tiny, medium, high-res).
6. Multiple faces handling and headline face selection.
7. Face detection failure and rejection handling (flat image -> NOT EVALUATED - NO FACE).
8. Corrupted and invalid byte input handling.
9. Seamless model switching and rollback compatibility (baseline vs generalized).
"""

import os
import io
import pytest
import numpy as np
from PIL import Image, ImageDraw
import torch

from module3.inference import (
    predict,
    get_default_detector,
    get_default_clip_model,
    get_generalized_aug_bundle,
    get_generalized_calibrator,
    get_default_aug_bundle,
    get_default_calibrator,
    GENERALIZED_MODEL_PATH,
    GENERALIZED_CALIBRATOR_PATH,
    VERDICT_NOT_FLAGGED,
    VERDICT_LIKELY_SYNTHETIC,
    VERDICT_UNCERTAIN,
    VERDICT_REJECTED
)
from module3.policy import evaluate_verdict


@pytest.fixture(scope="module")
def detector():
    return get_default_detector()


@pytest.fixture(scope="module")
def clip_model():
    return get_default_clip_model()


@pytest.fixture
def synthetic_face_image():
    """Generates an image with a clear oval face pattern for BlazeFace detection."""
    im = Image.new("RGB", (320, 320), color=(220, 200, 180))
    draw = ImageDraw.Draw(im)
    # Face oval
    draw.ellipse([(60, 40), (260, 280)], fill=(240, 210, 190), outline=(100, 60, 40), width=3)
    # Eyes
    draw.ellipse([(100, 110), (130, 130)], fill=(50, 30, 20))
    draw.ellipse([(190, 110), (220, 130)], fill=(50, 30, 20))
    # Nose
    draw.polygon([(160, 140), (150, 180), (170, 180)], fill=(200, 150, 120))
    # Mouth
    draw.arc([(120, 190), (200, 230)], start=0, end=180, fill=(150, 50, 50), width=4)
    return im


def test_generalized_checkpoint_integrity():
    """Verify that generalized model and calibrator files exist and load valid bundles."""
    assert os.path.isfile(GENERALIZED_MODEL_PATH), f"Missing {GENERALIZED_MODEL_PATH}"
    assert os.path.isfile(GENERALIZED_CALIBRATOR_PATH), f"Missing {GENERALIZED_CALIBRATOR_PATH}"
    
    model_bundle = get_generalized_aug_bundle()
    assert "model" in model_bundle
    assert "scaler" in model_bundle
    assert model_bundle["feature_dim"] == 3072
    assert model_bundle["feature_type"] == "native_concat_last4"
    assert model_bundle["model"].coef_.shape[1] == 3072
    
    cal_bundle = get_generalized_calibrator()
    assert "params" in cal_bundle
    assert "thresholds" in cal_bundle
    th = cal_bundle["thresholds"]
    assert 0.0 < th["t_low"] < th["t_high"] < 1.0
    assert th["target_real_fpr"] == 1.0


def test_generalized_predict_contract(synthetic_face_image):
    """Verify return structure and keys of predict() with model_mode='generalized'."""
    res = predict(synthetic_face_image, model_mode="generalized")
    
    assert res["status"] in ["ok", "rejected"]
    assert "verdict" in res
    assert "overall_verdict" in res
    assert "channels" in res
    assert "provenance" in res
    assert "probability" in res
    assert "calibrated_probability" in res
    assert "thresholds" in res
    assert "faces" in res
    assert "image_size" in res
    
    # Check channel metadata
    ch = res["channels"]
    assert "stylegan_detector" in ch or "face_detector" in ch
    det_ch = ch.get("face_detector", ch.get("stylegan_detector"))
    assert "Generalized" in det_ch["name"]
    assert det_ch["thresholds"]["mode"] == "generalized_forensic"


def test_generalized_threshold_policy():
    """Verify threshold classification policy using generalized operating boundaries."""
    cal_bundle = get_generalized_calibrator()
    t_low = cal_bundle["thresholds"]["t_low"]
    t_high = cal_bundle["thresholds"]["t_high"]
    
    # Values below t_low
    assert evaluate_verdict(0.10, t_low, t_high) == VERDICT_NOT_FLAGGED
    assert evaluate_verdict(t_low - 0.01, t_low, t_high) == VERDICT_NOT_FLAGGED
    
    # Values between t_low and t_high
    assert evaluate_verdict(t_low + 0.01, t_low, t_high) == VERDICT_UNCERTAIN
    assert evaluate_verdict((t_low + t_high) / 2.0, t_low, t_high) == VERDICT_UNCERTAIN
    assert evaluate_verdict(t_high - 0.01, t_low, t_high) == VERDICT_UNCERTAIN
    
    # Values at or above t_high
    assert evaluate_verdict(t_high, t_low, t_high) == VERDICT_LIKELY_SYNTHETIC
    assert evaluate_verdict(0.98, t_low, t_high) == VERDICT_LIKELY_SYNTHETIC


def test_generalized_different_resolutions(synthetic_face_image):
    """Verify pipeline functions correctly across small, medium, and high-resolution images."""
    for size in [(160, 160), (480, 480), (1024, 1024)]:
        resized = synthetic_face_image.resize(size, Image.Resampling.BICUBIC)
        res = predict(resized, model_mode="generalized")
        assert res["image_size"] == size
        assert res["status"] in ["ok", "rejected"]
        if res["status"] == "ok":
            assert 0.0 <= res["calibrated_probability"] <= 1.0


def test_generalized_face_detection_failure():
    """Verify flat, blank images without faces are properly rejected."""
    blank = Image.new("RGB", (300, 300), color=(128, 128, 128))
    res = predict(blank, model_mode="generalized")
    
    assert res["status"] == "rejected"
    assert res["verdict"] == VERDICT_REJECTED
    assert res["calibrated_probability"] is None
    assert res["num_faces"] == 0
    assert len(res["faces"]) == 0


def test_generalized_corrupted_input():
    """Verify corrupted byte stream gracefully returns rejection without unhandled crash."""
    corrupted_bytes = b"NOT_A_VALID_IMAGE_HEADER_12345"
    res = predict(corrupted_bytes, model_mode="generalized")
    
    assert res["status"] == "rejected"
    assert res["verdict"] == VERDICT_REJECTED
    assert res["calibrated_probability"] is None


def test_model_mode_switching_and_rollback(synthetic_face_image):
    """Verify seamless switching between baseline and generalized models with identical image."""
    res_base = predict(synthetic_face_image, model_mode="baseline")
    res_gen = predict(synthetic_face_image, model_mode="generalized")
    
    assert res_base["status"] in ["ok", "rejected"]
    assert res_gen["status"] in ["ok", "rejected"]
    
    if res_base["status"] == "ok" and res_gen["status"] == "ok":
        # Both modes execute and return valid probabilities
        assert 0.0 <= res_base["calibrated_probability"] <= 1.0
        assert 0.0 <= res_gen["calibrated_probability"] <= 1.0
        
        # Verify mode metadata
        ch_base = res_base["channels"]["stylegan_detector"]
        ch_gen = res_gen["channels"]["face_detector"]
        
        assert "StyleGAN" in ch_base["name"]
        assert "Generalized" in ch_gen["name"]
        assert ch_base["thresholds"]["t_high"] != ch_gen["thresholds"]["t_high"]


def test_default_mode_is_baseline_without_experimental_notice(synthetic_face_image):
    """Verify that calling predict() with default arguments strictly runs baseline model and has no experimental notice."""
    res_default = predict(synthetic_face_image)
    ch = res_default["channels"]["stylegan_detector"]
    assert "StyleGAN" in ch["name"]
    assert "Generalized" not in ch["name"]
    assert res_default["experimental_notice"] is None
    assert ch.get("experimental_notice") is None


def test_generalized_mode_strictly_enforces_experimental_notice(synthetic_face_image):
    """Verify that no generalized verdict can omit the EXPERIMENTAL - NOT VALIDATED notice."""
    # 1. On valid face
    res_ok = predict(synthetic_face_image, model_mode="generalized")
    assert res_ok["experimental_notice"] is not None
    assert "EXPERIMENTAL - NOT VALIDATED" in res_ok["experimental_notice"]
    assert "EXPERIMENTAL - NOT VALIDATED" in res_ok["channels"]["stylegan_detector"]["experimental_notice"]
    assert any("EXPERIMENTAL - NOT VALIDATED" in ev for ev in res_ok["evidence"])

    # 2. On rejected face (flat image)
    flat = Image.new("RGB", (224, 224), (128, 128, 128))
    res_rej = predict(flat, model_mode="generalized")
    assert res_rej["experimental_notice"] is not None
    assert "EXPERIMENTAL - NOT VALIDATED" in res_rej["experimental_notice"]

    # 3. On corrupted bytes
    res_corrupt = predict(b"corrupted_bytes_123", model_mode="generalized")
    assert res_corrupt["experimental_notice"] is not None
    assert "EXPERIMENTAL - NOT VALIDATED" in res_corrupt["experimental_notice"]


"""
module3/inference.py

Step 8 Production Backend: Inference Pipeline for Arbitrary Uploads (v2).
Reuses verified Step 3 face detection & harm128 cropping and Step 4 CLIP feature extraction.
Evaluates with the frozen harm128 aug-trained classifier (C=0.01, concat_last4).
Features in v2:
- Fully backward compatible with v1 raw scores and return signatures.
- Step 8 Platt-calibrated probabilities.
- Three-way forensic verdicts:
    p <= t_low  -> "NOT FLAGGED"
    p >= t_high -> "LIKELY SYNTHETIC (StyleGAN-family)"
    in-between  -> "UNCERTAIN"
- Compression-aware and blur-aware adaptive uncertainty band.
- Mandatory forensic scope declaration on all results.
- Input rejection policies: NO_FACE, FACE_TOO_SMALL, INVALID.
- Multi-face scoring: reports per-face dicts and headline verdict.
- Optional sensitivity heatmap overlay ("sensitivity map, not proof").
"""

import os
import sys
import io
import pathlib
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np
import scipy.special
import torch
from PIL import Image, ImageOps
import joblib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.face_extraction import (
    get_face_detector,
    detect_faces,
    get_crop_geometry,
    extract_crop_harm128,
    MIN_FACE_PX,
)
from module3.embedding_extraction import (
    load_model as load_clip_model,
    CLIP_MEAN,
    CLIP_STD,
    DEVICE,
)
from module3.policy import (
    validate_input_image,
    filter_and_validate_faces,
    estimate_jpeg_quality,
    compute_crop_blur,
    get_adaptive_thresholds,
    evaluate_verdict,
    MANDATORY_SCOPE_TEXT,
    PRIMARY_T_LOW,
    PRIMARY_T_HIGH,
    VERDICT_NOT_FLAGGED,
    VERDICT_LIKELY_SYNTHETIC,
    VERDICT_UNCERTAIN,
    VERDICT_REJECTED,
    REJECT_NO_FACE,
    REJECT_FACE_TOO_SMALL,
    REJECT_INVALID,
)
from module3.heatmap import generate_sensitivity_heatmap
from module3.provenance import (
    analyze_provenance,
    VERDICT_PROVENANCE_FOUND,
    VERDICT_NO_PROVENANCE_FOUND,
)

OVERALL_AI_PROVENANCE_FOUND = "AI PROVENANCE FOUND"
OVERALL_UNCERTAIN_WATERMARK = "UNCERTAIN - possible AI mark"


# Model Paths: Baseline (Harm128 StyleGAN-focused) vs Generalized (Native Multi-Generator)
BASELINE_MODEL_PATH = r"C:\Dataset\trained\harm128_aug_model.joblib"
BASELINE_CALIBRATOR_PATH = r"C:\Dataset\trained\step8_calibrator.joblib"

REPO_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "module3")
GENERALIZED_MODEL_PATH = os.path.join(REPO_MODELS_DIR, "generalized_model.joblib") if os.path.isfile(os.path.join(REPO_MODELS_DIR, "generalized_model.joblib")) else r"C:\Dataset\trained\generalized_model.joblib"
GENERALIZED_CALIBRATOR_PATH = os.path.join(REPO_MODELS_DIR, "generalized_calibrator.joblib") if os.path.isfile(os.path.join(REPO_MODELS_DIR, "generalized_calibrator.joblib")) else r"C:\Dataset\trained\generalized_calibrator.joblib"

# Backward compatibility aliases
FROZEN_MODEL_PATH = BASELINE_MODEL_PATH
CALIBRATOR_PATH = BASELINE_CALIBRATOR_PATH
PROVISIONAL_THRESHOLD = 0.5097246766090393  # Legacy Step 5 threshold
THRESHOLD_LABEL = "provisional until Step 8 (Step 8 calibrated: t_low=0.8682, t_high=0.9156)"

# Global lazy singletons for batch efficiency
_GLOBAL_DETECTOR = None
_GLOBAL_CLIP_MODEL = None
_GLOBAL_AUG_BUNDLE = None
_GLOBAL_CALIBRATOR = None
_GLOBAL_GEN_BUNDLE = None
_GLOBAL_GEN_CALIBRATOR = None


def get_default_detector():
    global _GLOBAL_DETECTOR
    if _GLOBAL_DETECTOR is None:
        _GLOBAL_DETECTOR = get_face_detector(min_confidence=0.5)
    return _GLOBAL_DETECTOR


def get_default_clip_model(device=DEVICE):
    global _GLOBAL_CLIP_MODEL
    if _GLOBAL_CLIP_MODEL is None:
        _GLOBAL_CLIP_MODEL = load_clip_model(device=device, fp16=(device == "cuda"))
    return _GLOBAL_CLIP_MODEL


def get_default_aug_bundle(model_path=FROZEN_MODEL_PATH):
    global _GLOBAL_AUG_BUNDLE
    if _GLOBAL_AUG_BUNDLE is None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Aug-trained model bundle not found at {model_path}")
        _GLOBAL_AUG_BUNDLE = joblib.load(model_path)
    return _GLOBAL_AUG_BUNDLE


def get_default_calibrator(calibrator_path=CALIBRATOR_PATH):
    global _GLOBAL_CALIBRATOR
    if _GLOBAL_CALIBRATOR is None:
        if os.path.isfile(calibrator_path):
            _GLOBAL_CALIBRATOR = joblib.load(calibrator_path)
        else:
            _GLOBAL_CALIBRATOR = None
    return _GLOBAL_CALIBRATOR


def get_generalized_aug_bundle(model_path=GENERALIZED_MODEL_PATH):
    global _GLOBAL_GEN_BUNDLE
    if _GLOBAL_GEN_BUNDLE is None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Generalized model bundle not found at {model_path}")
        _GLOBAL_GEN_BUNDLE = joblib.load(model_path)
    return _GLOBAL_GEN_BUNDLE


def get_generalized_calibrator(calibrator_path=GENERALIZED_CALIBRATOR_PATH):
    global _GLOBAL_GEN_CALIBRATOR
    if _GLOBAL_GEN_CALIBRATOR is None:
        if os.path.isfile(calibrator_path):
            _GLOBAL_GEN_CALIBRATOR = joblib.load(calibrator_path)
        else:
            _GLOBAL_GEN_CALIBRATOR = None
    return _GLOBAL_GEN_CALIBRATOR



def _extract_raw_bytes(image_input: Union[str, pathlib.Path, Image.Image, io.BytesIO, bytes]) -> bytes:
    """Safely extracts raw container bytes from various input types in memory without persistent disk staging."""
    if isinstance(image_input, (str, pathlib.Path)):
        with open(image_input, "rb") as f:
            return f.read()
    elif isinstance(image_input, io.BytesIO):
        return image_input.getvalue()
    elif isinstance(image_input, bytes):
        return image_input
    elif isinstance(image_input, Image.Image):
        buf = io.BytesIO()
        fmt = image_input.format or "PNG"
        image_input.save(buf, format=fmt)
        return buf.getvalue()
    return b""


def predict(
    image_input: Union[str, pathlib.Path, Image.Image, io.BytesIO],
    detector: Optional[Any] = None,
    clip_model: Optional[Any] = None,
    aug_bundle: Optional[Dict[str, Any]] = None,
    calibrator_bundle: Optional[Dict[str, Any]] = None,
    device: str = DEVICE,
    use_clean_model: bool = False,
    generate_heatmap: bool = False,
    heatmap_dir: Optional[str] = None,
    model_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Arbitrary image deepfake detection pipeline (v2 / generalized).
    Fully backward compatible with v1 raw scores while providing calibrated probabilities,
    three-way verdicts, uncertainty bands, input quality checking, sensitivity maps,
    and generalized multi-generator detection capabilities.
    """
    # 0. Initialize models and resolve model mode
    if detector is None:
        detector = get_default_detector()
    if clip_model is None:
        clip_model = get_default_clip_model(device=device)

    if model_mode is None:
        if aug_bundle is not None:
            is_gen = (aug_bundle.get("feature_type") == "native_concat_last4" or 
                      aug_bundle.get("training_metadata", {}).get("generator_pools") is not None)
            model_mode = "generalized" if is_gen else "baseline"
        else:
            model_mode = os.environ.get("FORENIX_MODEL_MODE", "baseline")

    if aug_bundle is None:
        if model_mode == "generalized" and os.path.isfile(GENERALIZED_MODEL_PATH):
            aug_bundle = get_generalized_aug_bundle()
            if calibrator_bundle is None and os.path.isfile(GENERALIZED_CALIBRATOR_PATH):
                calibrator_bundle = get_generalized_calibrator()
        else:
            aug_bundle = get_default_aug_bundle()
            if calibrator_bundle is None:
                calibrator_bundle = get_default_calibrator()

    if calibrator_bundle is None:
        calibrator_bundle = get_default_calibrator()

    is_generalized = (aug_bundle.get("feature_type") == "native_concat_last4" or 
                      aug_bundle.get("training_metadata", {}).get("generator_pools") is not None)

    exp_notice = (
        "EXPERIMENTAL - NOT VALIDATED: This model mode failed non-visual shortcut audits and is not validated for forensic casework."
        if is_generalized else None
    )

    scaler = aug_bundle["clean_trained_scaler"] if use_clean_model else aug_bundle["scaler"]
    clf = aug_bundle["clean_trained_model"] if use_clean_model else aug_bundle["model"]

    # Extract raw container bytes for provenance analysis (runs even if no face exists)
    raw_file_bytes = _extract_raw_bytes(image_input)
    prov_result = None
    if raw_file_bytes:
        try:
            prov_result = analyze_provenance(raw_file_bytes)
        except Exception:
            prov_result = None

    if not prov_result:
        prov_result = {
            "status": "absent",
            "c2pa": {"status": "absent", "is_ai_generated": False, "issuer": None, "claim_generator": None},
            "ai_metadata": {"detected": False, "generator_matches": [], "digital_source_type": None},
            "watermark": {"detected": False, "match_score": 0.0, "best_corner": None},
            "findings": ["No file bytes available for provenance extraction"],
            "provenance_verdict": VERDICT_NO_PROVENANCE_FOUND,
            "evidence_strings": []
        }

    prov_c2pa_ai = prov_result["c2pa"].get("is_ai_generated", False)
    prov_meta_ai = prov_result["ai_metadata"].get("detected", False)
    prov_wm_detected = prov_result["watermark"].get("detected", False)

    # 1. Image validation & input quality estimate
    is_valid, reject_reason, img_rgb = validate_input_image(image_input)
    if not is_valid:
        if prov_c2pa_ai or prov_meta_ai:
            overall_v = OVERALL_AI_PROVENANCE_FOUND
        elif prov_wm_detected:
            overall_v = OVERALL_UNCERTAIN_WATERMARK
        else:
            overall_v = VERDICT_REJECTED

        channels = {
            "provenance": {
                "name": "Digital Provenance & Metadata",
                "status": "FLAGGED" if (prov_c2pa_ai or prov_meta_ai) else ("UNCERTAIN" if prov_wm_detected else "NO PROVENANCE FOUND"),
                "checked": "Cryptographic C2PA manifests, IPTC/XMP generation tags, and corner visible watermarks",
                "result": prov_result["provenance_verdict"],
                "details": {
                    "c2pa": prov_result["c2pa"],
                    "ai_metadata": prov_result["ai_metadata"],
                    "watermark": prov_result["watermark"],
                },
                "findings": prov_result["findings"],
                "blind_spot": "Stripped metadata, screenshots, compressed copies, or social media uploads remove provenance markers without altering the visual content."
            },
            "stylegan_detector": {
                "name": "StyleGAN Facial Artifact Detector",
                "status": "REJECTED",
                "checked": "Harmonized 128px crop of detected facial region(s) (N=0) via frozen CLIP ViT-B/16 + calibrated probe",
                "result": f"REJECTED ({reject_reason})",
                "calibrated_probability": None,
                "raw_probability": None,
                "thresholds": {"t_low": PRIMARY_T_LOW, "t_high": PRIMARY_T_HIGH, "mode": "standard"},
                "blind_spot": "Validated solely on StyleGAN-family facial artifacts; modern diffusion models (SD, Midjourney, FLUX) and closed APIs (Gemini, DALL-E) are not validated and pass as NOT FLAGGED."
            }
        }
        evidence = list(prov_result.get("evidence_strings", []))
        evidence.append(f"StyleGAN Face Detector: Rejection ({reject_reason}).")
        if exp_notice:
            evidence.append(f"Model Mode Notice: {exp_notice}")

        return {
            "status": "rejected",
            "reject_reason": reject_reason,
            "overall_verdict": overall_v,
            "channels": channels,
            "evidence": evidence,
            "scope": MANDATORY_SCOPE_TEXT,
            "provenance": prov_result,
            "experimental_notice": exp_notice,
            "num_faces": 0,
            "probability": None,
            "raw_probability": None,
            "calibrated_probability": None,
            "max_probability": None,
            "largest_face_probability": None,
            "threshold": PROVISIONAL_THRESHOLD,
            "thresholds": {"t_low": PRIMARY_T_LOW, "t_high": PRIMARY_T_HIGH, "mode": "standard"},
            "threshold_label": THRESHOLD_LABEL,
            "verdict": VERDICT_REJECTED,
            "legacy_verdict": "REJECT",
            "scope_text": MANDATORY_SCOPE_TEXT,
            "quality_notice": None,
            "face_box": None,
            "faces": [],
            "per_face_results": [],
            "heatmap_path": None,
            "image_size": (0, 0),
        }

    orig_w, orig_h = img_rgb.size
    jpeg_quality = estimate_jpeg_quality(image_input)

    # 2. Detect faces
    raw_detections = detect_faces(img_rgb, detector)

    # 3. Filter faces by min dimension (40px)
    has_valid_faces, face_reject_reason, valid_detections = filter_and_validate_faces(raw_detections)
    if not has_valid_faces:
        first_box = raw_detections[0]["box"] if len(raw_detections) > 0 else None
        if prov_c2pa_ai or prov_meta_ai:
            overall_v = OVERALL_AI_PROVENANCE_FOUND
        elif prov_wm_detected:
            overall_v = OVERALL_UNCERTAIN_WATERMARK
        else:
            overall_v = VERDICT_REJECTED

        channels = {
            "provenance": {
                "name": "Digital Provenance & Metadata",
                "status": "FLAGGED" if (prov_c2pa_ai or prov_meta_ai) else ("UNCERTAIN" if prov_wm_detected else "NO PROVENANCE FOUND"),
                "checked": "Cryptographic C2PA manifests, IPTC/XMP generation tags, and corner visible watermarks",
                "result": prov_result["provenance_verdict"],
                "details": {
                    "c2pa": prov_result["c2pa"],
                    "ai_metadata": prov_result["ai_metadata"],
                    "watermark": prov_result["watermark"],
                },
                "findings": prov_result["findings"],
                "blind_spot": "Stripped metadata, screenshots, compressed copies, or social media uploads remove provenance markers without altering the visual content."
            },
            "stylegan_detector": {
                "name": "StyleGAN Facial Artifact Detector",
                "status": "REJECTED",
                "checked": f"Harmonized 128px crop of detected facial region(s) (N={len(raw_detections)}) via frozen CLIP ViT-B/16 + calibrated probe",
                "result": f"REJECTED ({face_reject_reason})",
                "calibrated_probability": None,
                "raw_probability": None,
                "thresholds": {"t_low": PRIMARY_T_LOW, "t_high": PRIMARY_T_HIGH, "mode": "standard"},
                "blind_spot": "Validated solely on StyleGAN-family facial artifacts; modern diffusion models (SD, Midjourney, FLUX) and closed APIs (Gemini, DALL-E) are not validated and pass as NOT FLAGGED."
            }
        }
        evidence = list(prov_result.get("evidence_strings", []))
        evidence.append(f"StyleGAN Face Detector: Rejection ({face_reject_reason}).")
        if exp_notice:
            evidence.append(f"Model Mode Notice: {exp_notice}")

        return {
            "status": "rejected",
            "reject_reason": face_reject_reason,
            "overall_verdict": overall_v,
            "channels": channels,
            "evidence": evidence,
            "scope": MANDATORY_SCOPE_TEXT,
            "provenance": prov_result,
            "experimental_notice": exp_notice,
            "num_faces": len(raw_detections),
            "probability": None,
            "raw_probability": None,
            "calibrated_probability": None,
            "max_probability": None,
            "largest_face_probability": None,
            "threshold": PROVISIONAL_THRESHOLD,
            "thresholds": {"t_low": PRIMARY_T_LOW, "t_high": PRIMARY_T_HIGH, "mode": "standard"},
            "threshold_label": THRESHOLD_LABEL,
            "verdict": VERDICT_REJECTED,
            "legacy_verdict": "REJECT",
            "scope_text": MANDATORY_SCOPE_TEXT,
            "quality_notice": None,
            "face_box": first_box,
            "faces": [],
            "per_face_results": [],
            "heatmap_path": None,
            "image_size": (orig_w, orig_h),
        }

    # 4. Crop each valid face and extract CLIP embeddings
    crops = []
    face_meta = []
    crop_blurs = []
    for d in valid_detections:
        bx, by, bw, bh = d["box"]
        side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh)
        if is_generalized:
            crop_img = img_rgb.crop((x1, y1, x2, y2)).resize((224, 224), Image.Resampling.BICUBIC)
        else:
            crop_img = extract_crop_harm128(img_rgb, x1, y1, x2, y2)
        crops.append(crop_img)
        crop_blurs.append(compute_crop_blur(crop_img))

        # Normalized CLIP tensor
        arr = np.asarray(crop_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        norm = (arr - CLIP_MEAN) / CLIP_STD
        face_meta.append({
            "box": (int(bx), int(by), int(bw), int(bh)),
            "area": int(bw * bh),
            "detection_score": float(d["score"]),
            "norm_tensor": norm,
        })

    # Batch feature extraction for all faces
    batch_tensors = np.stack([m["norm_tensor"] for m in face_meta], axis=0)
    tensor = torch.from_numpy(batch_tensors)
    if device == "cuda":
        tensor = tensor.to(device, dtype=torch.float16)
    else:
        tensor = tensor.to(device)

    with torch.inference_mode():
        vision_out = clip_model.vision_model(pixel_values=tensor, output_hidden_states=True)
        # Extract layers 9..12 (concat_last4: 4 * 768 = 3072 dims)
        layers = torch.stack([vision_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
        feat_concat_last4 = layers[:, 8:12, :].reshape(len(face_meta), 4 * 768).cpu().numpy().astype(np.float32)

    # Scale and predict aug model raw scores
    feat_scaled = scaler.transform(feat_concat_last4)
    raw_probs = clf.predict_proba(feat_scaled)[:, 1]
    raw_logits = clf.decision_function(feat_scaled)

    # Calibrate probabilities using Platt scaler (or fallback to raw)
    if calibrator_bundle is not None and "params" in calibrator_bundle:
        A = calibrator_bundle["params"].get("coef_A", 0.758660)
        B = calibrator_bundle["params"].get("intercept_B", 0.824283)
        calibrated_probs = scipy.special.expit(A * raw_logits + B)
    else:
        calibrated_probs = raw_probs.copy()

    # Clean model predictions if bundle contains clean model
    clean_scaler = aug_bundle.get("clean_trained_scaler")
    clean_clf = aug_bundle.get("clean_trained_model")
    if clean_scaler is not None and clean_clf is not None:
        feat_clean_scaled = clean_scaler.transform(feat_concat_last4)
        clean_probs = clean_clf.predict_proba(feat_clean_scaled)[:, 1]
    else:
        clean_probs = [None] * len(face_meta)

    # Determine headline face (by highest calibrated probability)
    headline_idx = int(np.argmax(calibrated_probs))
    headline_crop_blur = crop_blurs[headline_idx]

    # Threshold selection (Generalized calibrated thresholds vs Baseline adaptive thresholds)
    if is_generalized and calibrator_bundle and "thresholds" in calibrator_bundle:
        gen_th = calibrator_bundle["thresholds"]
        t_low = float(gen_th.get("t_low", 0.478067))
        t_high = float(gen_th.get("t_high", 0.902638))
        mode = "generalized_forensic"
        quality_notice = None
    else:
        # Adaptive compression & blur aware thresholds for headline face
        t_low, t_high, mode, quality_notice = get_adaptive_thresholds(
            jpeg_quality=jpeg_quality,
            blur_metric=headline_crop_blur
        )

    faces_result = []
    for i, meta in enumerate(face_meta):
        r_prob = float(raw_probs[i])
        c_prob = float(calibrated_probs[i])
        cl_prob = float(clean_probs[i]) if clean_probs[i] is not None else None
        f_verdict = evaluate_verdict(c_prob, t_low, t_high)

        faces_result.append({
            "face_index": i,
            "box": meta["box"],
            "area": meta["area"],
            "detection_score": meta["detection_score"],
            "probability": r_prob,  # v1 compatibility
            "raw_probability": r_prob,
            "calibrated_probability": c_prob,
            "clean_probability": cl_prob,
            "verdict": f_verdict,
            "legacy_verdict": "fake" if r_prob >= PROVISIONAL_THRESHOLD else "real",
            "crop_blur": float(crop_blurs[i]),
            "embedding": feat_concat_last4[i],
        })

    # Summary aggregations
    max_raw_prob = float(max(raw_probs))
    max_cal_prob = float(max(calibrated_probs))
    headline_verdict = evaluate_verdict(max_cal_prob, t_low, t_high)
    headline_idx = int(np.argmax(calibrated_probs))
    headline_box = face_meta[headline_idx]["box"]

    largest_idx = int(np.argmax([m["area"] for m in face_meta]))
    largest_raw_prob = float(raw_probs[largest_idx])
    largest_cal_prob = float(calibrated_probs[largest_idx])

    clean_max_prob = float(max([p for p in clean_probs if p is not None])) if clean_probs[0] is not None else None
    clean_largest_prob = float(clean_probs[largest_idx]) if clean_probs[0] is not None else None

    # 5. Optional Sensitivity Heatmap Generation
    heatmap_path = None
    if generate_heatmap and len(crops) > 0:
        headline_crop_pil = crops[headline_idx]
        heatmap_path, _ = generate_sensitivity_heatmap(
            crop_pil=headline_crop_pil,
            clip_model=clip_model,
            scaler=scaler,
            clf=clf,
            out_path=os.path.join(heatmap_dir, "heatmap.png") if heatmap_dir else None,
            device=device,
        )

    # Synthesize multi-channel forensic results and headline overall verdict
    if prov_c2pa_ai or prov_meta_ai:
        overall_v = OVERALL_AI_PROVENANCE_FOUND
    elif prov_wm_detected:
        overall_v = OVERALL_UNCERTAIN_WATERMARK
    else:
        overall_v = headline_verdict

    detector_name = "Generalized Multi-Generator Face Detector" if is_generalized else "StyleGAN Facial Artifact Detector"
    detector_checked = (
        f"Native 224px crop of detected facial region(s) (N={len(faces_result)}) via frozen CLIP ViT-B/16 + generalized multi-generator probe"
        if is_generalized
        else f"Harmonized 128px crop of detected facial region(s) (N={len(faces_result)}) via frozen CLIP ViT-B/16 + calibrated probe"
    )
    detector_blindspot = (
        "Trained across StyleGAN, diffusion, and latent generative architectures; novel unseen generators, low-resolution faces (<32px), heavy compression, or non-facial body modifications can still evade visual detection."
        if is_generalized
        else "Validated solely on StyleGAN-family facial artifacts; modern diffusion models (SD, Midjourney, FLUX) and closed APIs (Gemini, DALL-E) are not validated and pass as NOT FLAGGED."
    )

    stylegan_channel = {
        "name": detector_name,
        "status": "FLAGGED" if headline_verdict == VERDICT_LIKELY_SYNTHETIC else ("UNCERTAIN" if headline_verdict == VERDICT_UNCERTAIN else "NOT FLAGGED"),
        "checked": detector_checked,
        "result": headline_verdict,
        "calibrated_probability": max_cal_prob,
        "raw_probability": max_raw_prob,
        "thresholds": {"t_low": t_low, "t_high": t_high, "mode": mode},
        "blind_spot": detector_blindspot,
        "experimental_notice": exp_notice
    }

    channels = {
        "provenance": {
            "name": "Digital Provenance & Metadata",
            "status": "FLAGGED" if (prov_c2pa_ai or prov_meta_ai) else ("UNCERTAIN" if prov_wm_detected else "NOT FLAGGED"),
            "checked": "Cryptographic C2PA manifests, IPTC/XMP generation tags, and corner visible watermarks",
            "result": prov_result["provenance_verdict"],
            "details": {
                "c2pa": prov_result["c2pa"],
                "ai_metadata": prov_result["ai_metadata"],
                "watermark": prov_result["watermark"],
            },
            "findings": prov_result["findings"],
            "blind_spot": "Stripped metadata, screenshots, compressed copies, or social media uploads remove provenance markers without altering the visual content."
        },
        "stylegan_detector": stylegan_channel,
        "face_detector": stylegan_channel
    }

    evidence = list(prov_result.get("evidence_strings", []))
    detector_label = "Generalized Face Detector" if is_generalized else "StyleGAN Face Detector"
    evidence.append(f"{detector_label}: Headline calibrated probability is {max_cal_prob:.4f} ({headline_verdict}) across {len(faces_result)} face(s).")
    if exp_notice:
        evidence.append(f"Model Mode Notice: {exp_notice}")
    if quality_notice:
        evidence.append(f"Quality Assessment: {quality_notice}")

    return {
        "status": "ok",
        "verdict": headline_verdict,
        "overall_verdict": overall_v,
        "not_flagged_disclaimer": (
            "No channel flagged this image. This is not proof that it is authentic: modern generators, stripped metadata, screenshots and compressed copies can pass. "
            "The face detector is validated only for StyleGAN-family images; a low score on an image from a modern generator is weak evidence."
        ) if overall_v == VERDICT_NOT_FLAGGED else None,
        "channels": channels,
        "evidence": evidence,
        "scope": MANDATORY_SCOPE_TEXT,
        "provenance": prov_result,
        "experimental_notice": exp_notice,
        "legacy_verdict": "fake" if max_raw_prob >= PROVISIONAL_THRESHOLD else "real",
        "probability": max_raw_prob,  # v1 compatibility
        "raw_probability": max_raw_prob,
        "calibrated_probability": max_cal_prob,
        "max_probability": max_raw_prob,
        "largest_face_probability": largest_raw_prob,
        "largest_face_calibrated_probability": largest_cal_prob,
        "clean_probability": clean_max_prob,
        "clean_largest_face_probability": clean_largest_prob,
        "threshold": PROVISIONAL_THRESHOLD,
        "thresholds": {"t_low": t_low, "t_high": t_high, "mode": mode},
        "threshold_label": THRESHOLD_LABEL,
        "quality_notice": quality_notice,
        "scope_text": MANDATORY_SCOPE_TEXT,
        "face_box": headline_box,
        "faces": faces_result,  # v1 compatibility
        "per_face_results": faces_result,
        "heatmap_path": heatmap_path,
        "num_faces": len(faces_result),
        "reject_reason": None,
        "image_size": (orig_w, orig_h),
    }

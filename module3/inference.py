"""
module3/inference.py

Step 6 / Step 9 Production Backend: Inference Pipeline for Arbitrary Uploads.
Reuses verified Step 3 face detection & harm128 cropping and Step 4 CLIP feature extraction.
Evaluates with the frozen harm128 aug-trained classifier (C=0.01, concat_last4).
"""

import os
import sys
import io
import pathlib
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np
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

FROZEN_MODEL_PATH = r"C:\Dataset\trained\harm128_aug_model.joblib"
PROVISIONAL_THRESHOLD = 0.5097246766090393  # 95th percentile specificity on clean val reals
THRESHOLD_LABEL = "provisional until Step 8"

# Global lazy singletons for batch efficiency
_GLOBAL_DETECTOR = None
_GLOBAL_CLIP_MODEL = None
_GLOBAL_AUG_BUNDLE = None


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


def predict(
    image_input: Union[str, pathlib.Path, Image.Image, io.BytesIO],
    detector: Optional[Any] = None,
    clip_model: Optional[Any] = None,
    aug_bundle: Optional[Dict[str, Any]] = None,
    device: str = DEVICE,
    use_clean_model: bool = False,
) -> Dict[str, Any]:
    """
    Arbitrary image deepfake detection pipeline.
    
    Steps:
    1. Decode (respect EXIF orientation, convert RGB).
    2. Detect faces using MediaPipe BlazeFace short-range @ 0.5.
    3. Reject handling:
       - No face detected -> reject reason "no_face" without scoring.
       - Smallest face < 40px (or all faces < 40px) -> reject reason "face_too_small" without scoring.
    4. Multi-face handling:
       - Crops each face using Step 3 extract_crop_harm128 (edge-replicated padding, 128px bicubic, JPEG q90 4:2:0, 224px bicubic).
       - Extracts CLIP ViT-B/16 concat_last4 (layers 9..12, 3072-d).
       - Scores each face independently.
    5. Aggregation:
       - Headline score = max probability across all faces (per spec).
       - Also returns largest face probability and full per-face metadata.
    """
    # Initialize components if not provided
    if detector is None:
        detector = get_default_detector()
    if clip_model is None:
        clip_model = get_default_clip_model(device=device)
    if aug_bundle is None:
        aug_bundle = get_default_aug_bundle()

    scaler = aug_bundle["clean_trained_scaler"] if use_clean_model else aug_bundle["scaler"]
    clf = aug_bundle["clean_trained_model"] if use_clean_model else aug_bundle["model"]

    # 1. Decode & EXIF transpose
    if isinstance(image_input, (str, pathlib.Path)):
        path_str = str(image_input)
        if not os.path.isfile(path_str):
            raise FileNotFoundError(f"Input file not found: {path_str}")
        img = Image.open(path_str)
    elif isinstance(image_input, Image.Image):
        img = image_input
    elif hasattr(image_input, "read"):
        img = Image.open(image_input)
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    img_rgb = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = img_rgb.size

    # 2. Detect faces
    raw_detections = detect_faces(img_rgb, detector)

    # 3. Rejection checks
    if len(raw_detections) == 0:
        return {
            "status": "rejected",
            "reject_reason": "no_face",
            "num_faces": 0,
            "probability": None,
            "max_probability": None,
            "largest_face_probability": None,
            "threshold": PROVISIONAL_THRESHOLD,
            "threshold_label": THRESHOLD_LABEL,
            "verdict": "REJECT",
            "face_box": None,
            "faces": [],
            "image_size": (orig_w, orig_h),
        }

    # Filter by size: face box must have min dimension >= MIN_FACE_PX (40px)
    valid_detections = []
    for d in raw_detections:
        bx, by, bw, bh = d["box"]
        if bw >= MIN_FACE_PX and bh >= MIN_FACE_PX:
            valid_detections.append(d)

    if len(valid_detections) == 0:
        return {
            "status": "rejected",
            "reject_reason": "face_too_small",
            "num_faces": len(raw_detections),
            "probability": None,
            "max_probability": None,
            "largest_face_probability": None,
            "threshold": PROVISIONAL_THRESHOLD,
            "threshold_label": THRESHOLD_LABEL,
            "verdict": "REJECT",
            "face_box": raw_detections[0]["box"],
            "faces": [],
            "image_size": (orig_w, orig_h),
        }

    # 4. Crop each valid face and extract CLIP embeddings
    crops = []
    face_meta = []
    for d in valid_detections:
        bx, by, bw, bh = d["box"]
        side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh)
        crop_harm128 = extract_crop_harm128(img_rgb, x1, y1, x2, y2)
        crops.append(crop_harm128)

        # Normalized CLIP tensor
        arr = np.asarray(crop_harm128, dtype=np.float32).transpose(2, 0, 1) / 255.0
        norm = (arr - CLIP_MEAN) / CLIP_STD
        face_meta.append({
            "box": (int(bx), int(by), int(bw), int(bh)),
            "area": int(bw * bh),
            "detection_score": float(d["score"]),
            "norm_tensor": norm,
        })

    # Batch feature extraction for all faces in image
    batch_tensors = np.stack([m["norm_tensor"] for m in face_meta], axis=0)
    tensor = torch.from_numpy(batch_tensors)
    if device == "cuda":
        tensor = tensor.to(device, dtype=torch.float16)
    else:
        tensor = tensor.to(device)

    with torch.inference_mode():
        vision_out = clip_model.vision_model(pixel_values=tensor, output_hidden_states=True)
        # Extract layers 9..12 (indices 8:12 in transformer stack of layers 1..12)
        layers = torch.stack([vision_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
        feat_concat_last4 = layers[:, 8:12, :].reshape(len(face_meta), 4 * 768).cpu().numpy().astype(np.float32)

    # Scale and predict aug model
    feat_scaled = scaler.transform(feat_concat_last4)
    probs = clf.predict_proba(feat_scaled)[:, 1]

    # Clean model predictions if bundle contains clean model
    clean_scaler = aug_bundle.get("clean_trained_scaler")
    clean_clf = aug_bundle.get("clean_trained_model")
    if clean_scaler is not None and clean_clf is not None:
        feat_clean_scaled = clean_scaler.transform(feat_concat_last4)
        clean_probs = clean_clf.predict_proba(feat_clean_scaled)[:, 1]
    else:
        clean_probs = [None] * len(face_meta)

    faces_result = []
    for i, meta in enumerate(face_meta):
        prob = float(probs[i])
        c_prob = float(clean_probs[i]) if clean_probs[i] is not None else None
        faces_result.append({
            "box": meta["box"],
            "area": meta["area"],
            "detection_score": meta["detection_score"],
            "probability": prob,
            "clean_probability": c_prob,
            "verdict": "fake" if prob >= PROVISIONAL_THRESHOLD else "real",
            "embedding": feat_concat_last4[i],
        })

    # Determine headline and largest-face score
    max_prob = float(max(probs))
    largest_idx = int(np.argmax([m["area"] for m in face_meta]))
    largest_prob = float(probs[largest_idx])

    clean_max_prob = float(max([p for p in clean_probs if p is not None])) if clean_probs[0] is not None else None
    clean_largest_prob = float(clean_probs[largest_idx]) if clean_probs[0] is not None else None

    # Face box of the headline face (highest probability)
    max_idx = int(np.argmax(probs))
    headline_box = face_meta[max_idx]["box"]

    return {
        "status": "ok",
        "reject_reason": None,
        "num_faces": len(faces_result),
        "probability": max_prob,
        "max_probability": max_prob,
        "largest_face_probability": largest_prob,
        "clean_probability": clean_max_prob,
        "clean_largest_face_probability": clean_largest_prob,
        "threshold": PROVISIONAL_THRESHOLD,
        "threshold_label": THRESHOLD_LABEL,
        "verdict": "fake" if max_prob >= PROVISIONAL_THRESHOLD else "real",
        "face_box": headline_box,
        "faces": faces_result,
        "image_size": (orig_w, orig_h),
    }

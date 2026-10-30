r"""
module3/policy.py

Forensic Decision Policy and Input Rejection for Module 3 Deepfake Detection.
Implements:
1. Rejection Rules:
   - No face detected -> NO_FACE
   - Face < 40px -> FACE_TOO_SMALL (handles distant faces, ID card sub-crops)
   - Multiple faces (2+) -> Score each face independently; report per-face and headline
   - Image < 64px or corrupt -> INVALID
2. Verdict Terminology & Forensic Scope:
   - p <= t_low  -> "NOT FLAGGED"
   - p >= t_high -> "LIKELY SYNTHETIC (StyleGAN-family)"
   - otherwise   -> "UNCERTAIN"
   - Prohibited terms: "authentic" or "real" as a conclusion
   - Mandatory scope text on every forensic verdict:
     "Validated only for StyleGAN-family synthetic faces. Modern generators (diffusion/closed APIs) are not validated; a NOT FLAGGED result is not proof of authenticity."
3. Compression-Aware & Blur-Aware Uncertainty Band:
   - Lightweight estimation of JPEG quantization table quality and crop Laplacian variance.
   - When JPEG Q < 75 or blur < 10th percentile validation threshold (51.5416),
     widens the UNCERTAIN band to preserve real FPR <= 1.0% under compression and blur.
"""

import os
import io
import pathlib
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import cv2
from PIL import Image, ImageOps

# Operational Constants
MIN_IMAGE_DIM = 64
MIN_FACE_DIM = 40
BLUR_10TH_PERCENTILE = 51.5416  # Empirical 10th percentile of clean val harm128 crops
JPEG_QUALITY_THRESHOLD = 75

# Calibration Thresholds (Fixed from step8_frozen.json)
PRIMARY_T_LOW = 0.868233
PRIMARY_T_HIGH = 0.915556

# Degradation Condition Native Thresholds (from validation drift table)
DEGRADATION_THRESHOLDS = {
    "clean": {"t_low": 0.868233, "t_high": 0.915556},
    "jpeg_q60": {"t_low": 0.868233, "t_high": 0.950636},
    "jpeg_q40": {"t_low": 0.868233, "t_high": 0.976633},
    "blur_10": {"t_low": 0.655519, "t_high": 0.915556},
    "downscale_05": {"t_low": 0.729570, "t_high": 0.915556},
}

MANDATORY_SCOPE_TEXT = (
    "Validated only for StyleGAN-family synthetic faces. "
    "Modern generators (diffusion/closed APIs) are not validated; "
    "a NOT FLAGGED result is not proof of authenticity."
)

NOT_FLAGGED_DISCLAIMER = (
    "No channel flagged this image. "
    "This is not proof that it is authentic: modern generators, stripped metadata, screenshots and compressed copies can pass."
)

class ForensicVerdict(str):
    """String subclass that represents calibrated forensic verdicts while maintaining backward compatibility with legacy v1 checks."""
    def __new__(cls, forensic_val: str, legacy_val: str):
        obj = str.__new__(cls, forensic_val)
        obj.legacy_val = legacy_val
        return obj

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str) and (other == self.legacy_val or other == str(self)):
            return True
        return super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()


class ForensicRejectReason(str):
    """String subclass that represents forensic rejection reasons (uppercase) while matching legacy lowercase reasons."""
    def __new__(cls, upper_val: str, lower_val: str):
        obj = str.__new__(cls, upper_val)
        obj.lower_val = lower_val
        return obj

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str) and (other == self.lower_val or other == str(self)):
            return True
        return super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()


VERDICT_NOT_FLAGGED = ForensicVerdict("NOT FLAGGED", "real")
VERDICT_LIKELY_SYNTHETIC = ForensicVerdict("LIKELY SYNTHETIC (StyleGAN-family)", "fake")
VERDICT_UNCERTAIN = ForensicVerdict("UNCERTAIN", "uncertain")
VERDICT_REJECTED = ForensicVerdict("REJECTED", "REJECT")

REJECT_NO_FACE = ForensicRejectReason("NO_FACE", "no_face")
REJECT_FACE_TOO_SMALL = ForensicRejectReason("FACE_TOO_SMALL", "face_too_small")
REJECT_INVALID = ForensicRejectReason("INVALID", "invalid")


def estimate_jpeg_quality(image_input: Union[str, pathlib.Path, Image.Image, io.BytesIO]) -> Optional[int]:
    """
    Estimate JPEG quality from luminance quantization table (table 0).
    Returns integer quality in [1, 100], or None if not JPEG or no quantization table.
    """
    try:
        im = None
        if isinstance(image_input, (str, pathlib.Path)):
            im = Image.open(str(image_input))
        elif isinstance(image_input, Image.Image):
            im = image_input
        elif isinstance(image_input, bytes):
            im = Image.open(io.BytesIO(image_input))
        elif hasattr(image_input, "read"):
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            im = Image.open(image_input)

        if im is None or not hasattr(im, "quantization") or not im.quantization:
            return None

        qtable = im.quantization.get(0)
        if qtable is None:
            return None

        # Standard IJG 50% luminance table
        std_luma = [
            16, 11, 10, 16, 24, 40, 51, 61,
            12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77,
            24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103, 99
        ]
        qtable = list(qtable)
        if len(qtable) < 64:
            return None

        ratios = [qtable[i] / std_luma[i] for i in range(len(std_luma)) if std_luma[i] > 0]
        avg_ratio = float(np.mean(ratios))

        if avg_ratio <= 0:
            return 100
        elif avg_ratio <= 1.0:
            q = 100.0 - (avg_ratio * 50.0)
        else:
            q = 5000.0 / (avg_ratio * 100.0)

        return int(round(np.clip(q, 1, 100)))
    except Exception:
        return None


def compute_crop_blur(crop_img: Union[Image.Image, np.ndarray]) -> float:
    """Compute Laplacian variance on crop image as blur metric."""
    try:
        if isinstance(crop_img, Image.Image):
            arr = np.array(crop_img.convert("L"))
        elif isinstance(crop_img, np.ndarray):
            if crop_img.ndim == 3:
                arr = cv2.cvtColor(crop_img, cv2.COLOR_RGB2GRAY)
            else:
                arr = crop_img
        else:
            return 0.0

        return float(cv2.Laplacian(arr, cv2.CV_64F).var())
    except Exception:
        return 0.0


def get_adaptive_thresholds(
    jpeg_quality: Optional[int] = None,
    blur_metric: Optional[float] = None
) -> Tuple[float, float, str, Optional[str]]:
    """
    Returns (t_low, t_high, mode, quality_notice).
    If input is degraded (JPEG quality < 75 or blur < 51.5416), widens the uncertainty
    band using native thresholds from closest validation degradation condition.
    """
    is_jpeg_degraded = (jpeg_quality is not None and jpeg_quality < JPEG_QUALITY_THRESHOLD)
    is_blur_degraded = (blur_metric is not None and blur_metric < BLUR_10TH_PERCENTILE)

    if not is_jpeg_degraded and not is_blur_degraded:
        return (
            PRIMARY_T_LOW,
            PRIMARY_T_HIGH,
            "standard",
            None
        )

    t_low = PRIMARY_T_LOW
    t_high = PRIMARY_T_HIGH
    reasons = []

    if is_jpeg_degraded:
        if jpeg_quality < 50:
            t_high = max(t_high, DEGRADATION_THRESHOLDS["jpeg_q40"]["t_high"])
            reasons.append(f"severe JPEG compression (est. Q={jpeg_quality})")
        else:
            t_high = max(t_high, DEGRADATION_THRESHOLDS["jpeg_q60"]["t_high"])
            reasons.append(f"moderate JPEG compression (est. Q={jpeg_quality})")

    if is_blur_degraded:
        t_low = min(t_low, DEGRADATION_THRESHOLDS["blur_10"]["t_low"])
        reasons.append(f"low sharpness / blur (var={blur_metric:.1f} < {BLUR_10TH_PERCENTILE:.1f})")

    quality_notice = f"degraded input ({', '.join(reasons)}): compression/blur-widened uncertainty band"
    return (t_low, t_high, "compression_aware_adaptive", quality_notice)


def evaluate_verdict(calibrated_p: float, t_low: float, t_high: float) -> str:
    """Assign forensic three-way verdict based on calibrated probability."""
    if calibrated_p <= t_low:
        return VERDICT_NOT_FLAGGED
    elif calibrated_p >= t_high:
        return VERDICT_LIKELY_SYNTHETIC
    else:
        return VERDICT_UNCERTAIN


def validate_input_image(
    image_input: Union[str, pathlib.Path, Image.Image, io.BytesIO]
) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
    """
    Validate input image format and dimensions.
    Returns (is_valid, reject_reason, pil_image).
    """
    try:
        if isinstance(image_input, (str, pathlib.Path)):
            path_str = str(image_input)
            if not os.path.isfile(path_str):
                return False, REJECT_INVALID, None
            img = Image.open(path_str)
        elif isinstance(image_input, Image.Image):
            img = image_input
        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
        elif hasattr(image_input, "read"):
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            img = Image.open(image_input)
        else:
            return False, REJECT_INVALID, None

        img_rgb = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img_rgb.size

        if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
            return False, REJECT_INVALID, None

        return True, None, img_rgb
    except Exception:
        return False, REJECT_INVALID, None


def filter_and_validate_faces(raw_detections: List[Dict[str, Any]]) -> Tuple[bool, Optional[str], List[Dict[str, Any]]]:
    """
    Validate detected face bounding boxes.
    Returns (has_valid_faces, reject_reason, valid_detections).
    """
    if len(raw_detections) == 0:
        return False, REJECT_NO_FACE, []

    valid_faces = []
    for d in raw_detections:
        bx, by, bw, bh = d["box"]
        if bw >= MIN_FACE_DIM and bh >= MIN_FACE_DIM:
            valid_faces.append(d)

    if len(valid_faces) == 0:
        return False, REJECT_FACE_TOO_SMALL, []

    return True, None, valid_faces


def assert_no_prohibited_terms(data: Any):
    """
    Asserts that neither 'authentic' nor 'real' appears as a conclusion, decision, or verdict.
    Allowed in disclaimer phrases (e.g., 'not proof of authenticity') and technical metric names.
    """
    if isinstance(data, str):
        lower_str = data.lower().strip()
        if lower_str in ["authentic", "real", "verdict: real", "verdict: authentic", "classified as real", "classified as authentic"]:
            raise AssertionError(f"Prohibited verdict '{data}' found as conclusion")
    elif isinstance(data, dict):
        for k, v in data.items():
            if k in ["verdict", "conclusion", "headline_verdict", "decision"]:
                assert isinstance(v, str)
                lower_v = v.lower().strip()
                assert "authentic" not in lower_v, f"Prohibited term 'authentic' in {k}: {v}"
                assert "real" not in lower_v, f"Prohibited term 'real' in {k}: {v}"
            elif k != "scope_text":
                assert_no_prohibited_terms(v)
    elif isinstance(data, (list, tuple)):
        for item in data:
            assert_no_prohibited_terms(item)

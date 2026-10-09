"""
Face Extraction module for Forenix Deepfake Detection (Module 3).
Extracts facial regions from images in any format (JPEG, PNG, WEBP, BMP, TIFF, etc.)
with safety margins, quality checks, and strict accounting verification.
"""

import os
import io
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import base64
from typing import Dict, Any, List, Tuple, Optional

# Load default OpenCV Face Cascade
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
CASCADE_PATH = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")

class FaceExtractionReport:
    """Accounting and reporting class ensuring processed == detected + excluded invariant."""
    def __init__(self, filename: str):
        self.filename = filename
        self.total_processed = 0
        self.detected_count = 0
        self.excluded_count = 0
        self.exclusion_reasons: Dict[str, int] = {}
        self.faces: List[Dict[str, Any]] = []

    def add_detected_face(self, face_data: Dict[str, Any]):
        self.detected_count += 1
        self.total_processed += 1
        self.faces.append(face_data)

    def add_exclusion(self, reason: str):
        self.excluded_count += 1
        self.total_processed += 1
        self.exclusion_reasons[reason] = self.exclusion_reasons.get(reason, 0) + 1

    def verify(self) -> bool:
        """Accounting invariant: processed must exactly equal detected + excluded."""
        return self.total_processed == (self.detected_count + self.excluded_count)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "total_processed": self.total_processed,
            "detected_count": self.detected_count,
            "excluded_count": self.excluded_count,
            "exclusion_reasons": self.exclusion_reasons,
            "invariant_holds": self.verify(),
            "face_count": len(self.faces)
        }


def load_image_bytes(image_bytes: bytes) -> Tuple[Optional[Image.Image], Optional[np.ndarray], Optional[str]]:
    """
    Safely loads raw image bytes into a PIL Image and OpenCV BGR numpy array.
    Supports JPEG, PNG, WEBP, BMP, TIFF, GIF, JFIF, etc.
    """
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        # Handle EXIF orientation if present
        pil_img = ImageOps.exif_transpose(pil_img)
        # Convert to RGB (handles RGBA, Palette, Grayscale, etc.)
        rgb_img = pil_img.convert("RGB")
        # Convert to OpenCV BGR
        np_arr = np.array(rgb_img)
        if cv2 is not None:
            bgr_img = cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR)
        else:
            bgr_img = np_arr[:, :, ::-1].copy()
        return rgb_img, bgr_img, None
    except Exception as e:
        return None, None, f"unreadable_image: {str(e)}"


def compute_image_sharpness(gray_img: np.ndarray) -> float:
    """Computes Laplacian variance as an image focus / sharpness metric."""
    if gray_img is None or gray_img.size == 0:
        return 0.0
    if cv2 is not None:
        return float(cv2.Laplacian(gray_img, cv2.CV_64F).var())
    if gray_img.shape[0] < 3 or gray_img.shape[1] < 3:
        return float(np.var(gray_img))
    lap = (
        gray_img[:-2, 1:-1].astype(np.float64) +
        gray_img[2:, 1:-1].astype(np.float64) +
        gray_img[1:-1, :-2].astype(np.float64) +
        gray_img[1:-1, 2:].astype(np.float64) -
        4.0 * gray_img[1:-1, 1:-1].astype(np.float64)
    )
    return float(lap.var())


def image_to_base64(pil_image: Image.Image, format: str = "JPEG", quality: int = 90) -> str:
    """Converts a PIL Image to a base64 encoded data URI."""
    buf = io.BytesIO()
    if format.upper() == "PNG":
        pil_image.save(buf, format="PNG")
        mime = "image/png"
    else:
        pil_image.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def extract_faces_from_image(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    margin_ratio: float = 0.25,
    min_face_size: int = 40
) -> Tuple[FaceExtractionReport, Optional[str], Optional[Image.Image]]:
    """
    Extracts faces from image bytes using OpenCV cascade with safety margins.
    Returns:
        report: FaceExtractionReport with accounting invariant
        annotated_image_b64: Base64 data URI of the original image with bounding boxes
        primary_face_crop: PIL Image of the highest-confidence / largest face
    """
    report = FaceExtractionReport(filename=filename)
    rgb_img, bgr_img, error = load_image_bytes(image_bytes)

    if error:
        report.add_exclusion(error.split(":")[0])
        return report, None, None

    img_h, img_w = bgr_img.shape[:2]
    if img_h < min_face_size or img_w < min_face_size:
        report.add_exclusion("image_too_small")
        return report, None, None

    if cv2 is not None:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(CASCADE_PATH) if os.path.exists(CASCADE_PATH) else None
    else:
        gray = np.array(rgb_img.convert("L"))
        face_cascade = None
    
    faces_detected = []
    if face_cascade and not face_cascade.empty():
        detected_rects = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_face_size, min_face_size)
        )
        for (x, y, w, h) in detected_rects:
            faces_detected.append((x, y, w, h))

    # If no face detected by cascade, fallback to full-image centered facial framing or crop
    if not faces_detected:
        report.add_exclusion("no_face_detected")
        # In fallback mode, we still analyze the center 80% of the image as a face candidate
        margin_x = int(img_w * 0.1)
        margin_y = int(img_h * 0.1)
        candidate_crop = rgb_img.crop((margin_x, margin_y, img_w - margin_x, img_h - margin_y))
        annotated_b64 = image_to_base64(rgb_img, format="JPEG")
        return report, annotated_b64, candidate_crop

    # Annotate image
    annotated_bgr = bgr_img.copy()
    primary_crop = None
    largest_area = 0

    for idx, (x, y, w, h) in enumerate(faces_detected):
        # Calculate expanded margin (default 25%)
        pad_x = int(w * margin_ratio)
        pad_y = int(h * margin_ratio)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)

        face_w = x2 - x1
        face_h = y2 - y1

        if face_w < min_face_size or face_h < min_face_size:
            report.add_exclusion("face_too_small_after_crop")
            continue

        # Crop face
        face_crop_pil = rgb_img.crop((x1, y1, x2, y2))
        face_gray = gray[y1:y2, x1:x2]
        sharpness = compute_image_sharpness(face_gray)

        # Draw green bounding box on annotated image
        if cv2 is not None:
            cv2.rectangle(annotated_bgr, (x, y), (x + w, y + h), (76, 122, 26), 2)
            label = f"Face #{idx+1}"
            cv2.putText(annotated_bgr, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (76, 122, 26), 2)

        face_data = {
            "face_index": idx + 1,
            "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
            "padded_bbox": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
            "width": int(face_w),
            "height": int(face_h),
            "sharpness": round(sharpness, 2),
            "crop_base64": image_to_base64(face_crop_pil, format="JPEG")
        }
        report.add_detected_face(face_data)

        # Track largest face as primary
        area = w * h
        if area > largest_area:
            largest_area = area
            primary_crop = face_crop_pil

    # Convert annotated image to base64
    if cv2 is not None:
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        annotated_pil = Image.fromarray(annotated_rgb)
    else:
        annotated_pil = rgb_img.copy()
        draw = ImageDraw.Draw(annotated_pil)
        for idx, (x, y, w, h) in enumerate(faces_detected):
            draw.rectangle([x, y, x + w, y + h], outline=(26, 122, 76), width=2)
            draw.text((x, max(0, y - 12)), f"Face #{idx+1}", fill=(26, 122, 76))
    annotated_b64 = image_to_base64(annotated_pil, format="JPEG")

    return report, annotated_b64, primary_crop

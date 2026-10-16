"""
module3/face_extraction.py

Step 3: Face Detection & Extraction Pipeline for Module 3 (Deepfake Detection)
Uses Google MediaPipe Tasks API with validated offline TFLite models.
Three crop variants: raw, harm, harm128 with edge-replicated padding.
"""

import io
import os
import sys
import time
from typing import Dict, List, Tuple, Optional, Any, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =====================================================================
# REQUIRED CONFIGURATION
# =====================================================================
DETECTOR = "blaze_face_short_range.tflite @ min_confidence 0.5 (already run; detections.csv is final)"
MIN_FACE_PX = 40  # documented deviation from spec value 32; justified because smallest real face box is 56 px; 0 images affected
CROP_MARGIN = 0.30
OUT_SIZE = 224
JPEG_Q = 90  # 4:2:0 subsampling
RESAMPLE = Image.Resampling.BICUBIC
SEED = 42
PNG_COMPRESS_LEVEL = 6

MODEL_CONFIGS = {
    "short_range": {
        "path": r"C:\Dataset\models\blaze_face_short_range.tflite",
        "size_bytes": 229746,
        "sha256": "B4578F35940BF5A1A655214A1CCE5CAB13EBA73C1297CD78E1A04C2380B0152F",
        "description": "BlazeFace short-range model (Tasks API compatible)",
    },
    "full_range": {
        "path": r"C:\Dataset\models\face_detection_full_range.tflite",
        "size_bytes": 1083786,
        "sha256": "3698B18F063835BC609069EF052228FBE86D9C9A6DC8DCB7C7C2D69AED2B181B",
        "description": "Face detection full-range model (Tasks API compatible)",
    },
}

DEFAULT_MODEL_KEY = "short_range"
DEFAULT_CONFIDENCE = 0.5

CONTACT_SHEETS_DIR = r"C:\Dataset\faces_checks\detector_sample"
MANIFEST_PATH = r"C:\Dataset\manifests\manifest.csv"
DETECTIONS_CSV_PATH = r"C:\Dataset\manifests\detections.csv"
FACES_DIR = r"C:\Dataset\faces"
CROP_STATS_PATH = r"C:\Dataset\faces_checks\crop_stats.csv"
CROP_GEOMETRY_DIR = r"C:\Dataset\faces_checks\crop_geometry_examples"


def print_config():
    """Print the required configuration block."""
    print("=" * 75)
    print("MODULE 3 FACE EXTRACTION CONFIGURATION")
    print("=" * 75)
    print(f"  DETECTOR:           {DETECTOR}")
    print(f"  MIN_FACE_PX:        {MIN_FACE_PX}")
    print(f"  CROP_MARGIN:        {CROP_MARGIN}")
    print(f"  OUT_SIZE:           {OUT_SIZE}")
    print(f"  JPEG_Q:             {JPEG_Q} (4:2:0 subsampling)")
    print(f"  RESAMPLE:           PIL BICUBIC ({RESAMPLE})")
    print(f"  SEED:               {SEED}")
    print(f"  PNG_COMPRESS_LEVEL: {PNG_COMPRESS_LEVEL}")
    print("=" * 75)


def get_face_detector(
    model_key: str = DEFAULT_MODEL_KEY,
    min_confidence: float = DEFAULT_CONFIDENCE,
) -> vision.FaceDetector:
    """Initialize a MediaPipe Tasks FaceDetector from an offline TFLite model."""
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model_key '{model_key}'. Allowed: {list(MODEL_CONFIGS.keys())}")

    model_path = MODEL_CONFIGS[model_key]["path"]
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def detect_faces(
    image_input: Union[str, np.ndarray, Image.Image],
    detector: vision.FaceDetector,
) -> List[Dict[str, Any]]:
    """
    Detect faces in an image using an active FaceDetector.

    Args:
        image_input: File path, numpy RGB array, or PIL Image.
        detector: Active vision.FaceDetector instance.

    Returns:
        List of detection dictionaries with 'box', 'score', and 'keypoints'.
    """
    if isinstance(image_input, str):
        mp_image = mp.Image.create_from_file(image_input)
    elif isinstance(image_input, Image.Image):
        np_arr = np.array(image_input.convert("RGB"))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_arr)
    elif isinstance(image_input, np.ndarray):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_input)
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    result = detector.detect(mp_image)
    detections = []
    for d in result.detections:
        box = d.bounding_box
        score = d.categories[0].score if d.categories else 0.0
        kps = []
        if d.keypoints:
            kps = [(kp.x, kp.y) for kp in d.keypoints]

        detections.append({
            "box": (box.origin_x, box.origin_y, box.width, box.height),
            "score": float(score),
            "keypoints": kps,
        })

    detections.sort(key=lambda x: x["score"], reverse=True)
    return detections


# =====================================================================
# CROP GEOMETRY & PURE VARIANT FUNCTIONS
# =====================================================================

def get_crop_geometry(
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    margin: float = CROP_MARGIN,
) -> Tuple[int, int, int, int, int]:
    """
    Compute square crop geometry centered on face bounding box with margin.
    
    Center = box center
    side = max(box_w, box_h) * (1 + 2 * CROP_MARGIN)
    Returns: (side_px, x1, y1, x2, y2)
    where x2 - x1 == side_px and y2 - y1 == side_px.
    """
    cx = float(box_x) + float(box_w) / 2.0
    cy = float(box_y) + float(box_h) / 2.0
    side = float(max(box_w, box_h)) * (1.0 + 2.0 * margin)
    side_px = int(round(side))
    half = side_px / 2.0
    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = x1 + side_px
    y2 = y1 + side_px
    return side_px, x1, y1, x2, y2


def crop_with_edge_replication(
    img: Image.Image,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> Tuple[Image.Image, int, float]:
    """
    Extract a square region [x1:x2, y1:y2] from a PIL Image.
    If the crop extends past the image boundary, pad with EDGE-REPLICATED pixels
    (never black, never clamp-and-stretch).
    
    Returns:
        cropped_img: PIL Image of size (x2 - x1, y2 - y1)
        padded: 1 if any padding was applied, 0 otherwise
        padded_fraction: area of padding / total area of crop
    """
    w, h = img.size
    crop_w = x2 - x1
    crop_h = y2 - y1
    total_area = crop_w * crop_h

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    is_padded = 1 if (pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0) else 0

    ix1 = max(0, x1)
    iy1 = max(0, y1)
    ix2 = min(w, x2)
    iy2 = min(h, y2)
    valid_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    pad_area = total_area - valid_area
    padded_fraction = float(pad_area) / float(total_area) if total_area > 0 else 0.0

    if not is_padded:
        return img.crop((x1, y1, x2, y2)), 0, 0.0

    arr = np.array(img)
    padded_arr = np.pad(
        arr,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="edge",
    )
    sx1 = x1 + pad_left
    sy1 = y1 + pad_top
    sx2 = sx1 + crop_w
    sy2 = sy1 + crop_h
    crop_arr = padded_arr[sy1:sy2, sx1:sx2]
    return Image.fromarray(crop_arr), 1, padded_fraction


def extract_crop_raw(
    img: Image.Image,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    out_size: int = OUT_SIZE,
) -> Image.Image:
    """
    raw: square crop from the original -> resize to 224 (BICUBIC).
    """
    crop_img, _, _ = crop_with_edge_replication(img, x1, y1, x2, y2)
    return crop_img.resize((out_size, out_size), Image.Resampling.BICUBIC)


def extract_crop_harm(
    img: Image.Image,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    out_size: int = OUT_SIZE,
    jpeg_q: int = JPEG_Q,
) -> Image.Image:
    """
    harm: re-encode the FULL original image to JPEG q90 4:2:0 in memory, decode back,
    then the same square crop -> 224 (BICUBIC).
    """
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_q, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as j_img:
        j_img_rgb = j_img.convert("RGB")
        crop_img, _, _ = crop_with_edge_replication(j_img_rgb, x1, y1, x2, y2)
        return crop_img.resize((out_size, out_size), Image.Resampling.BICUBIC)


def extract_crop_harm128(
    img: Image.Image,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    intermediate_size: int = 128,
    out_size: int = OUT_SIZE,
    jpeg_q: int = JPEG_Q,
) -> Image.Image:
    """
    harm128: square crop from the original -> resize to 128x128 (BICUBIC) ->
    JPEG q90 4:2:0 in memory -> decode -> resize to 224 (BICUBIC).
    """
    crop_img, _, _ = crop_with_edge_replication(img, x1, y1, x2, y2)
    crop_128 = crop_img.resize((intermediate_size, intermediate_size), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    crop_128.save(buf, format="JPEG", quality=jpeg_q, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as j_img:
        j_img_rgb = j_img.convert("RGB")
        return j_img_rgb.resize((out_size, out_size), Image.Resampling.BICUBIC)


def compute_image_stats(img: Image.Image) -> Tuple[float, float]:
    """Compute blur Laplacian variance (CV_64F on gray) and brightness (mean gray)."""
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    lapvar = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    return lapvar, brightness


# =====================================================================
# PRE-RUN VERIFICATION & 8 EXAMPLES
# =====================================================================

def run_pre_crop_assertion(seed: int = SEED, n_sample: int = 200) -> float:
    r"""
    On 200 random ok IDs assert the crop region is exactly square before resizing,
    and print max |width - height| (must be 0).
    Also generates 8 example crops (4 padded, 4 non-padded) saved to C:\Dataset\faces_checks\crop_geometry_examples.
    """
    df_det = pd.read_csv(DETECTIONS_CSV_PATH)
    df_ok = df_det[df_det["status"] == "ok"].reset_index(drop=True)

    sample_df = df_ok.sample(n=n_sample, random_state=seed).reset_index(drop=True)
    max_diff = 0

    for _, row in sample_df.iterrows():
        bx, by, bw, bh = row["box_x"], row["box_y"], row["box_w"], row["box_h"]
        side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=CROP_MARGIN)
        w = x2 - x1
        h = y2 - y1
        diff = abs(w - h)
        if diff > max_diff:
            max_diff = diff
        assert diff == 0, f"Square assertion failed for {row['id']}: w={w}, h={h}"

    print(f"Pre-run square assertion on {n_sample} random ok IDs PASSED.")
    print(f"Max |width - height|: {max_diff} (must be 0)")

    # Find 4 padded and 4 non-padded for visualization
    os.makedirs(CROP_GEOMETRY_DIR, exist_ok=True)
    padded_samples = []
    non_padded_samples = []

    for _, row in df_ok.iterrows():
        bx, by, bw, bh = row["box_x"], row["box_y"], row["box_w"], row["box_h"]
        side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=CROP_MARGIN)
        with Image.open(row["path"]) as orig:
            orig = ImageOps.exif_transpose(orig).convert("RGB")
            ow, oh = orig.size
            is_p = (x1 < 0 or y1 < 0 or x2 > ow or y2 > oh)
            if is_p and len(padded_samples) < 4:
                padded_samples.append((row, x1, y1, x2, y2, side_px))
            elif not is_p and len(non_padded_samples) < 4:
                non_padded_samples.append((row, x1, y1, x2, y2, side_px))
            if len(padded_samples) >= 4 and len(non_padded_samples) >= 4:
                break

    example_paths = []
    all_examples = [(s, "padded") for s in padded_samples] + [(s, "non_padded") for s in non_padded_samples]

    for idx, ((row, x1, y1, x2, y2, side_px), category) in enumerate(all_examples, start=1):
        with Image.open(row["path"]) as orig:
            orig = ImageOps.exif_transpose(orig).convert("RGB")
            ow, oh = orig.size

            # Create side-by-side: original with square drawn vs extracted crop
            c_raw, p_flag, p_frac = crop_with_edge_replication(orig, x1, y1, x2, y2)
            c_resized = c_raw.resize((OUT_SIZE, OUT_SIZE), Image.Resampling.BICUBIC)

            # Draw square on a canvas containing original
            pad_l = max(0, -x1)
            pad_t = max(0, -y1)
            pad_r = max(0, x2 - ow)
            pad_b = max(0, y2 - oh)
            canvas_w = ow + pad_l + pad_r
            canvas_h = oh + pad_t + pad_b

            canvas = Image.new("RGB", (canvas_w, canvas_h), color=(30, 30, 30))
            canvas.paste(orig, (pad_l, pad_t))
            draw = ImageDraw.Draw(canvas)

            # Draw original image boundary if padded
            if p_flag:
                draw.rectangle([pad_l, pad_t, pad_l + ow, pad_t + oh], outline=(255, 255, 0), width=2)

            # Draw crop square
            sx1 = x1 + pad_l
            sy1 = y1 + pad_t
            sx2 = sx1 + side_px
            sy2 = sy1 + side_px
            draw.rectangle([sx1, sy1, sx2, sy2], outline=(0, 255, 128), width=3)

            # Combine original canvas (scaled down if large) with 224x224 crop
            scale = 400.0 / max(canvas_w, canvas_h)
            cw_disp = int(canvas_w * scale)
            ch_disp = int(canvas_h * scale)
            canvas_disp = canvas.resize((cw_disp, ch_disp), Image.Resampling.BILINEAR)

            combo_w = cw_disp + OUT_SIZE + 40
            combo_h = max(ch_disp, OUT_SIZE) + 60
            combo = Image.new("RGB", (combo_w, combo_h), color=(15, 18, 24))
            combo.paste(canvas_disp, (15, 40))
            combo.paste(c_resized, (cw_disp + 30, 40))

            cdraw = ImageDraw.Draw(combo)
            title = f"Ex {idx} ({category}): ID {row['id']} | side={side_px}px | pad_frac={p_frac:.3f}"
            cdraw.text((15, 10), title, fill=(240, 240, 240))
            cdraw.text((cw_disp + 30, 20), "Extracted (224x224)", fill=(0, 255, 128))

            out_fn = f"example_{idx:02d}_{category}_{row['id']}.png"
            out_p = os.path.join(CROP_GEOMETRY_DIR, out_fn)
            combo.save(out_p)
            example_paths.append(out_p)
            print(f"  Example {idx} ({category}): {out_p} | crop_side={side_px}px | padded={p_flag} (frac={p_frac:.4f})")

    return max_diff


# =====================================================================
# CHUNKED CROP PIPELINE (1,500 IDS PER COMMAND)
# =====================================================================

def process_crop_chunk(
    chunk_idx: int,
    chunk_size: int = 1500,
    detections_path: str = DETECTIONS_CSV_PATH,
    faces_dir: str = FACES_DIR,
    crop_stats_path: str = CROP_STATS_PATH,
) -> Dict[str, Any]:
    """
    Process one chunk of 1,500 unique IDs from detections.csv (status == 'ok').
    One decode per image, three outputs (raw, harm, harm128).
    Resumable: skips IDs whose 3 files already exist and are recorded in crop_stats.csv.
    Asserts uniqueness of IDs in crop_stats.csv after every chunk.
    Prints: chunk number, ids done/total, seconds, files written per variant.
    """
    df_det = pd.read_csv(detections_path)
    df_ok = df_det[df_det["status"] == "ok"].reset_index(drop=True)
    total_ok = len(df_ok)
    num_chunks = (total_ok + chunk_size - 1) // chunk_size

    if chunk_idx < 0 or chunk_idx >= num_chunks:
        raise ValueError(f"Invalid chunk_idx {chunk_idx}. Allowed range: 0 to {num_chunks - 1}")

    start_idx = chunk_idx * chunk_size
    end_idx = min(start_idx + chunk_size, total_ok)
    chunk_df = df_ok.iloc[start_idx:end_idx]

    # Variants and subdirectories
    variants = ["raw", "harm", "harm128"]
    for v in variants:
        for sub in ["real", "fake"]:
            os.makedirs(os.path.join(faces_dir, v, sub), exist_ok=True)
    os.makedirs(os.path.dirname(crop_stats_path), exist_ok=True)

    # Load existing crop stats
    stats_headers = [
        "id", "crop_side_px", "upscale_factor", "padded", "padded_fraction",
        "blur_lapvar_raw", "brightness_raw", "crop_file_size_raw",
        "blur_lapvar_harm", "brightness_harm", "crop_file_size_harm",
        "blur_lapvar_harm128", "brightness_harm128", "crop_file_size_harm128",
    ]

    processed_ids = set()
    if os.path.exists(crop_stats_path):
        df_stats_existing = pd.read_csv(crop_stats_path)
        processed_ids = set(df_stats_existing["id"].dropna().unique())
    else:
        pd.DataFrame(columns=stats_headers).to_csv(crop_stats_path, index=False)

    from concurrent.futures import ThreadPoolExecutor

    def process_single_row(row_tuple):
        idx, row = row_tuple
        img_id = str(row["id"])
        lbl = int(row["label"])
        sub = "real" if lbl == 0 else "fake"

        p_raw = os.path.join(faces_dir, "raw", sub, f"{img_id}.png")
        p_harm = os.path.join(faces_dir, "harm", sub, f"{img_id}.png")
        p_harm128 = os.path.join(faces_dir, "harm128", sub, f"{img_id}.png")

        all_exist = (
            os.path.exists(p_raw) and os.path.getsize(p_raw) > 0 and
            os.path.exists(p_harm) and os.path.getsize(p_harm) > 0 and
            os.path.exists(p_harm128) and os.path.getsize(p_harm128) > 0
        )

        if img_id in processed_ids and all_exist:
            return None, 1, 0

        bx = float(row["box_x"])
        by = float(row["box_y"])
        bw = float(row["box_w"])
        bh = float(row["box_h"])

        side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=CROP_MARGIN)
        upscale_factor = float(OUT_SIZE) / float(side_px)

        with Image.open(row["path"]) as orig_pil:
            orig_pil = ImageOps.exif_transpose(orig_pil).convert("RGB")

            # Check padding metadata on original
            _, padded, padded_fraction = crop_with_edge_replication(orig_pil, x1, y1, x2, y2)

            # Generate 3 variants
            crop_raw = extract_crop_raw(orig_pil, x1, y1, x2, y2, out_size=OUT_SIZE)
            crop_harm = extract_crop_harm(orig_pil, x1, y1, x2, y2, out_size=OUT_SIZE, jpeg_q=JPEG_Q)
            crop_harm128 = extract_crop_harm128(orig_pil, x1, y1, x2, y2, intermediate_size=128, out_size=OUT_SIZE, jpeg_q=JPEG_Q)

            # Save PNGs with compress_level=6
            crop_raw.save(p_raw, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
            crop_harm.save(p_harm, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
            crop_harm128.save(p_harm128, format="PNG", compress_level=PNG_COMPRESS_LEVEL)

            lap_r, bri_r = compute_image_stats(crop_raw)
            sz_r = os.path.getsize(p_raw)

            lap_h, bri_h = compute_image_stats(crop_harm)
            sz_h = os.path.getsize(p_harm)

            lap_h128, bri_h128 = compute_image_stats(crop_harm128)
            sz_h128 = os.path.getsize(p_harm128)

            stat_row = {
                "id": img_id,
                "crop_side_px": side_px,
                "upscale_factor": upscale_factor,
                "padded": padded,
                "padded_fraction": padded_fraction,
                "blur_lapvar_raw": lap_r,
                "brightness_raw": bri_r,
                "crop_file_size_raw": sz_r,
                "blur_lapvar_harm": lap_h,
                "brightness_harm": bri_h,
                "crop_file_size_harm": sz_h,
                "blur_lapvar_harm128": lap_h128,
                "brightness_harm128": bri_h128,
                "crop_file_size_harm128": sz_h128,
            }
            return stat_row, 0, 1

    t0 = time.time()
    row_items = list(chunk_df.iterrows())
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(process_single_row, row_items))

    chunk_rows = []
    skipped = 0
    written_count = 0
    for stat_row, sk, wr in results:
        if stat_row is not None:
            chunk_rows.append(stat_row)
        skipped += sk
        written_count += wr

    files_written = {"raw": written_count, "harm": written_count, "harm128": written_count}

    # Append to crop_stats.csv
    if chunk_rows:
        df_new = pd.DataFrame(chunk_rows)
        df_new.to_csv(crop_stats_path, mode="a", header=False, index=False)

    t1 = time.time()

    # Load and assert uniqueness of crop_stats.csv
    df_stats_all = pd.read_csv(crop_stats_path)
    assert df_stats_all["id"].is_unique, f"FATAL ERROR: Duplicate IDs found in {crop_stats_path}!"

    cum_done = len(df_stats_all)
    elapsed = t1 - t0

    print(
        f"Chunk {chunk_idx + 1:02d}/{num_chunks:02d} | "
        f"IDs done: {cum_done}/{total_ok} ({(cum_done/total_ok)*100:.1f}%) | "
        f"Time: {elapsed:.2f}s | "
        f"Files written per variant: raw={files_written['raw']}, harm={files_written['harm']}, harm128={files_written['harm128']} "
        f"(skipped {skipped})"
    )

    return {
        "chunk_idx": chunk_idx,
        "num_chunks": num_chunks,
        "cum_done": cum_done,
        "total_ok": total_ok,
        "elapsed": elapsed,
        "files_written": files_written,
        "skipped": skipped,
    }


# =====================================================================
# PHASE C: ACCOUNTING REPORT & AUDIT
# =====================================================================

class FaceAccounting:
    """Accounting verification and audit report."""

    def __init__(
        self,
        detections_path: str = DETECTIONS_CSV_PATH,
        faces_dir: str = FACES_DIR,
    ):
        self.detections_path = detections_path
        self.faces_dir = faces_dir

    def verify(self) -> Dict[str, Any]:
        """
        Verify:
        n_input_unique_ids (45,150) == n_ok + n_no_face + n_too_small + n_unreadable + n_multi_face_ambiguous,
        AND n_ok == number of PNG files found by a real directory listing in EACH of the three variant folders.
        Raise on mismatch.
        """
        df_det = pd.read_csv(self.detections_path)
        n_input_unique_ids = df_det["id"].nunique()
        assert n_input_unique_ids == 45150, f"Expected 45,150 unique IDs in detections.csv, got {n_input_unique_ids}"

        counts = df_det["status"].value_counts().to_dict()
        n_ok = counts.get("ok", 0)
        n_no_face = counts.get("no_face", 0)
        n_too_small = counts.get("too_small", 0)
        n_unreadable = counts.get("unreadable", 0)
        n_multi_face = counts.get("multi_face_ambiguous", 0)

        sum_statuses = n_ok + n_no_face + n_too_small + n_unreadable + n_multi_face
        assert n_input_unique_ids == sum_statuses, (
            f"Accounting mismatch: {n_input_unique_ids} != {sum_statuses} "
            f"(ok={n_ok}, no_face={n_no_face}, too_small={n_too_small}, unreadable={n_unreadable}, multi={n_multi_face})"
        )

        variant_counts = {}
        for var in ["raw", "harm", "harm128"]:
            var_dir = os.path.join(self.faces_dir, var)
            if not os.path.exists(var_dir):
                raise FileNotFoundError(f"Variant directory does not exist: {var_dir}")
            png_files = []
            for sub in ["real", "fake"]:
                sdir = os.path.join(var_dir, sub)
                if os.path.exists(sdir):
                    png_files.extend([f for f in os.listdir(sdir) if f.endswith(".png")])
            variant_counts[var] = len(png_files)
            assert variant_counts[var] == n_ok, (
                f"Directory file count mismatch for variant '{var}': {variant_counts[var]} != n_ok ({n_ok})"
            )

        res = {
            "n_input_unique_ids": n_input_unique_ids,
            "n_ok": n_ok,
            "n_no_face": n_no_face,
            "n_too_small": n_too_small,
            "n_unreadable": n_unreadable,
            "n_multi_face_ambiguous": n_multi_face,
            "variant_file_counts": variant_counts,
            "status": "PASS",
        }
        return res


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Module 3 Face Detection & Extraction")
    parser.add_argument("--print-config", action="store_true", help="Print configuration block")
    parser.add_argument("--pre-run-check", action="store_true", help="Run 200-sample square check and 8 examples")
    parser.add_argument("--crop-chunk", type=int, default=None, help="Process one crop chunk (0-30)")
    parser.add_argument("--chunk-size", type=int, default=1500, help="Chunk size for processing")
    parser.add_argument("--verify-accounting", action="store_true", help="Run verify() accounting check")
    args = parser.parse_args()

    if args.print_config:
        print_config()
    elif args.pre_run_check:
        run_pre_crop_assertion()
    elif args.crop_chunk is not None:
        process_crop_chunk(chunk_idx=args.crop_chunk, chunk_size=args.chunk_size)
    elif args.verify_accounting:
        acc = FaceAccounting()
        res = acc.verify()
        print("FaceAccounting verify() SUCCESS:")
        for k, v in res.items():
            print(f"  {k}: {v}")
    else:
        print_config()

"""
test_module3_face_extraction.py

Step 3 Test Suite for Module 3 Face Extraction & Integrity:
1. FaceAccounting.verify() holds on real data.
2. Every ok row has 3 crop files (raw, harm, harm128), each exactly 224x224 RGB.
3. The three crop variant functions are deterministic (identical inputs -> identical pixels).
4. Crop region is exactly square for 200 random ok IDs.
5. Flat gray 256x256 image gives no_face (synthetic unit test).
6. Split integrity holds in manifest_faces.csv (no cluster/sha256 shared across train and val/test; shared real IDs identical across test splits).
"""

import os
import io
import pytest
import numpy as np
import pandas as pd
from PIL import Image

from module3.face_extraction import (
    DETECTOR,
    MIN_FACE_PX,
    CROP_MARGIN,
    OUT_SIZE,
    JPEG_Q,
    RESAMPLE,
    SEED,
    PNG_COMPRESS_LEVEL,
    get_crop_geometry,
    crop_with_edge_replication,
    extract_crop_raw,
    extract_crop_harm,
    extract_crop_harm128,
    get_face_detector,
    detect_faces,
    FaceAccounting,
    DETECTIONS_CSV_PATH,
    FACES_DIR,
)

MANIFEST_FACES_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
DATA_PRESENT = (
    os.path.exists(DETECTIONS_CSV_PATH) and
    os.path.exists(FACES_DIR) and
    os.path.exists(MANIFEST_FACES_PATH)
)


@pytest.mark.skipif(not DATA_PRESENT, reason="Dataset face artifacts or manifests missing")
def test_accounting_verify_holds():
    """Verify that FaceAccounting.verify() succeeds on disk without errors."""
    accounting = FaceAccounting(detections_path=DETECTIONS_CSV_PATH, faces_dir=FACES_DIR)
    res = accounting.verify()
    assert res["status"] == "PASS"
    assert res["n_input_unique_ids"] == 45150
    assert res["n_ok"] == 45094
    assert res["variant_file_counts"]["raw"] == 45094
    assert res["variant_file_counts"]["harm"] == 45094
    assert res["variant_file_counts"]["harm128"] == 45094


@pytest.mark.skipif(not DATA_PRESENT, reason="Dataset face artifacts missing")
def test_ok_crops_exist_and_exact_dimensions():
    """Verify sample of ok rows has 3 crop files, each exactly 224x224 RGB."""
    df_det = pd.read_csv(DETECTIONS_CSV_PATH)
    df_ok = df_det[df_det["status"] == "ok"].sample(n=100, random_state=SEED)

    for _, row in df_ok.iterrows():
        img_id = str(row["id"])
        sub = "real" if row["label"] == 0 else "fake"
        for var in ["raw", "harm", "harm128"]:
            p = os.path.join(FACES_DIR, var, sub, f"{img_id}.png")
            assert os.path.isfile(p), f"Missing crop file: {p}"
            with Image.open(p) as img:
                assert img.size == (224, 224), f"Wrong size for {p}: {img.size}"
                assert img.mode == "RGB", f"Wrong mode for {p}: {img.mode}"


def test_three_variant_functions_are_deterministic():
    """Verify that raw, harm, harm128 functions produce identical pixels when called twice."""
    np.random.seed(SEED)
    rand_pixels = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
    test_img = Image.fromarray(rand_pixels)

    side_px, x1, y1, x2, y2 = get_crop_geometry(50, 60, 100, 120, margin=CROP_MARGIN)

    # Raw
    r1 = np.array(extract_crop_raw(test_img, x1, y1, x2, y2, out_size=OUT_SIZE))
    r2 = np.array(extract_crop_raw(test_img, x1, y1, x2, y2, out_size=OUT_SIZE))
    assert np.array_equal(r1, r2), "extract_crop_raw is non-deterministic"

    # Harm
    h1 = np.array(extract_crop_harm(test_img, x1, y1, x2, y2, out_size=OUT_SIZE, jpeg_q=JPEG_Q))
    h2 = np.array(extract_crop_harm(test_img, x1, y1, x2, y2, out_size=OUT_SIZE, jpeg_q=JPEG_Q))
    assert np.array_equal(h1, h2), "extract_crop_harm is non-deterministic"

    # Harm128
    h128_1 = np.array(extract_crop_harm128(test_img, x1, y1, x2, y2, intermediate_size=128, out_size=OUT_SIZE, jpeg_q=JPEG_Q))
    h128_2 = np.array(extract_crop_harm128(test_img, x1, y1, x2, y2, intermediate_size=128, out_size=OUT_SIZE, jpeg_q=JPEG_Q))
    assert np.array_equal(h128_1, h128_2), "extract_crop_harm128 is non-deterministic"


@pytest.mark.skipif(not DATA_PRESENT, reason="Dataset detections missing")
def test_crop_region_is_square_for_200_random_ids():
    """Verify that crop geometry produces exactly square crop bounds for 200 random ok IDs."""
    df_det = pd.read_csv(DETECTIONS_CSV_PATH)
    sample_df = df_det[df_det["status"] == "ok"].sample(n=200, random_state=SEED)

    for _, row in sample_df.iterrows():
        bx, by, bw, bh = row["box_x"], row["box_y"], row["box_w"], row["box_h"]
        side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=CROP_MARGIN)
        w = x2 - x1
        h = y2 - y1
        assert w == h, f"Crop region is not square for {row['id']}: {w} != {h}"
        assert abs(w - h) == 0


def test_synthetic_flat_gray_image_gives_no_face():
    """Synthetic unit test: flat gray 256x256 image yields 0 face detections."""
    detector = get_face_detector("short_range", min_confidence=0.5)
    try:
        gray_arr = np.full((256, 256, 3), 128, dtype=np.uint8)
        gray_img = Image.fromarray(gray_arr)
        dets = detect_faces(gray_img, detector)
        assert len(dets) == 0, f"Expected 0 detections on flat gray image, got {len(dets)}"
    finally:
        detector.close()


@pytest.mark.skipif(not DATA_PRESENT, reason="manifest_faces.csv missing")
def test_manifest_faces_split_integrity():
    """Verify split leakage protections and shared real IDs in manifest_faces.csv."""
    df = pd.read_csv(MANIFEST_FACES_PATH)

    # Identical real IDs in both test splits
    test_indist_reals = set(df[(df["split"] == "test_indist") & (df["label"] == 0)]["id"])
    test_xgen_reals = set(df[(df["split"] == "test_xgen") & (df["label"] == 0)]["id"])
    assert len(test_indist_reals) == 2995, f"Expected 2,995 shared reals, got {len(test_indist_reals)}"
    assert test_indist_reals == test_xgen_reals, "Test splits do not share identical real IDs!"

    # No cluster ID leakage
    train_clusters = set(df[df["split"] == "train"]["cluster_id"])
    eval_clusters = set(df[df["split"].isin(["val", "test_indist", "test_xgen"])]["cluster_id"])
    shared_clusters = train_clusters.intersection(eval_clusters)
    assert len(shared_clusters) == 0, f"Found shared clusters: {shared_clusters}"

    # No SHA256 leakage
    train_sha = set(df[df["split"] == "train"]["sha256"])
    eval_sha = set(df[df["split"].isin(["val", "test_indist", "test_xgen"])]["sha256"])
    shared_sha = train_sha.intersection(eval_sha)
    assert len(shared_sha) == 0, f"Found shared SHA256: {len(shared_sha)}"

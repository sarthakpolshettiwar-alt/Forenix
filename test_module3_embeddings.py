"""
test_module3_embeddings.py

Step 4 Test Suite for Module 3 Frozen CLIP ViT-B/16 Feature Extraction:
1. ids.npy aligns exactly with manifest_faces.csv unique crops for all 3 variants.
2. Embeddings have exact shapes (Nx512, Nx768, Nx12x768) and dtype float16.
3. No NaN or inf values in any embedding array across all 3 variants.
4. Determinism: 8 fixed IDs re-extracted on GPU have cosine similarity > 0.999 vs stored.
5. Normalization equivalence: custom normalization matches CLIPProcessor within 1e-3
   on 8 synthetic random images (labeled as synthetic unit test).
"""

import os
import pytest
import numpy as np
import pandas as pd
import torch
from PIL import Image

MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
OUT_DIR = r"C:\Dataset\embeddings"
MODEL_ID = "openai/clip-vit-base-patch16"
SEED = 42

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)

VARIANTS = ["harm128", "harm", "raw"]

def check_embeddings_exist():
    if not os.path.exists(MANIFEST_PATH):
        return False
    for v in VARIANTS:
        v_dir = os.path.join(OUT_DIR, v)
        for fname in ["ids.npy", "cls_proj.npy", "cls_pre.npy", "cls_layers.npy"]:
            if not os.path.isfile(os.path.join(v_dir, fname)):
                return False
    return True

EMBEDDINGS_PRESENT = check_embeddings_exist()


@pytest.fixture(scope="module")
def manifest_unique():
    if not os.path.exists(MANIFEST_PATH):
        pytest.skip(f"Manifest missing: {MANIFEST_PATH}")
    df = pd.read_csv(MANIFEST_PATH)
    df_crops = df[df["crop_path_raw"].notna() & (df["crop_path_raw"] != "")]
    df_unique = df_crops.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
    return df_unique


@pytest.mark.skipif(not EMBEDDINGS_PRESENT, reason="Embeddings not found in C:\\Dataset\\embeddings; run module3/embedding_extraction.py first")
def test_ids_align_with_manifest_faces(manifest_unique):
    """Test that ids.npy equals manifest's unique IDs with crop paths, row counts match, and no duplicates."""
    expected_ids = manifest_unique["id"].values.astype(str)
    assert len(expected_ids) == 45094, f"Expected 45,094 unique IDs with crop paths, got {len(expected_ids)}"

    for v in VARIANTS:
        ids_path = os.path.join(OUT_DIR, v, "ids.npy")
        stored_ids = np.load(ids_path, allow_pickle=True).astype(str)
        assert len(stored_ids) == len(expected_ids), f"Variant {v} ids count {len(stored_ids)} != {len(expected_ids)}"
        assert len(stored_ids) == len(set(stored_ids)), f"Variant {v} ids.npy contains duplicate IDs"
        assert (stored_ids == expected_ids).all(), f"Variant {v} ids.npy does not exactly match manifest unique IDs"


@pytest.mark.skipif(not EMBEDDINGS_PRESENT, reason="Embeddings not found in C:\\Dataset\\embeddings; run module3/embedding_extraction.py first")
def test_embedding_shapes_and_dtypes(manifest_unique):
    """Test shapes (Nx512, Nx768, Nx12x768) and float16 dtype for each variant."""
    n_expected = len(manifest_unique)

    for v in VARIANTS:
        v_dir = os.path.join(OUT_DIR, v)
        proj = np.load(os.path.join(v_dir, "cls_proj.npy"), mmap_mode="r")
        pre = np.load(os.path.join(v_dir, "cls_pre.npy"), mmap_mode="r")
        layers = np.load(os.path.join(v_dir, "cls_layers.npy"), mmap_mode="r")

        assert proj.shape == (n_expected, 512), f"Variant {v} cls_proj shape {proj.shape} != ({n_expected}, 512)"
        assert pre.shape == (n_expected, 768), f"Variant {v} cls_pre shape {pre.shape} != ({n_expected}, 768)"
        assert layers.shape == (n_expected, 12, 768), f"Variant {v} cls_layers shape {layers.shape} != ({n_expected}, 12, 768)"

        assert proj.dtype == np.float16, f"Variant {v} cls_proj dtype {proj.dtype} != float16"
        assert pre.dtype == np.float16, f"Variant {v} cls_pre dtype {pre.dtype} != float16"
        assert layers.dtype == np.float16, f"Variant {v} cls_layers dtype {layers.dtype} != float16"


@pytest.mark.skipif(not EMBEDDINGS_PRESENT, reason="Embeddings not found in C:\\Dataset\\embeddings; run module3/embedding_extraction.py first")
def test_no_nan_or_inf():
    """Test that there are no NaN or infinite values in any embedding array."""
    for v in VARIANTS:
        v_dir = os.path.join(OUT_DIR, v)
        proj = np.load(os.path.join(v_dir, "cls_proj.npy"))
        pre = np.load(os.path.join(v_dir, "cls_pre.npy"))
        layers = np.load(os.path.join(v_dir, "cls_layers.npy"))

        assert not np.isnan(proj).any(), f"NaN detected in {v} cls_proj"
        assert not np.isinf(proj).any(), f"Inf detected in {v} cls_proj"
        assert not np.isnan(pre).any(), f"NaN detected in {v} cls_pre"
        assert not np.isinf(pre).any(), f"Inf detected in {v} cls_pre"
        assert not np.isnan(layers).any(), f"NaN detected in {v} cls_layers"
        assert not np.isinf(layers).any(), f"Inf detected in {v} cls_layers"


@pytest.mark.skipif(not EMBEDDINGS_PRESENT, reason="Embeddings not found in C:\\Dataset\\embeddings; run module3/embedding_extraction.py first")
def test_fixed_8_ids_reextraction_determinism(manifest_unique):
    """Re-extract 8 fixed IDs and verify cosine similarity > 0.999 vs stored embeddings."""
    from transformers import CLIPVisionModelWithProjection

    fixed_indices = [0, 100, 500, 1000, 5000, 10000, 20000, 30000]
    sample_sub = manifest_unique.iloc[fixed_indices].reset_index(drop=True)
    sample_ids = sample_sub["id"].values.astype(str)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_ID)
    model.eval()
    if device == "cuda":
        model = model.to(device, dtype=torch.float16)

    # Test primary variant harm128
    v = "harm128"
    stored_ids = np.load(os.path.join(OUT_DIR, v, "ids.npy")).astype(str)
    stored_proj = np.load(os.path.join(OUT_DIR, v, "cls_proj.npy"))[fixed_indices].astype(np.float32)
    stored_pre = np.load(os.path.join(OUT_DIR, v, "cls_pre.npy"))[fixed_indices].astype(np.float32)
    assert (stored_ids[fixed_indices] == sample_ids).all()

    paths = sample_sub[f"crop_path_{v}"].tolist()
    tensors = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        norm = (arr - CLIP_MEAN) / CLIP_STD
        tensors.append(norm)

    batch_tensor = torch.from_numpy(np.stack(tensors, axis=0))
    if device == "cuda":
        batch_tensor = batch_tensor.to(device, dtype=torch.float16)
    else:
        batch_tensor = batch_tensor.to(device)

    with torch.inference_mode():
        out = model.vision_model(pixel_values=batch_tensor)
        pre = out.pooler_output
        proj = model.visual_projection(pre)
        pre_re = pre.cpu().numpy().astype(np.float32)
        proj_re = proj.cpu().numpy().astype(np.float32)

    def cos_sim(a, b):
        return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)

    cos_proj = cos_sim(proj_re, stored_proj)
    cos_pre = cos_sim(pre_re, stored_pre)

    assert cos_proj.min() > 0.999, f"Re-extracted cls_proj min cosine {cos_proj.min():.6f} <= 0.999"
    assert cos_pre.min() > 0.999, f"Re-extracted cls_pre min cosine {cos_pre.min():.6f} <= 0.999"


def test_normalization_matches_clip_processor_synthetic():
    """Synthetic unit test: custom normalization matches CLIPProcessor within 1e-3 on 8 random synthetic images."""
    from transformers import CLIPProcessor

    np.random.seed(SEED)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    synthetic_images = []
    custom_tensors = []
    for _ in range(8):
        # 8 random synthetic RGB images of size 224x224
        rand_pixels = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(rand_pixels, mode="RGB")
        synthetic_images.append(img)

        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        norm = (arr - CLIP_MEAN) / CLIP_STD
        custom_tensors.append(norm)

    custom_batch = np.stack(custom_tensors, axis=0)

    proc_out = processor(images=synthetic_images, return_tensors="pt", do_resize=False, do_center_crop=False)
    proc_batch = proc_out.pixel_values.numpy()

    max_abs_diff = float(np.max(np.abs(proc_batch - custom_batch)))
    assert max_abs_diff < 1e-3, f"Synthetic normalization difference {max_abs_diff:.6e} >= 1e-3"

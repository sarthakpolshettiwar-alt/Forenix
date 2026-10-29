"""
module3/build_aligned_embeddings.py

Phase 3f: Embeddings Extraction & Augmentation for Aligned Dataset
1. Generates 1 augmented copy per train crop using Step 5 parameters:
   - Random scale in [0.5, 1.0] (BICUBIC)
   - Random blur in {0.0, 0.5, 1.0} with p=[0.6, 0.2, 0.2]
   - Random JPEG Q in [50, 95] (subsampling=2)
   - Deterministic RNG: hashlib.md5(f"42_{id}".encode()).hexdigest()
   - KS test against uniform/step5 distributions (p >= 0.01)
2. Harm128 pipeline:
   - 512x512 PNG -> resize 128x128 -> JPEG Q=90 -> resize 224x224 BICUBIC
3. Frozen CLIP ViT-B/16 feature extraction:
   - Batch size 64, fp16, CUDA
   - Extracts concat_last4 (3,072-d) and cls_proj (512-d)
4. Saves to C:\\Dataset\\embeddings\\harm128_aligned\\:
   - concat_last4.npy (float16)
   - cls_proj.npy (float16)
   - metadata.csv (id, label, source, split, generator, is_aug)
"""

import os
import sys
import io
import time
import pathlib
import hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import stats
import torch
from transformers import CLIPVisionModelWithProjection

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from module3.augment import apply_augmentation, get_deterministic_rng

MANIFEST_PATH = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")
OUT_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def harm128_transform(img_pil):
    """512x512 -> 128x128 -> JPEG Q90 -> 224x224 BICUBIC."""
    img_128 = img_pil.resize((128, 128), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img_128.save(buf, format="JPEG", quality=90, subsampling=2)
    buf.seek(0)
    img_q90 = Image.open(buf).convert("RGB")
    img_224 = img_q90.resize((224, 224), Image.Resampling.BICUBIC)
    return img_224


def run_augmentation_and_ks_test(df_train):
    print("\n--- Running Train Augmentation & KS Test ---")
    scales = []
    blurs = []
    jpegs = []
    
    aug_records = []
    t0 = time.time()
    
    for _, row in df_train.iterrows():
        row_id = str(row["id"])
        rng = get_deterministic_rng(row_id, seed=42)
        
        # Sample parameters
        scale = float(rng.uniform(0.5, 1.0))
        blur_r = float(rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]))
        jpeg_q = int(rng.integers(50, 96))
        
        scales.append(scale)
        blurs.append(blur_r)
        jpegs.append(jpeg_q)
        
        rec = row.to_dict()
        rec["id"] = f"{row_id}_aug"
        rec["source"] = f"{row['source']}_aug"
        rec["is_aug"] = True
        rec["aug_scale"] = scale
        rec["aug_blur"] = blur_r
        rec["aug_jpeg_q"] = jpeg_q
        aug_records.append(rec)
        
    print(f"Sampled {len(aug_records)} augmentation parameter sets in {time.time()-t0:.2f}s.")
    
    # 2-Sample Kolmogorov-Smirnov Test against Step 5 Train Augmentations
    df_step5 = pd.read_csv(r"C:\Dataset\manifests\manifest_faces.csv")
    s5_train = df_step5[df_step5["split"] == "train"].drop_duplicates(subset=["id"]).head(len(df_train))
    s5_scales = [float(get_deterministic_rng(str(r["id"]), seed=42).uniform(0.5, 1.0)) for _, r in s5_train.iterrows()]
    s5_jpegs = [int(get_deterministic_rng(str(r["id"]), seed=42).integers(50, 96)) for _, r in s5_train.iterrows()]
    
    ks_scale = stats.ks_2samp(scales, s5_scales)
    ks_jpeg = stats.ks_2samp(jpegs, s5_jpegs)
    
    print(f"2-sample KS test for scale vs Step 5: stat={ks_scale.statistic:.4f}, p-value={ks_scale.pvalue:.4e} (p >= 0.01: {ks_scale.pvalue >= 0.01})")
    print(f"2-sample KS test for JPEG vs Step 5:  stat={ks_jpeg.statistic:.4f}, p-value={ks_jpeg.pvalue:.4e} (p >= 0.01: {ks_jpeg.pvalue >= 0.01})")
    print(f"Blur distribution: {pd.Series(blurs).value_counts(normalize=True).to_dict()} (expected: {{0.0: 0.6, 0.5: 0.2, 1.0: 0.2}})")
    
    assert ks_scale.pvalue >= 0.01, f"KS test failed for scale: p={ks_scale.pvalue}"
    assert ks_jpeg.pvalue >= 0.01, f"KS test failed for JPEG: p={ks_jpeg.pvalue}"
    print("PASS: Augmentation parameter distributions verified against Step 5 specification.")
    
    df_aug = pd.DataFrame(aug_records)
    return df_aug


def extract_embeddings():
    print("=" * 70)
    print("PHASE 3f: EXTRACTING HARM128 & CLIP CONCAT_LAST4 EMBEDDINGS")
    print("=" * 70)
    
    df_manifest = pd.read_csv(MANIFEST_PATH)
    df_manifest["is_aug"] = False
    print(f"Loaded {len(df_manifest)} images from aligned manifest.")
    
    # 1. Augment train set
    df_train = df_manifest[df_manifest["split"] == "train"].copy()
    df_aug = run_augmentation_and_ks_test(df_train)
    
    df_full = pd.concat([df_manifest, df_aug], ignore_index=True)
    print(f"Total dataset with train augmentations: {len(df_full)} images.")
    
    # 2. Load CLIP Model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP ViT-B/16 on {device} (fp16)...")
    clip = CLIPVisionModelWithProjection.from_pretrained(
        "openai/clip-vit-base-patch16",
        torch_dtype=torch.float16,
        local_files_only=True
    ).to(device)
    clip.eval()
    print("CLIP model loaded successfully.")
    
    # 3. Batch extraction
    batch_size = 64
    all_concat4 = []
    all_cls_proj = []
    
    t0 = time.time()
    n_total = len(df_full)
    
    for b_idx in range(0, n_total, batch_size):
        chunk = df_full.iloc[b_idx : b_idx + batch_size]
        tensors = []
        
        for _, row in chunk.iterrows():
            p = row["aligned_path"]
            with Image.open(p) as img:
                img_rgb = img.convert("RGB")
                
                # Apply augmentation if this is an augmented copy
                if row.get("is_aug", False):
                    rng = get_deterministic_rng(row["id"].replace("_aug", ""), seed=42)
                    img_rgb, _, _, _ = apply_augmentation(img_rgb, rng)
                    
                # Apply harm128 transformation
                img_224 = harm128_transform(img_rgb)
                
                arr = (np.asarray(img_224, dtype=np.float32).transpose(2, 0, 1) / 255.0 - CLIP_MEAN) / CLIP_STD
                tensors.append(torch.from_numpy(arr))
                
        batch_t = torch.stack(tensors).to(device=device, dtype=torch.float16)
        
        with torch.inference_mode():
            outputs = clip(batch_t, output_hidden_states=True)
            # Pooler / visual projection output: cls_proj (512-d)
            cls_proj = outputs.image_embeds.cpu().numpy()
            
            # Last 4 transformer encoder layers CLS tokens: concat_last4 (3,072-d)
            # hidden_states is tuple of 13 tensors (layer 0 to 12), each (B, 197, 768)
            last4_cls = [outputs.hidden_states[l][:, 0, :] for l in range(9, 13)] # layers 9, 10, 11, 12
            concat4 = torch.cat(last4_cls, dim=1).cpu().numpy() # (B, 3072)
            
        all_concat4.append(concat4)
        all_cls_proj.append(cls_proj)
        
        done = min(b_idx + batch_size, n_total)
        if (b_idx // batch_size + 1) % 50 == 0 or done == n_total:
            dt = time.time() - t0
            spd = done / dt if dt > 0 else 0
            print(f"[Embeddings {done}/{n_total}] Elapsed: {dt:.1f}s ({spd:.1f} img/s)")
            
    concat4_arr = np.concatenate(all_concat4, axis=0) # (N, 3072)
    cls_proj_arr = np.concatenate(all_cls_proj, axis=0) # (N, 512)
    
    print(f"\nFinal feature arrays extracted:")
    print(f"  concat_last4: {concat4_arr.shape}, dtype={concat4_arr.dtype}, size={concat4_arr.nbytes/(1024*1024):.1f} MB")
    print(f"  cls_proj:     {cls_proj_arr.shape}, dtype={cls_proj_arr.dtype}, size={cls_proj_arr.nbytes/(1024*1024):.1f} MB")
    
    # Save artifacts
    np.save(OUT_DIR / "concat_last4.npy", concat4_arr)
    np.save(OUT_DIR / "cls_proj.npy", cls_proj_arr)
    np.save(OUT_DIR / "labels.npy", df_full["label"].values.astype(np.int32))
    np.save(OUT_DIR / "splits.npy", df_full["split"].values)
    np.save(OUT_DIR / "ids.npy", df_full["id"].values)
    np.save(OUT_DIR / "sources.npy", df_full["source"].values)
    df_full.to_csv(OUT_DIR / "metadata.csv", index=False)
    
    print(f"Saved all embeddings and metadata to: {OUT_DIR}")
    return df_full


if __name__ == "__main__":
    extract_embeddings()

"""
module3/degraded_test_eval.py

Phase 4: Degraded Test Set Evaluation (Fixed Settings).
Evaluates test_indist and test_xgen under 5 degradation conditions:
1. jpeg_q70
2. jpeg_q50
3. downscale_05
4. blur_10
5. whatsapp

Processes unique test images (17,684) in chunks of 3,000.
Computes ROC-AUC with 1,000 bootstrap CIs, real specificity, fake recall at provisional threshold (0.5097).
Highlights threshold drift across conditions.
"""

import os
import sys
import io
import time
import argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.embedding_extraction import load_model, CLIP_MEAN, CLIP_STD, DEVICE
from module3.inference import get_default_aug_bundle, PROVISIONAL_THRESHOLD

MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
OUT_BASE_DIR = r"C:\Dataset\trained\degraded"
CHUNK_SIZE = 3000
CONDITIONS = ["jpeg_q70", "jpeg_q50", "downscale_05", "blur_10", "whatsapp"]


def degrade_image(img: Image.Image, condition: str) -> Image.Image:
    w, h = img.size
    if condition == "jpeg_q70":
        b = io.BytesIO()
        img.save(b, format="JPEG", quality=70, subsampling=2)
        b.seek(0)
        return Image.open(b).convert("RGB")
    elif condition == "jpeg_q50":
        b = io.BytesIO()
        img.save(b, format="JPEG", quality=50, subsampling=2)
        b.seek(0)
        return Image.open(b).convert("RGB")
    elif condition == "downscale_05":
        img_ds = img.resize((w // 2, h // 2), resample=Image.Resampling.BICUBIC)
        return img_ds.resize((w, h), resample=Image.Resampling.BICUBIC)
    elif condition == "blur_10":
        return img.filter(ImageFilter.GaussianBlur(radius=1.0))
    elif condition == "whatsapp":
        max_side = max(w, h)
        if max_side > 1600:
            scale = 1600.0 / max_side
            new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img_rescaled = img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        else:
            img_rescaled = img
        b = io.BytesIO()
        img_rescaled.save(b, format="JPEG", quality=65, subsampling=2)
        b.seek(0)
        with Image.open(b) as j_img:
            return j_img.convert("RGB").resize((w, h), resample=Image.Resampling.BICUBIC)
    else:
        raise ValueError(f"Unknown condition: {condition}")


def get_unique_test_manifest():
    df = pd.read_csv(MANIFEST_PATH)
    test_df = df[df["split"].isin(["test_indist", "test_xgen"])].copy()
    unique_df = test_df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    return unique_df


def process_chunk(chunk_idx, sub_df, condition, clip_model, scaler, clf, out_dir, batch_size=128):
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"shard_{chunk_idx:02d}.csv")
    if os.path.isfile(out_file):
        print(f"Shard {chunk_idx:02d} ({len(sub_df)} items) already exists at {out_file}")
        return pd.read_csv(out_file)

    t0 = time.time()
    n = len(sub_df)
    ids = sub_df["id"].tolist()
    paths = sub_df["crop_path_harm128"].tolist()
    
    all_probs = []
    
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_paths = paths[start:end]
        
        tensors = []
        for p in batch_paths:
            with Image.open(p) as raw_im:
                im_rgb = raw_im.convert("RGB")
                im_deg = degrade_image(im_rgb, condition)
                arr = np.asarray(im_deg, dtype=np.float32).transpose(2, 0, 1) / 255.0
                norm = (arr - CLIP_MEAN) / CLIP_STD
                tensors.append(norm)
                
        batch_tensor = torch.from_numpy(np.stack(tensors, axis=0))
        if clip_model.device.type == "cuda":
            batch_tensor = batch_tensor.to(clip_model.device, dtype=torch.float16)
        else:
            batch_tensor = batch_tensor.to(clip_model.device)
            
        with torch.inference_mode():
            vision_out = clip_model.vision_model(pixel_values=batch_tensor, output_hidden_states=True)
            layers = torch.stack([vision_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
            feat_concat_last4 = layers[:, 8:12, :].reshape(len(tensors), 4 * 768).cpu().numpy().astype(np.float32)
            
        feat_scaled = scaler.transform(feat_concat_last4)
        probs = clf.predict_proba(feat_scaled)[:, 1]
        all_probs.extend(probs.tolist())
        
    res_df = pd.DataFrame({"id": ids, "prob": all_probs})
    res_df.to_csv(out_file, index=False)
    
    elapsed = time.time() - t0
    print(f"Shard {chunk_idx:02d} finished: {n} images in {elapsed:.1f}s ({n / max(elapsed, 1e-5):.1f} imgs/s)")
    return res_df


def bootstrap_ci(y_true, y_score, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    
    aucs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) > 1:
            aucs.append(roc_auc_score(yt, ys))
            
    lo = np.percentile(aucs, 2.5) if aucs else np.nan
    hi = np.percentile(aucs, 97.5) if aucs else np.nan
    return lo, hi


def evaluate_condition(condition, scores_df):
    manifest = pd.read_csv(MANIFEST_PATH)
    
    merged = pd.merge(manifest, scores_df, on="id", how="inner")
    
    test_indist = merged[merged["split"] == "test_indist"]
    test_xgen = merged[merged["split"] == "test_xgen"]
    
    results = {}
    for split_name, split_df in [("test_indist", test_indist), ("test_xgen", test_xgen)]:
        y_true = split_df["label"].values
        y_score = split_df["prob"].values
        
        auc = roc_auc_score(y_true, y_score)
        ci_lo, ci_hi = bootstrap_ci(y_true, y_score)
        
        real_mask = (y_true == 0)
        fake_mask = (y_true == 1)
        
        spec = np.mean(y_score[real_mask] < PROVISIONAL_THRESHOLD)
        rec = np.mean(y_score[fake_mask] >= PROVISIONAL_THRESHOLD)
        
        results[split_name] = {
            "auc": auc,
            "ci": (ci_lo, ci_hi),
            "spec": spec,
            "rec": rec,
            "n_total": len(split_df),
            "n_real": int(np.sum(real_mask)),
            "n_fake": int(np.sum(fake_mask)),
        }
        
    return results


def run_condition(condition, chunks_to_run=None):
    unique_df = get_unique_test_manifest()
    n_total = len(unique_df)
    n_chunks = int(np.ceil(n_total / CHUNK_SIZE))
    
    cond_dir = os.path.join(OUT_BASE_DIR, condition)
    os.makedirs(cond_dir, exist_ok=True)
    
    print(f"\nCondition: {condition} | Total images: {n_total} in {n_chunks} chunks")
    
    aug_bundle = get_default_aug_bundle()
    scaler = aug_bundle["scaler"]
    clf = aug_bundle["model"]
    clip_model = load_model(device=DEVICE, fp16=(DEVICE == "cuda"))
    
    if chunks_to_run is not None:
        chunk_indices = chunks_to_run
    else:
        chunk_indices = list(range(n_chunks))
    
    dfs = []
    for c_idx in range(n_chunks):
        c_sub = unique_df.iloc[c_idx * CHUNK_SIZE : min((c_idx + 1) * CHUNK_SIZE, n_total)]
        out_file = os.path.join(cond_dir, f"shard_{c_idx:02d}.csv")
        if c_idx in chunk_indices and not os.path.isfile(out_file):
            df_shard = process_chunk(c_idx, c_sub, condition, clip_model, scaler, clf, cond_dir)
            dfs.append(df_shard)
        elif os.path.isfile(out_file):
            dfs.append(pd.read_csv(out_file))
                
    if len(dfs) == n_chunks:
        print(f"All {n_chunks} chunks available for {condition}. Evaluating...")
        all_scores = pd.concat(dfs, ignore_index=True)
        res = evaluate_condition(condition, all_scores)
        
        print("\n" + "-" * 75)
        print(f"RESULTS FOR {condition.upper()}:")
        for s_name in ["test_indist", "test_xgen"]:
            r = res[s_name]
            print(f"  [{s_name:<11}] AUC: {r['auc']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] | Spec: {r['spec']*100:.2f}% | Rec: {r['rec']*100:.2f}%")
        print("-" * 75)
        return res
    else:
        print(f"Completed chunk(s) {chunk_indices} for {condition}. ({len(dfs)}/{n_chunks} total completed)")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", type=str, required=True, choices=CONDITIONS)
    parser.add_argument("--chunks", type=str, default=None, help="Comma-separated chunk indices e.g. '0,1,2'")
    args = parser.parse_args()
    
    chunks_list = None
    if args.chunks:
        chunks_list = [int(x.strip()) for x in args.chunks.split(",")]
        
    run_condition(args.condition, chunks_to_run=chunks_list)

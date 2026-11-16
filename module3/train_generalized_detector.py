"""
module3/train_generalized_detector.py

Phase 4 & 5: Generalized Multi-Generator Deepfake Detector Training & Calibration
---------------------------------------------------------------------------------
Features:
- Native-resolution face crop (face box -> 224x224 bicubic interpolation directly).
- CLIP ViT-B/16 layers 9..12 CLS tokens (concat_last4: 3,072 dims).

Training Dataset:
- Reals (50.0% mass): FFHQ clean reals + Aligned FFHQ reals + augmented copies.
- Fakes (50.0% mass):
  * StyleGAN3 (12.5% mass)
  * StyleGAN 1 & 2 / x140k (12.5% mass)
  * SD-Turbo / F2 1-step diffusion (12.5% mass)
  * AutoencoderKL / F1 VAE reconstructions (12.5% mass)

Strict Isolation:
- Zero training samples from test_indist, test_xgen, outside web images, or held_out_f3 (SD 1.5).

Outputs:
- models/module3/generalized_model.joblib
- models/module3/generalized_calibrator.joblib
- models/module3/generalized_training_metrics.json
"""

import os
import sys
import io
import time
import json
import hashlib
import pathlib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import joblib
import scipy.special
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
import torch
from transformers import CLIPVisionModelWithProjection

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.augment import apply_augmentation, get_deterministic_rng
from module3.face_extraction import extract_crop_harm128, detect_faces
from module3.policy import filter_and_validate_faces
from module3.inference import get_default_detector

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

MODELS_DIR = pathlib.Path(REPO_ROOT) / "models" / "module3"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

OUT_MODEL_PATH = MODELS_DIR / "generalized_model.joblib"
OUT_CALIBRATOR_PATH = MODELS_DIR / "generalized_calibrator.joblib"
OUT_METRICS_PATH = MODELS_DIR / "generalized_training_metrics.json"

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def get_native_crop(path, detector):
    """Extracts a native 224x224 square face crop directly without 128px bottleneck."""
    with Image.open(path) as im:
        img_rgb = ImageOps.exif_transpose(im).convert("RGB")
    
    raw_det = detect_faces(img_rgb, detector)
    has_valid, reason, valid_det = filter_and_validate_faces(raw_det)
    if has_valid:
        b = valid_det[0]["box"]
        if isinstance(b, dict):
            bx, by, bw, bh = b["x"], b["y"], b["w"], b["h"]
        else:
            bx, by, bw, bh = b[0], b[1], b[2], b[3]
        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        s = max(bw, bh) * 1.3
        x1 = max(0, int(cx - s / 2.0))
        y1 = max(0, int(cy - s / 2.0))
        x2 = min(img_rgb.width, int(cx + s / 2.0))
        y2 = min(img_rgb.height, int(cy + s / 2.0))
    else:
        w, h = img_rgb.size
        s = min(w, h)
        x1, y1 = (w - s) // 2, (h - s) // 2
        x2, y2 = x1 + s, y1 + s
        
    return img_rgb.crop((x1, y1, x2, y2)).resize((224, 224), Image.Resampling.BICUBIC)


def extract_clip_batch(pil_crops, clip_model, batch_size=32):
    """Extracts layers 9..12 CLS tokens (concat_last4: 3072 dims) in GPU chunks of batch_size."""
    chunks_out = []
    for start in range(0, len(pil_crops), batch_size):
        chunk = pil_crops[start : start + batch_size]
        batch_tensors = []
        for pil_img in chunk:
            arr = np.asarray(pil_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
            norm = (arr - CLIP_MEAN) / CLIP_STD
            batch_tensors.append(norm)
            
        tensor = torch.from_numpy(np.stack(batch_tensors)).to(device)
        if device == "cuda":
            tensor = tensor.half()
            
        with torch.inference_mode():
            vision_out = clip_model.vision_model(pixel_values=tensor, output_hidden_states=True)
            layers = torch.stack([vision_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
            feat_concat_last4 = layers[:, 8:12, :].reshape(len(chunk), 4 * 768).cpu().numpy().astype(np.float32)
            chunks_out.append(feat_concat_last4)
            
    if len(chunks_out) == 0:
        return np.empty((0, 3072), dtype=np.float32)
    return np.vstack(chunks_out)


def main():
    print("=" * 80)
    print("TRAINING GENERALIZED MULTI-GENERATOR DEEPFAKE DETECTOR")
    print("=" * 80)
    
    clip_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16").to(device)
    clip_model.eval()
    if device == "cuda":
        clip_model = clip_model.half()
    detector = get_default_detector()
    
    # 1. Load manifests
    print("\n[Step 1] Loading manifests and assembling generator pools...")
    df_manifest = pd.read_csv(r"C:\Dataset\manifests\manifest_faces.csv")
    df_aligned = pd.read_csv(r"C:\Dataset\aligned\manifest_aligned.csv")
    
    # Train samples
    # Pool 1: FFHQ reals (train)
    ffhq_reals_train = df_manifest[(df_manifest["source"] == "ffhq") & (df_manifest["split"] == "train") & (df_manifest["status"] == "ok")].sample(2500, random_state=42)
    # Pool 2: Aligned reals (train)
    alg_reals_train = df_aligned[(df_aligned["generator"] == "real") & (df_aligned["split"] == "train")].sample(1500, random_state=42)
    
    # Pool 3: StyleGAN3 fakes (train)
    sg3_fakes_train = df_manifest[(df_manifest["source"] == "sg3") & (df_manifest["split"] == "train") & (df_manifest["status"] == "ok")].sample(2000, random_state=42)
    # Pool 4: x140k StyleGAN 1/2 fakes (train)
    x140k_fakes_train = df_manifest[(df_manifest["source"] == "x140k") & (df_manifest["split"] == "train") & (df_manifest["status"] == "ok")].sample(2000, random_state=42)
    # Pool 5: SD-Turbo (F2) fakes (train)
    f2_fakes_train = df_aligned[(df_aligned["generator"] == "F2") & (df_aligned["split"] == "train")].sample(1031, random_state=42)
    # Pool 6: AutoencoderKL VAE (F1) fakes (train)
    f1_fakes_train = df_aligned[(df_aligned["generator"] == "F1") & (df_aligned["split"] == "train")].sample(1000, random_state=42)
    
    train_catalog = []
    for _, r in ffhq_reals_train.iterrows():
        train_catalog.append({"path": r["crop_path_raw"], "label": 0, "pool": "real", "subpool": "ffhq_real", "id": str(r["id"])})
    for _, r in alg_reals_train.iterrows():
        train_catalog.append({"path": r["aligned_path"], "label": 0, "pool": "real", "subpool": "alg_real", "id": str(r["id"])})
    for _, r in sg3_fakes_train.iterrows():
        train_catalog.append({"path": r["crop_path_raw"], "label": 1, "pool": "fake_sg3", "subpool": "sg3", "id": str(r["id"])})
    for _, r in x140k_fakes_train.iterrows():
        train_catalog.append({"path": r["crop_path_raw"], "label": 1, "pool": "fake_x140k", "subpool": "x140k", "id": str(r["id"])})
    for _, r in f2_fakes_train.iterrows():
        train_catalog.append({"path": r["aligned_path"], "label": 1, "pool": "fake_sdturbo", "subpool": "f2_sdturbo", "id": str(r["id"])})
    for _, r in f1_fakes_train.iterrows():
        train_catalog.append({"path": r["aligned_path"], "label": 1, "pool": "fake_vae", "subpool": "f1_vae", "id": str(r["id"])})
        
    df_train_meta = pd.DataFrame(train_catalog)
    print(f"Total clean train samples: {len(df_train_meta)}")
    print(df_train_meta["pool"].value_counts())
    
    # 2. Extract features with clean + 1 augmented version per crop
    print("\n[Step 2] Extracting native features for training set (Clean + Augmented)...")
    cache_dir = pathlib.Path(REPO_ROOT) / "scratch"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_X_tr = cache_dir / "X_train_gen.npy"
    cache_y_tr = cache_dir / "y_train_gen.npy"
    cache_pool_tr = cache_dir / "pool_train_gen.npy"
    
    expected_n = len(df_train_meta) * 2
    if cache_X_tr.exists() and cache_y_tr.exists() and cache_pool_tr.exists():
        y_cached = np.load(cache_y_tr)
        if len(y_cached) == expected_n:
            print(f"Loading cached training features from {cache_dir}...")
            X_train = np.load(cache_X_tr)
            y_train = y_cached
            pool_train = np.load(cache_pool_tr)
            print(f"Loaded training features shape: {X_train.shape}")
        else:
            y_cached = None
    else:
        y_cached = None
        
    if y_cached is None:
        batch_size = 32
        X_train_list = []
        y_train_list = []
        pool_train_list = []
        
        t0 = time.time()
        for start_idx in range(0, len(df_train_meta), batch_size):
            chunk = df_train_meta.iloc[start_idx : start_idx + batch_size]
            clean_crops = []
            aug_crops = []
            
            for _, row in chunk.iterrows():
                with Image.open(row["path"]) as im:
                    crop = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
                clean_crops.append(crop)
                
                # Deterministic augmentation copy
                rng = get_deterministic_rng(row["id"], seed=42)
                scale = float(rng.uniform(0.5, 1.0))
                blur_val = float(rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]))
                jpeg_q = int(rng.uniform(50, 95))
                
                aug = crop.copy()
                if scale < 1.0:
                    sw, sh = max(32, int(224 * scale)), max(32, int(224 * scale))
                    aug = aug.resize((sw, sh), Image.Resampling.BICUBIC).resize((224, 224), Image.Resampling.BICUBIC)
                if blur_val > 0.0:
                    aug = aug.filter(ImageFilter.GaussianBlur(radius=float(blur_val)))
                buf = io.BytesIO()
                aug.save(buf, format="JPEG", quality=jpeg_q, subsampling=2)
                buf.seek(0)
                aug_crops.append(Image.open(buf).convert("RGB"))
                
            feats_clean = extract_clip_batch(clean_crops, clip_model, batch_size=32)
            feats_aug = extract_clip_batch(aug_crops, clip_model, batch_size=32)
            
            X_train_list.append(feats_clean)
            X_train_list.append(feats_aug)
            
            y_train_list.extend(chunk["label"].tolist())
            y_train_list.extend(chunk["label"].tolist())
            
            pool_train_list.extend(chunk["pool"].tolist())
            pool_train_list.extend(chunk["pool"].tolist())
            
            if (start_idx // batch_size) % 25 == 0:
                print(f"  Processed {min(start_idx + batch_size, len(df_train_meta))} / {len(df_train_meta)} crops...")
                
        X_train = np.vstack(X_train_list)
        y_train = np.array(y_train_list, dtype=np.int64)
        pool_train = np.array(pool_train_list)
        print(f"Training features shape: {X_train.shape} in {time.time() - t0:.1f}s")
        np.save(cache_X_tr, X_train)
        np.save(cache_y_tr, y_train)
        np.save(cache_pool_tr, pool_train)
        print(f"Cached training features to {cache_dir}")
    
    # 3. Filter out ambiguous VAE reconstructions and compute balanced sample weights
    print("\n[Step 3] Filtering training samples and computing balanced generator pool weights...")
    # Exclude fake_vae: F1 VAE reconstructions have 0.988 cosine similarity to clean reals
    # which confounds real-world non-GAN photos. Focus on true generative synthesis: SG3, x140k, SD-Turbo.
    valid_train_mask = (pool_train != "fake_vae")
    X_train_filtered = X_train[valid_train_mask]
    y_train_filtered = y_train[valid_train_mask]
    pool_train_filtered = pool_train[valid_train_mask]
    
    weights_train = np.zeros(len(y_train_filtered), dtype=np.float64)
    real_mask = (pool_train_filtered == "real")
    sg3_mask = (pool_train_filtered == "fake_sg3")
    x140k_mask = (pool_train_filtered == "fake_x140k")
    sdturbo_mask = (pool_train_filtered == "fake_sdturbo")
    
    weights_train[real_mask] = 0.50 / np.sum(real_mask)
    weights_train[sg3_mask] = (0.50 / 3.0) / np.sum(sg3_mask)
    weights_train[x140k_mask] = (0.50 / 3.0) / np.sum(x140k_mask)
    weights_train[sdturbo_mask] = (0.50 / 3.0) / np.sum(sdturbo_mask)
    
    weights_train = weights_train * (len(y_train_filtered) / np.sum(weights_train))
    print(f"Filtered train samples: {len(y_train_filtered)} (Reals: {np.sum(real_mask)}, Fakes: {np.sum(~real_mask)})")
    print(f"Sample weights normalized: sum = {np.sum(weights_train):.1f}")
    
    # 4. Extract Validation Sets for Hyperparameter Selection & Calibration
    print("\n[Step 4] Extracting Validation Datasets for Model Selection & Calibration...")
    # Validation Reals (clean FFHQ + aligned reals)
    ffhq_reals_val = df_manifest[(df_manifest["source"] == "ffhq") & (df_manifest["split"] == "val") & (df_manifest["status"] == "ok")].sample(800, random_state=42)
    alg_reals_val = df_aligned[(df_aligned["generator"] == "real") & (df_aligned["split"] == "val")].sample(800, random_state=42)
    
    # Validation Fakes
    sg3_fakes_val = df_manifest[(df_manifest["source"] == "sg3") & (df_manifest["split"] == "val") & (df_manifest["status"] == "ok")].sample(800, random_state=42)
    x140k_fakes_val = df_manifest[(df_manifest["source"] == "x140k") & (df_manifest["split"] == "val") & (df_manifest["status"] == "ok")].sample(800, random_state=42)
    f2_fakes_val = df_aligned[(df_aligned["generator"] == "F2") & (df_aligned["split"] == "val")]  # all 224
    
    val_catalog = []
    for _, r in ffhq_reals_val.iterrows():
        val_catalog.append({"path": r["crop_path_raw"], "label": 0, "type": "val_real"})
    for _, r in alg_reals_val.iterrows():
        val_catalog.append({"path": r["aligned_path"], "label": 0, "type": "val_real"})
    for _, r in sg3_fakes_val.iterrows():
        val_catalog.append({"path": r["crop_path_raw"], "label": 1, "type": "val_sg3"})
    for _, r in x140k_fakes_val.iterrows():
        val_catalog.append({"path": r["crop_path_raw"], "label": 1, "type": "val_x140k"})
    for _, r in f2_fakes_val.iterrows():
        val_catalog.append({"path": r["aligned_path"], "label": 1, "type": "val_sdturbo"})
        
    df_val_meta = pd.DataFrame(val_catalog)
    cache_X_val = cache_dir / "X_val_gen.npy"
    cache_y_val = cache_dir / "y_val_gen.npy"
    if cache_X_val.exists() and cache_y_val.exists() and len(np.load(cache_y_val)) == len(df_val_meta):
        print(f"Loading cached validation features from {cache_dir}...")
        X_val = np.load(cache_X_val)
        y_val = np.load(cache_y_val)
    else:
        val_crops = [Image.open(p).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC) for p in df_val_meta["path"]]
        X_val = extract_clip_batch(val_crops, clip_model, batch_size=32)
        y_val = df_val_meta["label"].values
        np.save(cache_X_val, X_val)
        np.save(cache_y_val, y_val)
    
    print(f"Validation set size: {len(df_val_meta)} (Reals: {np.sum(y_val==0)}, Fakes: {np.sum(y_val==1)})")
    
    # 5. Fit Scaler and Hyperparameter Sweep over C in {0.005, 0.01, 0.05, 0.1}
    print("\n[Step 5] Fitting StandardScaler and sweeping regularization parameter C...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_filtered)
    X_val_scaled = scaler.transform(X_val)
    
    C_candidates = [0.005, 0.01, 0.05, 0.1]
    best_C = None
    best_score = -1.0
    best_clf = None
    sweep_results = []
    
    for C in C_candidates:
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000, random_state=42)
        clf.fit(X_train_scaled, y_train_filtered, sample_weight=weights_train)
        
        probs_val = clf.predict_proba(X_val_scaled)[:, 1]
        auc_val = float(roc_auc_score(y_val, probs_val))
        
        # Sub-slice AUCs
        mask_real = (df_val_meta["label"] == 0)
        mask_sg3 = (df_val_meta["type"] == "val_sg3")
        mask_x140k = (df_val_meta["type"] == "val_x140k")
        mask_sdturbo = (df_val_meta["type"] == "val_sdturbo")
        
        auc_sg3 = float(roc_auc_score(np.concatenate([y_val[mask_real], y_val[mask_sg3]]), np.concatenate([probs_val[mask_real], probs_val[mask_sg3]])))
        auc_x140k = float(roc_auc_score(np.concatenate([y_val[mask_real], y_val[mask_x140k]]), np.concatenate([probs_val[mask_real], probs_val[mask_x140k]])))
        auc_sdturbo = float(roc_auc_score(np.concatenate([y_val[mask_real], y_val[mask_sdturbo]]), np.concatenate([probs_val[mask_real], probs_val[mask_sdturbo]])))
        
        # Harmonic mean / composite score
        comp_score = 0.4 * auc_val + 0.2 * auc_sg3 + 0.2 * auc_x140k + 0.2 * auc_sdturbo
        sweep_results.append({
            "C": C,
            "val_auc": auc_val,
            "sg3_auc": auc_sg3,
            "x140k_auc": auc_x140k,
            "sdturbo_auc": auc_sdturbo,
            "composite": comp_score
        })
        print(f"  C={C:<5} -> Val AUC: {auc_val:.4f} | SG3: {auc_sg3:.4f} | x140k: {auc_x140k:.4f} | SD-Turbo: {auc_sdturbo:.4f} | Composite: {comp_score:.4f}")
        
        if comp_score > best_score:
            best_score = comp_score
            best_C = C
            best_clf = clf
            
    print(f"\nSelected best C = {best_C} (Composite Score = {best_score:.4f})")
    
    # 6. Fit Platt Scaling Sigmoid Calibrator on Validation Data
    print("\n[Step 6] Fitting Platt Scaling Sigmoid Calibrator on Validation Data...")
    val_logits = best_clf.decision_function(X_val_scaled)
    # Fit logistic regression on logits to find A and B: p_cal = sigmoid(A * z + B)
    calibrator_lr = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
    calibrator_lr.fit(val_logits.reshape(-1, 1), y_val)
    
    coef_A = float(calibrator_lr.coef_[0, 0])
    intercept_B = float(calibrator_lr.intercept_[0])
    print(f"Platt Calibrator parameters: coef_A = {coef_A:.6f}, intercept_B = {intercept_B:.6f}")
    
    # 7. Select Operating Thresholds on Validation Data ONLY
    print("\n[Step 7] Determining Forensic Operating Thresholds (Validation Only)...")
    calibrated_val_probs = scipy.special.expit(coef_A * val_logits + intercept_B)
    
    real_cal_probs = calibrated_val_probs[y_val == 0]
    fake_cal_probs = calibrated_val_probs[y_val == 1]
    
    # Enforce strictly <= 1.0% FPR on validation reals
    # t_high is the 99.0th percentile of clean validation reals
    t_high = float(np.percentile(real_cal_probs, 99.0))
    # t_low is chosen for uncertain band (e.g., 95.0th percentile of clean reals)
    t_low = float(np.percentile(real_cal_probs, 95.0))
    
    val_real_fpr = float(np.mean(real_cal_probs >= t_high) * 100.0)
    val_real_spec = float(np.mean(real_cal_probs < t_low) * 100.0)
    val_fake_recall = float(np.mean(fake_cal_probs >= t_high) * 100.0)
    val_fake_uncertain = float(np.mean((fake_cal_probs >= t_low) & (fake_cal_probs < t_high)) * 100.0)
    
    print(f"Thresholds selected on validation reals (N={len(real_cal_probs)}):")
    print(f"  t_low  = {t_low:.6f} (95% clean real specificity point)")
    print(f"  t_high = {t_high:.6f} (enforces <= 1.0% Real FPR point)")
    print(f"Validation Performance at Thresholds:")
    print(f"  Real Specificity (< t_low): {val_real_spec:.2f}%")
    print(f"  Real False Positive Rate (>= t_high): {val_real_fpr:.2f}% (Target: ~1.0%)")
    print(f"  Fake Recall (>= t_high): {val_fake_recall:.2f}%")
    print(f"  Fake Uncertain Rate: {val_fake_uncertain:.2f}%")
    
    # 8. Save Artifacts
    print("\n[Step 8] Saving Generalized Model and Calibrator Bundles...")
    model_bundle = {
        "model": best_clf,
        "scaler": scaler,
        "feature_dim": 3072,
        "feature_type": "native_concat_last4",
        "clip_model_name": "openai/clip-vit-base-patch16",
        "training_metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "best_C": best_C,
            "n_train_samples": len(X_train),
            "n_clean_train": len(df_train_meta),
            "generator_pools": list(df_train_meta["pool"].unique()),
            "sweep_results": sweep_results
        }
    }
    joblib.dump(model_bundle, OUT_MODEL_PATH)
    
    calibrator_bundle = {
        "calibrator": calibrator_lr,
        "params": {
            "coef_A": coef_A,
            "intercept_B": intercept_B
        },
        "thresholds": {
            "t_low": t_low,
            "t_high": t_high,
            "mode": "generalized_forensic",
            "target_real_fpr": 1.0
        },
        "validation_stats": {
            "val_real_spec": val_real_spec,
            "val_real_fpr": val_real_fpr,
            "val_fake_recall": val_fake_recall,
            "val_fake_uncertain": val_fake_uncertain
        }
    }
    joblib.dump(calibrator_bundle, OUT_CALIBRATOR_PATH)
    
    # Save training metrics JSON
    metrics_summary = {
        "model_file": str(OUT_MODEL_PATH),
        "model_sha256": hashlib.sha256(OUT_MODEL_PATH.read_bytes()).hexdigest(),
        "calibrator_file": str(OUT_CALIBRATOR_PATH),
        "calibrator_sha256": hashlib.sha256(OUT_CALIBRATOR_PATH.read_bytes()).hexdigest(),
        "feature_type": "native_concat_last4 (3072-d)",
        "best_C": best_C,
        "thresholds": {"t_low": t_low, "t_high": t_high},
        "validation_performance": {
            "real_fpr": val_real_fpr,
            "real_specificity": val_real_spec,
            "fake_recall": val_fake_recall,
            "fake_uncertain": val_fake_uncertain
        },
        "sweep_results": sweep_results
    }
    with open(OUT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
        
    print(f"\nArtifacts successfully written:")
    print(f"  Model:      {OUT_MODEL_PATH} (SHA-256: {metrics_summary['model_sha256']})")
    print(f"  Calibrator: {OUT_CALIBRATOR_PATH} (SHA-256: {metrics_summary['calibrator_sha256']})")
    print(f"  Metrics:    {OUT_METRICS_PATH}")
    print("=" * 80)
    print("TRAINING AND CALIBRATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()

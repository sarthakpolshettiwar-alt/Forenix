r"""
module3/shortcut_audit.py

Step 7 Item 3: Shortcut audit on the image-only slice AFTER harm128 cropping.
Part 1:
- Features: [original_width, original_height, format, bytes, upscale_factor, crop_file_size, blur_lapvar, brightness]
- DecisionTree (depth 3) and LogReg, 5-fold CV ROC-AUC predicting real vs fake.

Part 2:
- Source-from-embedding: Can embeddings distinguish OpenFake reals vs legacy reals (FFHQ/sg3/x140k)?
- 5-fold CV accuracy and ROC-AUC using Logistic Regression.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import io
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

from module3.embedding_extraction import (
    load_model as load_clip_model,
    preprocess_image_path,
    CLIP_MEAN,
    CLIP_STD,
    DEVICE,
)

FEATURES_CSV = r"C:\Dataset\modern\crop_features.csv"
MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
LEGACY_EMB_DIR = r"C:\Dataset\embeddings\harm128"


def run_metadata_crop_audit():
    print("=" * 80)
    print("PART 1: METADATA & CROP-STATISTICS SHORTCUT AUDIT (REAL VS FAKE)")
    print("=" * 80)
    
    df = pd.read_csv(FEATURES_CSV)
    n_fake = sum(df["label"] == "fake")
    n_real = sum(df["label"] == "real")
    print(f"Loaded {len(df)} crops ({n_fake} fake, {n_real} real).")
    
    feature_cols = [
        "original_width", "original_height", "bytes",
        "upscale_factor", "crop_file_size", "blur_lapvar", "brightness"
    ]
    
    if df["format"].nunique() > 1:
        fmt_dummies = pd.get_dummies(df["format"], prefix="fmt", drop_first=True)
        X_df = pd.concat([df[feature_cols], fmt_dummies], axis=1)
    else:
        X_df = df[feature_cols].copy()
        
    X = X_df.values.astype(float)
    y = df["label_num"].values.astype(int)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 1. DecisionTree depth 3
    oof_dt = np.zeros(len(df))
    for tr, val in skf.split(X, y):
        dt = DecisionTreeClassifier(max_depth=3, random_state=42)
        dt.fit(X[tr], y[tr])
        oof_dt[val] = dt.predict_proba(X[val])[:, 1]
    auc_dt = roc_auc_score(y, oof_dt)
    
    # 2. Logistic Regression
    oof_lr = np.zeros(len(df))
    for tr, val in skf.split(X, y):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[tr])
        X_val_s = scaler.transform(X[val])
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X_tr_s, y[tr])
        oof_lr[val] = lr.predict_proba(X_val_s)[:, 1]
    auc_lr = roc_auc_score(y, oof_lr)
    
    print(f"Features evaluated: {list(X_df.columns)}")
    print(f"  DecisionTree (depth=3) 5-fold CV ROC-AUC: {auc_dt:.4f}")
    print(f"  LogisticRegression    5-fold CV ROC-AUC: {auc_lr:.4f}")
    
    # Feature importances
    dt_full = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_full.fit(X, y)
    print("\nDecisionTree Feature Importances:")
    for col, imp in zip(X_df.columns, dt_full.feature_importances_):
        print(f"  {col:<20}: {imp:.4f}")
        
    scaler_full = StandardScaler()
    X_s = scaler_full.fit_transform(X)
    lr_full = LogisticRegression(max_iter=1000, random_state=42)
    lr_full.fit(X_s, y)
    print("\nLogistic Regression Standardized Coefficients:")
    for col, coef in zip(X_df.columns, lr_full.coef_[0]):
        print(f"  {col:<20}: {coef:+.4f}")
        
    return auc_dt, auc_lr, df


def run_source_from_embedding(df_feat):
    print("\n" + "=" * 80)
    print("PART 2: SOURCE-FROM-EMBEDDING (OPENFAKE REALS VS LEGACY REALS)")
    print("=" * 80)
    
    openfake_reals = df_feat[df_feat["label"] == "real"].copy().reset_index(drop=True)
    n_modern = len(openfake_reals)
    print(f"OpenFake reals to extract: {n_modern}")
    
    # 1. Extract CLIP concat_last4 embeddings for OpenFake reals
    clip_model = load_clip_model(device=DEVICE, fp16=(DEVICE == "cuda"))
    
    modern_paths = openfake_reals["crop_path"].tolist()
    batch_size = 64
    all_modern_embs = []
    
    t0 = time.time()
    for b_start in range(0, n_modern, batch_size):
        b_end = min(b_start + batch_size, n_modern)
        batch_paths = modern_paths[b_start:b_end]
        
        batch_tensors = [preprocess_image_path(p) for p in batch_paths]
        batch_tensor = torch.from_numpy(np.stack(batch_tensors, axis=0))
        if DEVICE == "cuda":
            batch_tensor = batch_tensor.to(DEVICE, dtype=torch.float16)
        else:
            batch_tensor = batch_tensor.to(DEVICE)
            
        with torch.inference_mode():
            vision_out = clip_model.vision_model(pixel_values=batch_tensor, output_hidden_states=True)
            layers = torch.stack([vision_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
            # concat_last4: layers 9..12 (indices 8:12)
            emb = layers[:, 8:12, :].reshape(len(batch_paths), 4 * 768).cpu().numpy().astype(np.float32)
            all_modern_embs.append(emb)
            
    modern_emb_arr = np.concatenate(all_modern_embs, axis=0)
    t1 = time.time()
    print(f"Extracted {len(modern_emb_arr)} OpenFake real embeddings in {t1 - t0:.2f} s. Shape: {modern_emb_arr.shape}")
    
    # 2. Sample N_modern legacy reals from manifest and load their harm128 embeddings
    legacy_ids_file = os.path.join(LEGACY_EMB_DIR, "ids.npy")
    legacy_layers_file = os.path.join(LEGACY_EMB_DIR, "cls_layers.npy")
    
    legacy_stored_ids = np.load(legacy_ids_file)
    stored_ids_set = set(legacy_stored_ids)
    
    df_manifest = pd.read_csv(MANIFEST_PATH)
    legacy_reals = df_manifest[(df_manifest["label"] == 0) & (df_manifest["id"].isin(stored_ids_set))].copy()
    
    # Sample balanced across ffhq, sg3, x140k
    sampled_legacy = legacy_reals.sample(n=n_modern, random_state=42).reset_index(drop=True)
    print(f"Sampled {len(sampled_legacy)} legacy reals (breakdown: {dict(sampled_legacy['source'].value_counts())})")
    
    id_to_idx = {str(lid): idx for idx, lid in enumerate(legacy_stored_ids)}
    
    legacy_indices = [id_to_idx[str(lid)] for lid in sampled_legacy["id"]]
    
    # Load only necessary rows via memmap
    layers_mmap = np.load(legacy_layers_file, mmap_mode="r")
    legacy_layers_sub = layers_mmap[legacy_indices]  # (n_modern, 12, 768)
    legacy_emb_arr = legacy_layers_sub[:, 8:12, :].reshape(n_modern, 4 * 768).astype(np.float32)
    print(f"Loaded legacy real embeddings. Shape: {legacy_emb_arr.shape}")
    
    # 3. 5-Fold CV: OpenFake reals (1) vs Legacy reals (0)
    X = np.vstack([modern_emb_arr, legacy_emb_arr])
    y = np.concatenate([np.ones(n_modern), np.zeros(n_modern)])
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y))
    oof_probs = np.zeros(len(y))
    
    for tr, val in skf.split(X, y):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[tr])
        X_val_s = scaler.transform(X[val])
        
        lr = LogisticRegression(C=0.01, max_iter=1000, random_state=42)
        lr.fit(X_tr_s, y[tr])
        oof_probs[val] = lr.predict_proba(X_val_s)[:, 1]
        oof_preds[val] = (oof_probs[val] >= 0.5).astype(int)
        
    src_auc = roc_auc_score(y, oof_probs)
    src_acc = accuracy_score(y, oof_preds)
    
    print(f"\nSource-from-Embedding (OpenFake Reals vs Legacy Reals):")
    print(f"  5-Fold CV ROC-AUC: {src_auc:.4f}")
    print(f"  5-Fold CV Accuracy: {src_acc * 100:.2f}% (Chance = 50.00%)")
    
    return src_auc, src_acc


def main():
    auc_dt, auc_lr, df_feat = run_metadata_crop_audit()
    src_auc, src_acc = run_source_from_embedding(df_feat)
    
    print("\n" + "=" * 80)
    print("SHORTCUT AUDIT SUMMARY")
    print("=" * 80)
    print(f"1. Metadata/Crop DecisionTree (depth=3) 5-fold CV ROC-AUC: {auc_dt:.4f}")
    print(f"2. Metadata/Crop LogisticRegression    5-fold CV ROC-AUC: {auc_lr:.4f}")
    print(f"3. Source-from-Embedding (Reals)       5-fold CV ROC-AUC: {src_auc:.4f} (Accuracy: {src_acc * 100:.2f}%)")
    print("=" * 80)
    
    if auc_dt > 0.70 or auc_lr > 0.70:
        print(">> WARNING: Metadata-only AUC > 0.70! The dataset has a severe shortcut!")
    else:
        print(">> PASS: Metadata-only AUC <= 0.70.")


if __name__ == "__main__":
    main()

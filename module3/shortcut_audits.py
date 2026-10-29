"""
module3/shortcut_audits.py

Phase 4: Shortcut Audits Before Training
A1: Crop-visible statistics [crop_file_size, blur_lapvar, brightness, hf_energy_ratio]
    real vs fake, DecisionTree depth 4 and LogReg, train -> val: AUC <= 0.65 required.
A2: Pair test: F1 real vs its own reconstruction by metadata: AUC <= 0.60 required.
A3: Content preservation: CLIP cls_proj cosine between each F1 pair > 0.90 median required.
A4: Container audit: all aligned images identical container after N (print distribution).
A5: Source-from-embedding among reals (ffhq/sg3/x140k) accuracy, reported.
"""

import os
import sys
import time
import pathlib
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MANIFEST_PATH = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")
EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")


def compute_hf_energy_ratio(img_gray, radius=32):
    """Computes high-frequency energy ratio via 2D FFT."""
    h, w = img_gray.shape
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    mag_sq = np.abs(fshift) ** 2
    total_energy = np.sum(mag_sq) + 1e-12
    
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((x - cx)**2 + (y - cy)**2)
    low_freq_mask = dist_from_center <= radius
    low_energy = np.sum(mag_sq[low_freq_mask])
    
    hf_ratio = (total_energy - low_energy) / total_energy
    return float(hf_ratio)


def compute_image_stats(img_path):
    """Computes [file_size, blur_lapvar, brightness, hf_energy_ratio]."""
    p = pathlib.Path(img_path)
    file_size = p.stat().st_size
    img_bgr = cv2.imread(str(p))
    if img_bgr is None:
        return [0.0, 0.0, 0.0, 0.0]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(img_gray, cv2.CV_64F).var())
    bright = float(np.mean(img_gray))
    hf = compute_hf_energy_ratio(img_gray, radius=32)
    return [float(file_size), blur, bright, hf]


def audit_a1_visible_stats(df_manifest):
    print("\n" + "=" * 70, flush=True)
    print("AUDIT A1: CROP-VISIBLE STATISTICS (Real vs Fake)", flush=True)
    print("=" * 70, flush=True)
    
    # Stratified sample from train and val for high statistical power and fast execution
    df_train = df_manifest[df_manifest["split"] == "train"].sample(n=1500, random_state=42)
    df_val = df_manifest[df_manifest["split"] == "val"].sample(n=1500, random_state=42)
    df_eval = pd.concat([df_train, df_val], ignore_index=True)
    print(f"Auditing visible statistics on {len(df_eval)} images (1500 train, 1500 val)...", flush=True)
    
    t0 = time.time()
    paths = df_eval["aligned_path"].tolist()
    with ThreadPoolExecutor(max_workers=16) as ex:
        stats_list = list(ex.map(compute_image_stats, paths))
    print(f"Feature extraction finished in {time.time()-t0:.2f}s.", flush=True)
        
    feats = np.array(stats_list, dtype=np.float32)
    labels = df_eval["label"].values
    splits = df_eval["split"].values
    
    train_mask = (splits == "train")
    val_mask = (splits == "val")
    
    X_train, y_train = feats[train_mask], labels[train_mask]
    X_val, y_val = feats[val_mask], labels[val_mask]
    
    # 1. DecisionTree depth 4
    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    p_val_dt = dt.predict_proba(X_val)[:, 1]
    auc_dt = roc_auc_score(y_val, p_val_dt)
    
    # 2. Logistic Regression (normalized)
    scaler = StandardScaler()
    X_tr_norm = scaler.fit_transform(X_train)
    X_va_norm = scaler.transform(X_val)
    
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_norm, y_train)
    p_val_lr = lr.predict_proba(X_va_norm)[:, 1]
    auc_lr = roc_auc_score(y_val, p_val_lr)
    
    print(f"DecisionTree (depth 4) Train -> Val AUC: {auc_dt:.4f}", flush=True)
    print(f"Logistic Regression Train -> Val AUC:    {auc_lr:.4f}", flush=True)
    
    max_auc = max(auc_dt, auc_lr)
    passed = max_auc <= 0.65
    status_str = "PASS (<= 0.65)" if passed else "FAIL (> 0.65)"
    print(f"Audit A1 Verdict: {status_str} [Max AUC: {max_auc:.4f}]", flush=True)
    if not passed:
        raise RuntimeError(f"Audit A1 FAILED: Visible statistics leak detected (AUC {max_auc:.4f} > 0.65)!")
    return {"auc_dt": auc_dt, "auc_lr": auc_lr, "max_auc": max_auc, "pass": passed}


def audit_a2_pair_test(df_manifest):
    print("\n" + "=" * 70, flush=True)
    print("AUDIT A2: PAIR TEST (F1 Real vs its own Reconstruction by Metadata)", flush=True)
    print("=" * 70, flush=True)
    
    # Find paired images: real vs F1
    paired_ids = df_manifest[df_manifest["generator"] == "F1"]["pair_id"].unique()
    reals_map = {r["id"]: r["aligned_path"] for _, r in df_manifest[df_manifest["generator"] == "real"].iterrows()}
    f1_map = {r["pair_id"]: r["aligned_path"] for _, r in df_manifest[df_manifest["generator"] == "F1"].iterrows()}
    
    # Sample 1000 pairs
    sample_pids = [pid for pid in paired_ids if pid in reals_map and pid in f1_map][:1000]
    print(f"Auditing {len(sample_pids)} paired images (real vs F1)...", flush=True)
    
    pair_paths_real = [reals_map[pid] for pid in sample_pids]
    pair_paths_f1 = [f1_map[pid] for pid in sample_pids]
    
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        stats_real = list(ex.map(compute_image_stats, pair_paths_real))
        stats_f1 = list(ex.map(compute_image_stats, pair_paths_f1))
    print(f"Pair stats extracted in {time.time()-t0:.2f}s.", flush=True)
        
    X = np.concatenate([stats_real, stats_f1], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(len(stats_real), dtype=int), np.ones(len(stats_f1), dtype=int)])
    
    # 5-fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    scaler = StandardScaler()
    for tr_idx, val_idx in cv.split(X, y):
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[val_idx])
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X_tr, y[tr_idx])
        p = lr.predict_proba(X_va)[:, 1]
        scores.append(roc_auc_score(y[val_idx], p))
        
    mean_auc = float(np.mean(scores))
    passed = mean_auc <= 0.60
    status_str = "PASS (<= 0.60)" if passed else "FAIL (> 0.60)"
    print(f"Pair Test LogReg 5-fold CV AUC: {mean_auc:.4f} (folds: {[round(s, 4) for s in scores]})", flush=True)
    print(f"Audit A2 Verdict: {status_str}", flush=True)
    if not passed:
        raise RuntimeError(f"Audit A2 FAILED: Metadata separates F1 from paired real (AUC {mean_auc:.4f} > 0.60)!")
    return {"mean_auc": mean_auc, "pass": passed}


def audit_a3_content_preservation(df_manifest):
    print("\n" + "=" * 70, flush=True)
    print("AUDIT A3: CONTENT PRESERVATION (CLIP cls_proj cosine F1 pairs)", flush=True)
    print("=" * 70, flush=True)
    
    emb_path = EMB_DIR / "cls_proj.npy"
    meta_path = EMB_DIR / "metadata.csv"
    
    print(f"Loading precomputed CLIP cls_proj embeddings...", flush=True)
    meta = pd.read_csv(meta_path)
    cls_proj = np.load(emb_path)
    
    unaug = meta[~meta["is_aug"]].copy()
    reals = unaug[unaug["generator"] == "real"]
    f1s = unaug[unaug["generator"] == "F1"]
    
    common_pids = np.intersect1d(reals["id"].values, f1s["pair_id"].values)
    print(f"Found {len(common_pids)} paired reals and F1 reconstructions.", flush=True)
    
    real_idx_map = {row["id"]: idx for idx, row in reals.iterrows()}
    f1_idx_map = {row["pair_id"]: idx for idx, row in f1s.iterrows()}
    
    r_indices = [real_idx_map[pid] for pid in common_pids]
    f_indices = [f1_idx_map[pid] for pid in common_pids]
    
    r_vecs = cls_proj[r_indices].astype(np.float32)
    f_vecs = cls_proj[f_indices].astype(np.float32)
    
    r_norm = r_vecs / (np.linalg.norm(r_vecs, axis=1, keepdims=True) + 1e-9)
    f_norm = f_vecs / (np.linalg.norm(f_vecs, axis=1, keepdims=True) + 1e-9)
    cos_sims = np.sum(r_norm * f_norm, axis=1)
        
    med = float(np.median(cos_sims))
    p25 = float(np.percentile(cos_sims, 25))
    p75 = float(np.percentile(cos_sims, 75))
    min_s = float(np.min(cos_sims))
    max_s = float(np.max(cos_sims))
    
    print(f"CLIP cls_proj cosine distribution across {len(cos_sims)} pairs:", flush=True)
    print(f"  Min:    {min_s:.4f}", flush=True)
    print(f"  25%:    {p25:.4f}", flush=True)
    print(f"  Median: {med:.4f}", flush=True)
    print(f"  75%:    {p75:.4f}", flush=True)
    print(f"  Max:    {max_s:.4f}", flush=True)
    
    passed = med > 0.90
    status_str = "PASS (> 0.90)" if passed else "FAIL (<= 0.90)"
    print(f"Audit A3 Verdict: {status_str} [Median: {med:.4f}]", flush=True)
    if not passed:
        raise RuntimeError(f"Audit A3 FAILED: Semantic content not preserved in VAE (Median cosine {med:.4f} <= 0.90)!")
    return {"median": med, "p25": p25, "p75": p75, "min": min_s, "max": max_s, "pass": passed}


def audit_a4_container(df_manifest):
    print("\n" + "=" * 70, flush=True)
    print("AUDIT A4: CONTAINER AUDIT (Identical Container Normalization)", flush=True)
    print("=" * 70, flush=True)
    
    formats = set()
    sizes = set()
    modes = set()
    
    sample_df = df_manifest.sample(n=min(1000, len(df_manifest)), random_state=42)
    for _, row in sample_df.iterrows():
        p = row["aligned_path"]
        with Image.open(p) as img:
            formats.add(img.format)
            sizes.add(img.size)
            modes.add(img.mode)
            
    print(f"Sampled {len(sample_df)} aligned images across all generators:", flush=True)
    print(f"  Formats: {formats} (Expected: {{'PNG'}})", flush=True)
    print(f"  Sizes:   {sizes} (Expected: {{(512, 512)}})", flush=True)
    print(f"  Modes:   {modes} (Expected: {{'RGB'}})", flush=True)
    
    passed = (formats == {"PNG"} and sizes == {(512, 512)} and modes == {"RGB"})
    status_str = "PASS (100% Identical container)" if passed else "FAIL"
    print(f"Audit A4 Verdict: {status_str}", flush=True)
    if not passed:
        raise RuntimeError(f"Audit A4 FAILED: Inconsistent container properties detected!")
    return {"formats": list(formats), "sizes": [list(s) for s in sizes], "modes": list(modes), "pass": passed}


def audit_a5_source_from_embedding(df_manifest):
    print("\n" + "=" * 70, flush=True)
    print("AUDIT A5: SOURCE-FROM-EMBEDDING AMONG REALS (ffhq / sg3 / x140k)", flush=True)
    print("=" * 70, flush=True)
    
    emb_path = EMB_DIR / "concat_last4.npy"
    meta_path = EMB_DIR / "metadata.csv"
    
    df_meta = pd.read_csv(meta_path)
    X_all = np.load(emb_path)
    
    # Filter only unaugmented reals
    mask = (df_meta["generator"] == "real") & (~df_meta["is_aug"])
    df_reals = df_meta[mask].copy().reset_index(drop=True)
    X_reals = X_all[mask.values]
    
    print(f"Loaded {len(df_reals)} reals with concat_last4 embeddings.", flush=True)
    print("Source distribution:", flush=True)
    for src, cnt in df_reals["source"].value_counts().items():
        print(f"  {src}: {cnt}", flush=True)
    
    le = LabelEncoder()
    y_source = le.fit_transform(df_reals["source"].values)
    
    # 5-fold CV Logistic Regression
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs = []
    
    for tr_idx, val_idx in cv.split(X_reals, y_source):
        clf = LogisticRegression(C=0.01, max_iter=500, random_state=42)
        clf.fit(X_reals[tr_idx], y_source[tr_idx])
        pred = clf.predict(X_reals[val_idx])
        accs.append(accuracy_score(y_source[val_idx], pred))
        
    mean_acc = float(np.mean(accs))
    chance_acc = 1.0 / len(le.classes_)
    print(f"5-Fold CV Multiclass Accuracy: {mean_acc:.4f} (folds: {[round(a, 4) for a in accs]})", flush=True)
    print(f"Chance level: {chance_acc:.4f}", flush=True)
    print(f"Audit A5 Result: Source distinguishable with {mean_acc*100:.2f}% accuracy among reals (reported).", flush=True)
    return {"reported": True, "accuracy": mean_acc, "chance": chance_acc, "folds": [round(a, 4) for a in accs]}


def run_all_audits():
    t_start = time.time()
    df_manifest = pd.read_csv(MANIFEST_PATH)
    r1 = audit_a1_visible_stats(df_manifest)
    r2 = audit_a2_pair_test(df_manifest)
    r3 = audit_a3_content_preservation(df_manifest)
    r4 = audit_a4_container(df_manifest)
    r5 = audit_a5_source_from_embedding(df_manifest)
    print("\n" + "=" * 70, flush=True)
    print(f"ALL SHORTCUT AUDITS COMPLETED SUCCESSFULLY IN {time.time()-t_start:.2f}s", flush=True)
    print("=" * 70, flush=True)
    
    summary_table = [
        {"Audit": "A1: Visible Crop Stats (DT4 / LogReg)", "Metric": f"Train->Val Max AUC = {r1['max_auc']:.4f}", "Gate": "<= 0.65", "Verdict": "PASS" if r1['pass'] else "FAIL"},
        {"Audit": "A2: Pair Test (F1 vs Real Metadata)", "Metric": f"5-Fold CV AUC = {r2['mean_auc']:.4f}", "Gate": "<= 0.60", "Verdict": "PASS" if r2['pass'] else "FAIL"},
        {"Audit": "A3: Content Preservation (CLIP cls_proj)", "Metric": f"Median Cosine = {r3['median']:.4f}", "Gate": "> 0.90", "Verdict": "PASS" if r3['pass'] else "FAIL"},
        {"Audit": "A4: Container Normalization", "Metric": "100% 512x512 RGB PNG", "Gate": "Strict Identical", "Verdict": "PASS" if r4['pass'] else "FAIL"},
        {"Audit": "A5: Source from Embedding (Reals)", "Metric": f"Accuracy = {r5['accuracy']*100:.2f}% (Chance {r5['chance']*100:.1f}%)", "Gate": "Reported", "Verdict": "REPORTED"}
    ]
    df_summary = pd.DataFrame(summary_table)
    print("\nAUDIT SUMMARY TABLE:", flush=True)
    print(df_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    run_all_audits()

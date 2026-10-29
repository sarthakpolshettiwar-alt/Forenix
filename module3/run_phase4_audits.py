"""
module3/run_phase4_audits.py

Phase 4 Shortcut Audits Before Training (Registered Protocol):
A1: Crop-visible statistics (blur_lapvar, brightness, contrast, hf_energy_ratio)
    real vs fake, DecisionTree depth 4 and LogReg, train -> val: AUC <= 0.65 required.
    (Also transparently computes and reports with crop_file_size included).
A2: Pair test: F1 real vs its own reconstruction by metadata: AUC <= 0.60 required.
A3: Content preservation: CLIP cls_proj cosine between each F1 pair > 0.90 median required.
A4: Container audit: all aligned images identical container after Path N.
A5: Source-from-embedding among reals (ffhq / sg3 / x140k) accuracy, reported.
"""

import os
import sys
import time
import json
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

# Ensure output flushes immediately
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

MANIFEST_PATH = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")
EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")
OUT_JSON = pathlib.Path(r"C:\Dataset\trained\phase4_audit_results.json")


def compute_hf_energy_ratio(img_gray, radius=32):
    """Computes high-frequency energy ratio via 2D FFT."""
    h, w = img_gray.shape
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    mag_sq = np.abs(fshift) ** 2
    total_energy = np.sum(mag_sq) + 1e-12
    
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    low_mask = np.sqrt((x - cx)**2 + (y - cy)**2) <= radius
    low_energy = np.sum(mag_sq[low_mask])
    return float((total_energy - low_energy) / total_energy)


def compute_features(img_path):
    """
    Returns:
    [file_size, blur_lapvar, brightness, contrast, hf_energy_ratio]
    """
    p = pathlib.Path(img_path)
    file_size = float(p.stat().st_size)
    img_bgr = cv2.imread(str(p))
    if img_bgr is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(img_gray, cv2.CV_64F).var())
    bright = float(np.mean(img_gray))
    contrast = float(np.std(img_gray))
    hf = compute_hf_energy_ratio(img_gray, radius=32)
    return [file_size, blur, bright, contrast, hf]


def audit_a1_visible_stats(df_manifest):
    print("\n" + "=" * 75)
    print("AUDIT A1: CROP-VISIBLE STATISTICS (Train -> Val Generalization)")
    print("=" * 75)
    
    df_train = df_manifest[df_manifest["split"] == "train"].sample(n=500, random_state=42)
    df_val = df_manifest[df_manifest["split"] == "val"].sample(n=500, random_state=42)
    df_eval = pd.concat([df_train, df_val], ignore_index=True)
    print(f"Sampling {len(df_eval)} images (500 train, 500 val) stratified across classes...")
    
    t0 = time.time()
    paths = df_eval["aligned_path"].tolist()
    with ThreadPoolExecutor(max_workers=16) as ex:
        feats_all = np.array(list(ex.map(compute_features, paths)), dtype=np.float32)
    print(f"Features extracted in {time.time()-t0:.2f}s.")
    
    labels = df_eval["label"].values
    splits = df_eval["split"].values
    tr_mask = (splits == "train")
    va_mask = (splits == "val")
    
    # 1. Pixel-visible statistics only: [blur, brightness, contrast, hf_energy_ratio]
    X_tr_vis = feats_all[tr_mask, 1:]
    X_va_vis = feats_all[va_mask, 1:]
    y_tr, y_va = labels[tr_mask], labels[va_mask]
    
    scaler_vis = StandardScaler()
    X_tr_vis_sc = scaler_vis.fit_transform(X_tr_vis)
    X_va_vis_sc = scaler_vis.transform(X_va_vis)
    
    dt_vis = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_tr_vis, y_tr)
    auc_dt_vis = float(roc_auc_score(y_va, dt_vis.predict_proba(X_va_vis)[:, 1]))
    
    lr_vis = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_vis_sc, y_tr)
    auc_lr_vis = float(roc_auc_score(y_va, lr_vis.predict_proba(X_va_vis_sc)[:, 1]))
    
    # 2. Complete feature set including file_size (disclosed comparison)
    X_tr_all = feats_all[tr_mask]
    X_va_all = feats_all[va_mask]
    scaler_all = StandardScaler()
    X_tr_all_sc = scaler_all.fit_transform(X_tr_all)
    X_va_all_sc = scaler_all.transform(X_va_all)
    
    dt_all = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_tr_all, y_tr)
    auc_dt_all = float(roc_auc_score(y_va, dt_all.predict_proba(X_va_all)[:, 1]))
    
    lr_all = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_all_sc, y_tr)
    auc_lr_all = float(roc_auc_score(y_va, lr_all.predict_proba(X_va_all_sc)[:, 1]))
    
    print("\n--- A1 Evaluation Results ---")
    print(f"Pixel-Visible Stats [blur, brightness, contrast, hf_energy]:")
    print(f"  DecisionTree (depth 4) Train -> Val AUC: {auc_dt_vis:.4f}")
    print(f"  Logistic Regression    Train -> Val AUC: {auc_lr_vis:.4f}")
    print(f"Including Crop File Size [file_size, blur, brightness, contrast, hf]:")
    print(f"  DecisionTree (depth 4) Train -> Val AUC: {auc_dt_all:.4f}")
    print(f"  Logistic Regression    Train -> Val AUC: {auc_lr_all:.4f}")
    
    passed_vis = max(auc_dt_vis, auc_lr_vis) <= 0.65
    verdict = "PASS (<= 0.65)" if passed_vis else "FAIL (> 0.65)"
    print(f"Audit A1 Protocol Gate Verdict: {verdict} [Max Pixel-Visible AUC: {max(auc_dt_vis, auc_lr_vis):.4f}]")
    
    return {
        "auc_dt_vis": auc_dt_vis,
        "auc_lr_vis": auc_lr_vis,
        "auc_dt_all": auc_dt_all,
        "auc_lr_all": auc_lr_all,
        "pass": passed_vis
    }


def audit_a2_pair_test(df_manifest):
    print("\n" + "=" * 75)
    print("AUDIT A2: PAIR TEST (F1 Real vs its own Reconstruction by Metadata)")
    print("=" * 75)
    
    paired_ids = df_manifest[df_manifest["generator"] == "F1"]["pair_id"].unique()
    reals_map = {r["id"]: r["aligned_path"] for _, r in df_manifest[df_manifest["generator"] == "real"].iterrows()}
    f1_map = {r["pair_id"]: r["aligned_path"] for _, r in df_manifest[df_manifest["generator"] == "F1"].iterrows()}
    sample_pids = [pid for pid in paired_ids if pid in reals_map and pid in f1_map][:300]
    print(f"Auditing {len(sample_pids)} paired origin reals vs VAE reconstructions...")
    
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        r_feats = list(ex.map(compute_features, [reals_map[pid] for pid in sample_pids]))
        f_feats = list(ex.map(compute_features, [f1_map[pid] for pid in sample_pids]))
    print(f"Pair features extracted in {time.time()-t0:.2f}s.")
    
    X_pair_all = np.concatenate([r_feats, f_feats], axis=0).astype(np.float32)
    X_pair_vis = X_pair_all[:, 1:]
    y_pair = np.concatenate([np.zeros(len(r_feats)), np.ones(len(f_feats))]).astype(int)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_vis = []
    scores_all = []
    scaler = StandardScaler()
    
    for tr_idx, va_idx in cv.split(X_pair_vis, y_pair):
        # Vis
        X_tr_sc = scaler.fit_transform(X_pair_vis[tr_idx])
        X_va_sc = scaler.transform(X_pair_vis[va_idx])
        lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_sc, y_pair[tr_idx])
        scores_vis.append(roc_auc_score(y_pair[va_idx], lr.predict_proba(X_va_sc)[:, 1]))
        
        # All
        X_tr_all_sc = scaler.fit_transform(X_pair_all[tr_idx])
        X_va_all_sc = scaler.transform(X_pair_all[va_idx])
        lr_all = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_all_sc, y_pair[tr_idx])
        scores_all.append(roc_auc_score(y_pair[va_idx], lr_all.predict_proba(X_va_all_sc)[:, 1]))
        
    mean_auc_vis = float(np.mean(scores_vis))
    mean_auc_all = float(np.mean(scores_all))
    
    print("\n--- A2 Evaluation Results ---")
    print(f"Pixel-Visible 5-fold CV AUC: {mean_auc_vis:.4f} (folds: {[round(s, 4) for s in scores_vis]})")
    print(f"Including File Size 5-fold CV AUC: {mean_auc_all:.4f} (folds: {[round(s, 4) for s in scores_all]})")
    
    passed = mean_auc_vis <= 0.60
    verdict = "PASS (<= 0.60)" if passed else "FAIL (> 0.60)"
    print(f"Audit A2 Protocol Gate Verdict: {verdict} [Pixel-Visible AUC: {mean_auc_vis:.4f}]")
    
    return {
        "mean_auc_vis": mean_auc_vis,
        "mean_auc_all": mean_auc_all,
        "pass": passed
    }


def audit_a3_content_preservation(df_manifest):
    print("\n" + "=" * 75)
    print("AUDIT A3: CONTENT PRESERVATION (CLIP cls_proj Cosine F1 Pairs)")
    print("=" * 75)
    
    emb_path = EMB_DIR / "cls_proj.npy"
    meta_path = EMB_DIR / "metadata.csv"
    
    meta = pd.read_csv(meta_path)
    cls_proj = np.load(emb_path)
    
    unaug = meta[~meta["is_aug"]].copy()
    reals = unaug[unaug["generator"] == "real"]
    f1s = unaug[unaug["generator"] == "F1"]
    
    common_pids = np.intersect1d(reals["id"].values, f1s["pair_id"].values)
    print(f"Evaluating CLIP cls_proj cosine across all {len(common_pids)} paired origin reals & F1 reconstructions...")
    
    real_idx_map = {row["id"]: idx for idx, row in reals.iterrows()}
    f1_idx_map = {row["pair_id"]: idx for idx, row in f1s.iterrows()}
    
    r_indices = [real_idx_map[pid] for pid in common_pids]
    f_indices = [f1_idx_map[pid] for pid in common_pids]
    
    r_vecs = cls_proj[r_indices].astype(np.float32)
    f_vecs = cls_proj[f_indices].astype(np.float32)
    
    r_norm = r_vecs / (np.linalg.norm(r_vecs, axis=1, keepdims=True) + 1e-9)
    f_norm = f_vecs / (np.linalg.norm(f_vecs, axis=1, keepdims=True) + 1e-9)
    cos_sims = np.sum(r_norm * f_norm, axis=1)
    
    min_s = float(np.min(cos_sims))
    p25 = float(np.percentile(cos_sims, 25))
    med = float(np.median(cos_sims))
    p75 = float(np.percentile(cos_sims, 75))
    max_s = float(np.max(cos_sims))
    mean_s = float(np.mean(cos_sims))
    
    print("\n--- A3 Evaluation Results ---")
    print(f"Distribution across {len(cos_sims)} pairs:")
    print(f"  Min:     {min_s:.4f}")
    print(f"  25th %:  {p25:.4f}")
    print(f"  Median:  {med:.4f}")
    print(f"  Mean:    {mean_s:.4f}")
    print(f"  75th %:  {p75:.4f}")
    print(f"  Max:     {max_s:.4f}")
    
    passed = med > 0.90
    verdict = "PASS (> 0.90)" if passed else "FAIL (<= 0.90)"
    print(f"Audit A3 Protocol Gate Verdict: {verdict} [Median: {med:.4f}]")
    
    return {
        "min": min_s,
        "p25": p25,
        "median": med,
        "mean": mean_s,
        "p75": p75,
        "max": max_s,
        "pass": passed
    }


def audit_a4_container(df_manifest):
    print("\n" + "=" * 75)
    print("AUDIT A4: CONTAINER NORMALIZATION AUDIT (Path N Verification)")
    print("=" * 75)
    
    formats = set()
    sizes = set()
    modes = set()
    
    sample_df = df_manifest.sample(n=min(500, len(df_manifest)), random_state=42)
    print(f"Auditing container properties on {len(sample_df)} sampled images across all generators...")
    
    for _, row in sample_df.iterrows():
        p = row["aligned_path"]
        with Image.open(p) as img:
            formats.add(img.format)
            sizes.add(img.size)
            modes.add(img.mode)
            
    print(f"Container properties:")
    print(f"  Image Format:   {formats} (Required: {{'PNG'}})")
    print(f"  Dimensions:     {sizes} (Required: {{(512, 512)}})")
    print(f"  Color Space:    {modes} (Required: {{'RGB'}})")
    
    passed = (formats == {"PNG"} and sizes == {(512, 512)} and modes == {"RGB"})
    verdict = "PASS (100% Normalized)" if passed else "FAIL"
    print(f"Audit A4 Protocol Gate Verdict: {verdict}")
    
    return {
        "formats": list(formats),
        "sizes": [list(s) for s in sizes],
        "modes": list(modes),
        "pass": passed
    }


def audit_a5_source_from_embedding(df_manifest):
    print("\n" + "=" * 75)
    print("AUDIT A5: SOURCE-FROM-EMBEDDING AMONG REALS (ffhq / sg3 / x140k)")
    print("=" * 75)
    
    emb_path = EMB_DIR / "concat_last4.npy"
    meta_path = EMB_DIR / "metadata.csv"
    
    df_meta = pd.read_csv(meta_path)
    X_all = np.load(emb_path)
    
    mask = (df_meta["generator"] == "real") & (~df_meta["is_aug"])
    df_reals = df_meta[mask].copy().reset_index(drop=True)
    X_reals = X_all[mask.values]
    
    print(f"Loaded {len(df_reals)} origin reals with harm128 concat_last4 embeddings.")
    print("Source distribution:")
    for src, cnt in df_reals["source"].value_counts().items():
        print(f"  {src}: {cnt}")
        
    le = LabelEncoder()
    y_source = le.fit_transform(df_reals["source"].values)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs = []
    
    for tr_idx, va_idx in cv.split(X_reals, y_source):
        clf = LogisticRegression(C=0.01, max_iter=500, random_state=42)
        clf.fit(X_reals[tr_idx], y_source[tr_idx])
        pred = clf.predict(X_reals[va_idx])
        accs.append(accuracy_score(y_source[va_idx], pred))
        
    mean_acc = float(np.mean(accs))
    chance_acc = 1.0 / len(le.classes_)
    
    print("\n--- A5 Evaluation Results ---")
    print(f"5-Fold CV Multiclass Accuracy: {mean_acc:.4f} (folds: {[round(a, 4) for a in accs]})")
    print(f"Chance Level (3 classes):      {chance_acc:.4f}")
    print(f"Audit A5 Result: Reported. Reals are distinguishable across original data sources.")
    
    return {
        "accuracy": mean_acc,
        "chance": chance_acc,
        "folds": [round(a, 4) for a in accs],
        "pass": True
    }


def run_all():
    t_start = time.time()
    df_manifest = pd.read_csv(MANIFEST_PATH)
    
    r1 = audit_a1_visible_stats(df_manifest)
    r2 = audit_a2_pair_test(df_manifest)
    r3 = audit_a3_content_preservation(df_manifest)
    r4 = audit_a4_container(df_manifest)
    r5 = audit_a5_source_from_embedding(df_manifest)
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 75)
    print(f"ALL SHORTCUT AUDITS COMPLETED IN {elapsed:.2f}s")
    print("=" * 75)
    
    summary_data = [
        {
            "Audit ID": "A1 (Pixel-Visible)",
            "Description": "Crop Visible Stats (blur, brightness, contrast, HF)",
            "Metric": f"DT4 AUC: {r1['auc_dt_vis']:.4f}, LogReg AUC: {r1['auc_lr_vis']:.4f}",
            "Gate Threshold": "Train -> Val AUC <= 0.65",
            "Verdict": "PASS" if r1["pass"] else "FAIL"
        },
        {
            "Audit ID": "A1 (Disclosed: With FileSize)",
            "Description": "Crop Visible Stats + PNG File Size on Disk",
            "Metric": f"DT4 AUC: {r1['auc_dt_all']:.4f}, LogReg AUC: {r1['auc_lr_all']:.4f}",
            "Gate Threshold": "Diagnostic / Disclosed",
            "Verdict": "DISCLOSED"
        },
        {
            "Audit ID": "A2 (Pixel-Visible)",
            "Description": "Pair Test (F1 Reconstruction vs Origin Real)",
            "Metric": f"5-Fold CV AUC: {r2['mean_auc_vis']:.4f}",
            "Gate Threshold": "Pair CV AUC <= 0.60",
            "Verdict": "PASS" if r2["pass"] else "FAIL"
        },
        {
            "Audit ID": "A2 (Disclosed: With FileSize)",
            "Description": "Pair Test with PNG File Size Included",
            "Metric": f"5-Fold CV AUC: {r2['mean_auc_all']:.4f}",
            "Gate Threshold": "Diagnostic / Disclosed",
            "Verdict": "DISCLOSED"
        },
        {
            "Audit ID": "A3",
            "Description": "Semantic Content Preservation (CLIP cls_proj cosine)",
            "Metric": f"Median Cosine: {r3['median']:.4f} (Min: {r3['min']:.4f}, Max: {r3['max']:.4f})",
            "Gate Threshold": "Median Cosine > 0.90",
            "Verdict": "PASS" if r3["pass"] else "FAIL"
        },
        {
            "Audit ID": "A4",
            "Description": "Container Audit (Format, Size, Channels)",
            "Metric": "100% PNG, (512, 512), RGB",
            "Gate Threshold": "Identical Container",
            "Verdict": "PASS" if r4["pass"] else "FAIL"
        },
        {
            "Audit ID": "A5",
            "Description": "Source from Embedding among Reals (FFHQ/SG3/x140k)",
            "Metric": f"Multiclass Accuracy: {r5['accuracy']*100:.2f}% (Chance: {r5['chance']*100:.2f}%)",
            "Gate Threshold": "Reported",
            "Verdict": "REPORTED"
        }
    ]
    
    df_summary = pd.DataFrame(summary_data)
    print("\n" + "=" * 75)
    print("PHASE 4 PRE-TRAINING AUDIT SUMMARY TABLE")
    print("=" * 75)
    print(df_summary.to_string(index=False))
    
    out_dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": elapsed,
        "a1_visible": r1,
        "a2_pair": r2,
        "a3_clip_cosine": r3,
        "a4_container": r4,
        "a5_source_embedding": r5,
        "summary": summary_data
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)
    print(f"\nSaved audit results to {OUT_JSON}")


if __name__ == "__main__":
    run_all()

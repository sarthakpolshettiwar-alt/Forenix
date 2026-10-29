"""
module3/audit_harm128_shortcut.py

Direct test of file-size and visible shortcuts on WHAT THE MODEL SEES:
Harm128 pipeline:
512x512 PNG -> resize 128x128 -> JPEG Q=90 in BytesIO -> resize 224x224
Features:
- byte size of the 128x128 JPEG Q90 buffer
- Laplacian variance of the final 224x224 crop
- Mean pixel intensity of the final 224x224 crop

Audits:
- A1: Train -> Val generalization (DT depth 4 and LogReg). Gate: AUC <= 0.65.
- A2: Paired CV (F1 real vs its own reconstruction). Gate: AUC <= 0.60.
"""

import io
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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Ensure output flushes immediately
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

MANIFEST_PATH = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")
OUT_JSON = pathlib.Path(r"C:\Dataset\trained\harm128_shortcut_audit.json")


def harm128_stats(img_path):
    """
    Computes exact harm128 pipeline features:
    [jpeg_q90_buffer_bytes, lap_var_224, mean_224]
    """
    p = pathlib.Path(img_path)
    with Image.open(p) as im:
        im_rgb = im.convert("RGB")
        im_128 = im_rgb.resize((128, 128), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im_128.save(buf, format="JPEG", quality=90, subsampling=2)
        buf_size = float(buf.tell())
        buf.seek(0)
        im_q90 = Image.open(buf)
        im_224 = im_q90.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.array(im_224)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean = float(np.mean(gray))
        return [buf_size, lap, mean]


def run_audit():
    print("=" * 75)
    print("HARM128 DIRECT SHORTCUT AUDIT ON WHAT THE MODEL SEES (2,000 IMAGES)")
    print("=" * 75)
    
    df_manifest = pd.read_csv(MANIFEST_PATH)
    
    # Construct a stratified sample of exactly 2,000 aligned images:
    # 1. 500 paired reals and their 500 F1 reconstructions (1,000 paired images for A2)
    #    Sampled across train and val splits so they also populate A1
    paired_ids = df_manifest[df_manifest["generator"] == "F1"]["pair_id"].unique()
    reals_map = df_manifest[df_manifest["generator"] == "real"].set_index("id")
    f1_map = df_manifest[df_manifest["generator"] == "F1"].set_index("pair_id")
    
    common_pids = np.array([pid for pid in paired_ids if pid in reals_map.index and pid in f1_map.index])
    rng = np.random.default_rng(42)
    selected_pids = rng.choice(common_pids, size=500, replace=False)
    
    df_pairs_real = reals_map.loc[selected_pids].reset_index()
    df_pairs_f1 = f1_map.loc[selected_pids].reset_index()
    
    # 2. 500 F2 images (SD-Turbo text-to-image)
    df_f2 = df_manifest[df_manifest["generator"] == "F2"].sample(n=500, random_state=42)
    
    # 3. 500 F3 images (SD1.5 held-out text-to-image)
    df_f3 = df_manifest[df_manifest["generator"] == "F3"].sample(n=500, random_state=42)
    
    # Combine into exactly 2,000 stratified images
    df_sample = pd.concat([df_pairs_real, df_pairs_f1, df_f2, df_f3], ignore_index=True)
    print(f"Stratified sample assembled: {len(df_sample)} images across (reals, F1, F2, F3):")
    print(df_sample.groupby(["generator", "split"]).size())
    
    # Feature extraction via ThreadPoolExecutor
    t0 = time.time()
    paths = df_sample["aligned_path"].tolist()
    with ThreadPoolExecutor(max_workers=20) as ex:
        feats_all = np.array(list(ex.map(harm128_stats, paths)), dtype=np.float32)
    print(f"\nExtracted harm128 features for {len(paths)} images in {time.time()-t0:.2f}s.")
    
    df_sample["buf_size"] = feats_all[:, 0]
    df_sample["lap_var"] = feats_all[:, 1]
    df_sample["mean_val"] = feats_all[:, 2]
    
    print("\n--- Feature Distributions by Generator (Mean +/- Std) ---")
    for gen, grp in df_sample.groupby("generator"):
        print(f"  {gen:6s}: JPEG Buffer = {grp['buf_size'].mean():.1f} +/- {grp['buf_size'].std():.1f} bytes | "
              f"LapVar = {grp['lap_var'].mean():.2f} +/- {grp['lap_var'].std():.2f} | "
              f"Mean = {grp['mean_val'].mean():.2f} +/- {grp['mean_val'].std():.2f}")
        
    # -------------------------------------------------------------------------
    # AUDIT A1: Train -> Val Generalization
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("AUDIT A1: TRAIN -> VAL GENERALIZATION (Harm128 Features)")
    print("=" * 75)
    
    df_tv = df_sample[df_sample["split"].isin(["train", "val"])].copy()
    print(f"A1 Train/Val slice: {len(df_tv)} images ({len(df_tv[df_tv['split']=='train'])} train, {len(df_tv[df_tv['split']=='val'])} val)")
    print(df_tv.groupby(["split", "generator"]).size())
    
    X_tr = df_tv[df_tv["split"] == "train"][["buf_size", "lap_var", "mean_val"]].values
    y_tr = df_tv[df_tv["split"] == "train"]["label"].values
    X_va = df_tv[df_tv["split"] == "val"][["buf_size", "lap_var", "mean_val"]].values
    y_va = df_tv[df_tv["split"] == "val"]["label"].values
    
    # Univariate AUCs on val
    names = ["jpeg_q90_buffer_bytes", "lap_var_224", "mean_224"]
    for i, name in enumerate(names):
        auc = roc_auc_score(y_va, X_va[:, i])
        print(f"  {name:25s}: Val AUC = {auc:.4f} (directed = {max(auc, 1-auc):.4f})")
        
    # DecisionTree depth 4
    dt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_tr, y_tr)
    auc_dt = float(roc_auc_score(y_va, dt.predict_proba(X_va)[:, 1]))
    
    # Logistic Regression
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_va_sc = scaler.transform(X_va)
    lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_sc, y_tr)
    auc_lr = float(roc_auc_score(y_va, lr.predict_proba(X_va_sc)[:, 1]))
    
    max_a1_auc = max(auc_dt, auc_lr)
    passed_a1 = max_a1_auc <= 0.65
    verdict_a1 = "PASS (<= 0.65)" if passed_a1 else "FAIL (> 0.65)"
    print(f"\nDecisionTree (depth 4) Train -> Val AUC: {auc_dt:.4f}")
    print(f"Logistic Regression    Train -> Val AUC: {auc_lr:.4f}")
    print(f"Audit A1 Verdict: {verdict_a1} [Max AUC: {max_a1_auc:.4f}]")
    
    # -------------------------------------------------------------------------
    # AUDIT A2: Paired CV (F1 real vs its own reconstruction)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("AUDIT A2: PAIRED TEST (Origin Real vs Matched F1 Reconstruction)")
    print("=" * 75)
    
    df_pairs = pd.concat([df_pairs_real, df_pairs_f1], ignore_index=True)
    # Extract features for these paired rows
    X_pair = df_pairs.apply(lambda r: [df_sample.loc[df_sample["aligned_path"]==r["aligned_path"], c].values[0] for c in ["buf_size", "lap_var", "mean_val"]], axis=1)
    X_pair = np.array(X_pair.tolist(), dtype=np.float32)
    y_pair = df_pairs["label"].values
    
    print(f"Paired slice: {len(X_pair)} images (500 reals vs 500 matched F1 reconstructions)")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores_pair = []
    for tr_idx, va_idx in cv.split(X_pair, y_pair):
        X_tr_sc = scaler.fit_transform(X_pair[tr_idx])
        X_va_sc = scaler.transform(X_pair[va_idx])
        clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_sc, y_pair[tr_idx])
        scores_pair.append(roc_auc_score(y_pair[va_idx], clf.predict_proba(X_va_sc)[:, 1]))
        
    mean_a2_auc = float(np.mean(scores_pair))
    passed_a2 = mean_a2_auc <= 0.60
    verdict_a2 = "PASS (<= 0.60)" if passed_a2 else "FAIL (> 0.60)"
    print(f"5-Fold CV AUC: {mean_a2_auc:.4f} (folds: {[round(s, 4) for s in scores_pair]})")
    print(f"Audit A2 Verdict: {verdict_a2}")
    
    # Summary JSON
    res = {
        "audit_a1": {
            "dt_depth4_auc": auc_dt,
            "logreg_auc": auc_lr,
            "max_auc": max_a1_auc,
            "pass": passed_a1,
            "gate": "<= 0.65"
        },
        "audit_a2": {
            "paired_cv_auc": mean_a2_auc,
            "folds": [round(s, 4) for s in scores_pair],
            "pass": passed_a2,
            "gate": "<= 0.60"
        },
        "univariate_val_aucs": {name: float(roc_auc_score(y_va, X_va[:, i])) for i, name in enumerate(names)}
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved harm128 audit results to {OUT_JSON}")
    
    print("\n" + "=" * 75)
    print("HARM128 AUDIT RESULTS SUMMARY TABLE")
    print("=" * 75)
    table = [
        {"Test": "A1: Harm128 Pipeline (Train -> Val)", "Metric": f"DT4: {auc_dt:.4f}, LogReg: {auc_lr:.4f}", "Gate": "<= 0.65", "Verdict": "PASS" if passed_a1 else "FAIL"},
        {"Test": "A2: Harm128 Pipeline Pair Test", "Metric": f"5-Fold CV AUC: {mean_a2_auc:.4f}", "Gate": "<= 0.60", "Verdict": "PASS" if passed_a2 else "FAIL"}
    ]
    print(pd.DataFrame(table).to_string(index=False))
    
    if not passed_a1 or not passed_a2:
        raise RuntimeError("Harm128 shortcut audit gate exceeded!")


if __name__ == "__main__":
    run_audit()

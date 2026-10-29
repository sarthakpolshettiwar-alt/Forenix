"""
module3/per_generator_shortcut_audit.py

Per-Generator Shortcut Audit (Before Training):
Features (from actual harm128 pipeline):
- jpeg_q90_buffer_bytes (byte size of the 128x128 JPEG Q90 buffer)
- lap_var_224 (Laplacian variance of the 224x224 crop)
- mean_224 (Mean pixel intensity of the 224x224 crop)
- std_224 (Std dev of pixel intensity of the 224x224 crop)
- hf_energy_ratio (FFT high-frequency energy ratio of the 224x224 crop)

Evaluations:
1. Real vs F1: Train split -> Val split (DT depth 4, LogReg)
2. Real vs F2: Train split -> Val split (DT depth 4, LogReg)
3. Real vs F3:
   - Model trained on (F1 + F2) vs Real applied to F3 vs Real
   - Model trained on F2 vs Real applied to F3 vs Real

Rule: if any generator's pixel-visible AUC > 0.70, STOP and report.
Saves results to C:\\Dataset\\trained\\step7_protocol_addendum1.json.
"""

import io
import os
import sys
import time
import json
import hashlib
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

# Line buffering
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

MANIFEST_PATH = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")
OUT_JSON = pathlib.Path(r"C:\Dataset\trained\step7_protocol_addendum1.json")


def compute_hf_energy_ratio(img_gray, radius=16):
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


def harm128_features(img_path):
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
        std = float(np.std(gray))
        hf = compute_hf_energy_ratio(gray, radius=16)
        return [buf_size, lap, mean, std, hf]


def run_audit():
    print("=" * 75)
    print("PER-GENERATOR SHORTCUT AUDIT ON WHAT THE MODEL SEES (PHASE 4 ADDENDUM)")
    print("=" * 75)
    
    df_manifest = pd.read_csv(MANIFEST_PATH)
    
    # 1. Sample at least 1,500 images per source
    reals = df_manifest[df_manifest["generator"] == "real"].sample(n=1500, random_state=42).reset_index(drop=True)
    f1s = df_manifest[df_manifest["generator"] == "F1"].sample(n=1500, random_state=42).reset_index(drop=True)
    f2s = df_manifest[df_manifest["generator"] == "F2"].reset_index(drop=True)  # 1,469 total
    f3s = df_manifest[df_manifest["generator"] == "F3"].reset_index(drop=True)  # 1,435 total
    
    df_sample = pd.concat([reals, f1s, f2s, f3s], ignore_index=True)
    print(f"Sampled {len(df_sample)} images across generators:")
    print(df_sample.groupby(["generator", "split"]).size())
    
    t0 = time.time()
    paths = df_sample["aligned_path"].tolist()
    with ThreadPoolExecutor(max_workers=20) as ex:
        feats_all = np.array(list(ex.map(harm128_features, paths)), dtype=np.float32)
    print(f"Computed harm128 features for {len(paths)} images in {time.time()-t0:.2f}s.")
    
    feature_cols = ["jpeg_q90_buffer_bytes", "lap_var_224", "mean_224", "std_224", "hf_energy_ratio"]
    for i, col in enumerate(feature_cols):
        df_sample[col] = feats_all[:, i]
        
    print("\n--- Feature Summary by Generator (Mean +/- Std) ---")
    for gen, grp in df_sample.groupby("generator"):
        print(f"  {gen:6s}: Buffer = {grp['jpeg_q90_buffer_bytes'].mean():.1f} B | "
              f"LapVar = {grp['lap_var_224'].mean():.2f} | "
              f"Mean = {grp['mean_224'].mean():.2f} | "
              f"Std = {grp['std_224'].mean():.2f} | "
              f"HF = {grp['hf_energy_ratio'].mean():.4f}")
        
    # Helper for evaluating pair
    def eval_pair(df_sub):
        tr = df_sub[df_sub["split"] == "train"]
        va = df_sub[df_sub["split"] == "val"]
        X_tr = tr[feature_cols].values
        y_tr = tr["label"].values
        X_va = va[feature_cols].values
        y_va = va["label"].values
        
        # DT4
        dt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_tr, y_tr)
        auc_dt = float(roc_auc_score(y_va, dt.predict_proba(X_va)[:, 1]))
        
        # LogReg
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_va_sc = scaler.transform(X_va)
        lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_sc, y_tr)
        auc_lr = float(roc_auc_score(y_va, lr.predict_proba(X_va_sc)[:, 1]))
        
        max_auc = max(auc_dt, auc_lr)
        return {"auc_dt": auc_dt, "auc_lr": auc_lr, "max_auc": max_auc, "dt": dt, "lr": lr, "scaler": scaler}

    # 1. Real vs F1
    df_f1_pair = df_sample[df_sample["generator"].isin(["real", "F1"])].copy()
    r_f1 = eval_pair(df_f1_pair)
    print("\n1. REAL vs F1 (Train -> Val Generalization):")
    print(f"   DecisionTree (depth 4) AUC: {r_f1['auc_dt']:.4f}")
    print(f"   Logistic Regression    AUC: {r_f1['auc_lr']:.4f}")
    print(f"   Max AUC: {r_f1['max_auc']:.4f} (Gate: <= 0.70)")
    
    # 2. Real vs F2
    df_f2_pair = df_sample[df_sample["generator"].isin(["real", "F2"])].copy()
    r_f2 = eval_pair(df_f2_pair)
    print("\n2. REAL vs F2 (Train -> Val Generalization):")
    print(f"   DecisionTree (depth 4) AUC: {r_f2['auc_dt']:.4f}")
    print(f"   Logistic Regression    AUC: {r_f2['auc_lr']:.4f}")
    print(f"   Max AUC: {r_f2['max_auc']:.4f} (Gate: <= 0.70)")
    
    # 3. Real vs F3 (Held-Out Generator evaluation)
    df_test_reals = df_manifest[(df_manifest["generator"] == "real") & (df_manifest["split"] == "aligned_test")].copy().reset_index(drop=True)
    with ThreadPoolExecutor(max_workers=20) as ex:
        feats_test_reals = np.array(list(ex.map(harm128_features, df_test_reals["aligned_path"])), dtype=np.float32)
    for i, col in enumerate(feature_cols):
        df_test_reals[col] = feats_test_reals[:, i]
        
    df_f3_from_sample = df_sample[df_sample["generator"] == "F3"].copy().reset_index(drop=True)
    df_f3_eval = pd.concat([df_test_reals, df_f3_from_sample], ignore_index=True)
    X_f3_test = df_f3_eval[feature_cols].values
    y_f3_test = df_f3_eval["label"].values
    
    # Model A: Trained on (F1 + F2) vs Real shortcuts
    df_f12_train = df_sample[(df_sample["generator"].isin(["real", "F1", "F2"])) & (df_sample["split"] == "train")].copy()
    scaler_f12 = StandardScaler()
    X_tr_f12 = scaler_f12.fit_transform(df_f12_train[feature_cols].values)
    y_tr_f12 = df_f12_train["label"].values
    
    lr_f12 = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_f12, y_tr_f12)
    dt_f12 = DecisionTreeClassifier(max_depth=4, random_state=42).fit(df_f12_train[feature_cols].values, y_tr_f12)
    
    auc_f3_from_f12_lr = float(roc_auc_score(y_f3_test, lr_f12.predict_proba(scaler_f12.transform(X_f3_test))[:, 1]))
    auc_f3_from_f12_dt = float(roc_auc_score(y_f3_test, dt_f12.predict_proba(X_f3_test)[:, 1]))
    
    # Model B: Trained on F2 vs Real shortcuts applied to F3 vs Real
    auc_f3_from_f2_lr = float(roc_auc_score(y_f3_test, r_f2["lr"].predict_proba(r_f2["scaler"].transform(X_f3_test))[:, 1]))
    auc_f3_from_f2_dt = float(roc_auc_score(y_f3_test, r_f2["dt"].predict_proba(X_f3_test)[:, 1]))
    
    print("\n3. REAL vs F3 (Transfer of Shortcut Models to Held-Out SD1.5):")
    print(f"   Model trained on (F1 + F2) vs Real -> Applied to F3 vs Real:")
    print(f"     DecisionTree (depth 4) AUC: {auc_f3_from_f12_dt:.4f}")
    print(f"     Logistic Regression    AUC: {auc_f3_from_f12_lr:.4f}")
    print(f"   Model trained on F2 vs Real -> Applied to F3 vs Real:")
    print(f"     DecisionTree (depth 4) AUC: {auc_f3_from_f2_dt:.4f}")
    print(f"     Logistic Regression    AUC: {auc_f3_from_f2_lr:.4f}")
    
    max_f1 = r_f1["max_auc"]
    max_f2 = r_f2["max_auc"]
    max_f3_f12 = max(auc_f3_from_f12_dt, auc_f3_from_f12_lr)
    max_f3_f2 = max(auc_f3_from_f2_dt, auc_f3_from_f2_lr)
    
    passed_all = (max_f1 <= 0.70) and (max_f2 <= 0.70) and (max_f3_f12 <= 0.70) and (max_f3_f2 <= 0.70)
    
    print("\n" + "=" * 75)
    print("PER-GENERATOR SHORTCUT AUDIT SUMMARY TABLE")
    print("=" * 75)
    table = [
        {"Comparison": "Real vs F1 (VAE Reconstruction)", "Train -> Val DT4": f"{r_f1['auc_dt']:.4f}", "Train -> Val LogReg": f"{r_f1['auc_lr']:.4f}", "Max AUC": f"{max_f1:.4f}", "Gate": "<= 0.70", "Verdict": "PASS" if max_f1 <= 0.70 else "FAIL"},
        {"Comparison": "Real vs F2 (SD-Turbo T2I)", "Train -> Val DT4": f"{r_f2['auc_dt']:.4f}", "Train -> Val LogReg": f"{r_f2['auc_lr']:.4f}", "Max AUC": f"{max_f2:.4f}", "Gate": "<= 0.70", "Verdict": "PASS" if max_f2 <= 0.70 else "FAIL"},
        {"Comparison": "Real vs F3 (from F1+F2 model)", "Applied DT4": f"{auc_f3_from_f12_dt:.4f}", "Applied LogReg": f"{auc_f3_from_f12_lr:.4f}", "Max AUC": f"{max_f3_f12:.4f}", "Gate": "<= 0.70", "Verdict": "PASS" if max_f3_f12 <= 0.70 else "FAIL"},
        {"Comparison": "Real vs F3 (from F2 model)", "Applied DT4": f"{auc_f3_from_f2_dt:.4f}", "Applied LogReg": f"{auc_f3_from_f2_lr:.4f}", "Max AUC": f"{max_f3_f2:.4f}", "Gate": "<= 0.70", "Verdict": "PASS" if max_f3_f2 <= 0.70 else "FAIL"}
    ]
    df_table = pd.DataFrame(table)
    print(df_table.to_string(index=False))
    
    out_dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "features": feature_cols,
        "sample_counts": {
            "reals": len(reals),
            "f1": len(f1s),
            "f2": len(f2s),
            "f3": len(f3s),
            "test_reals": len(df_test_reals)
        },
        "real_vs_f1": {"dt4_auc": r_f1["auc_dt"], "lr_auc": r_f1["auc_lr"], "max_auc": max_f1, "pass": max_f1 <= 0.70},
        "real_vs_f2": {"dt4_auc": r_f2["auc_dt"], "lr_auc": r_f2["auc_lr"], "max_auc": max_f2, "pass": max_f2 <= 0.70},
        "real_vs_f3_from_f12": {"dt4_auc": auc_f3_from_f12_dt, "lr_auc": auc_f3_from_f12_lr, "max_auc": max_f3_f12, "pass": max_f3_f12 <= 0.70},
        "real_vs_f3_from_f2": {"dt4_auc": auc_f3_from_f2_dt, "lr_auc": auc_f3_from_f2_lr, "max_auc": max_f3_f2, "pass": max_f3_f2 <= 0.70},
        "gate_threshold": "<= 0.70",
        "passed_all": passed_all
    }
    
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)
    new_hash = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"\nSaved addendum to {OUT_JSON}")
    print(f"step7_protocol_addendum1.json SHA256: {new_hash}")


if __name__ == "__main__":
    run_audit()

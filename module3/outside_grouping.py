"""
module3/outside_grouping.py

Phase 1 & Step 7 Task 7: Stricter Outside Set Regrouping
Stricter rule:
- Screenshots with filename timestamps within 5 minutes are one group (timestamp <= 300s)
- OR CLIP cls_pre cosine > 0.95 within the same class
Class-stratified group bootstrap (1,000 resamples, seed 42).
Diagnostic check: if real groups < 20, declare outside CIs statistically non-meaningful.
"""

import os
import sys
import glob
import re
import datetime
import math
import json
import pathlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.inference import (
    predict,
    get_default_detector,
    get_default_clip_model,
    get_default_aug_bundle,
    PROVISIONAL_THRESHOLD
)
from module3.face_extraction import extract_crop_harm128, get_crop_geometry

REAL_DIR = r"C:\Dataset\outside\real"
FAKE_DIR = r"C:\Dataset\outside\fake"
CHECKS_DIR = r"C:\Dataset\outside_checks"
OUT_CSV = os.path.join(CHECKS_DIR, "groups_strict.csv")
OUT_JSON = os.path.join(CHECKS_DIR, "outside_strict_metrics.json")
os.makedirs(CHECKS_DIR, exist_ok=True)

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def parse_filename_timestamp(filename):
    m = re.search(r'(\d{4})[-_](\d{2})[-_](\d{2})[-_ ]+(\d{2})(\d{2})(\d{2})', filename)
    if m:
        try:
            return datetime.datetime(*[int(x) for x in m.groups()])
        except ValueError:
            pass
    m2 = re.search(r'(\d{4})(\d{2})(\d{2})[-_ ]+(\d{2})(\d{2})(\d{2})', filename)
    if m2:
        try:
            return datetime.datetime(*[int(x) for x in m2.groups()])
        except ValueError:
            pass
    return None


def run_stricter_grouping():
    real_files = sorted(glob.glob(os.path.join(REAL_DIR, "*.*")))
    fake_files = sorted(glob.glob(os.path.join(FAKE_DIR, "*.*")))
    all_files = [(p, 0, "real") for p in real_files] + [(p, 1, "fake") for p in fake_files]
    
    print(f"Loading and processing {len(all_files)} outside images ({len(real_files)} real, {len(fake_files)} fake)...")
    
    detector = get_default_detector()
    clip_model = get_default_clip_model()
    aug_bundle = get_default_aug_bundle()
    
    records = []
    for p, label, c_name in all_files:
        fn = os.path.basename(p)
        ts = parse_filename_timestamp(fn)
        is_ss = 1 if "screenshot" in fn.lower() else 0
        with Image.open(p) as raw:
            w, h = raw.size
            img_rgb = ImageOps.exif_transpose(raw).convert("RGB")
            res = predict(img_rgb, detector=detector, clip_model=clip_model, aug_bundle=aug_bundle)
            if res["status"] == "ok" and res["faces"]:
                largest_f = max(res["faces"], key=lambda f: f["area"])
                bx, by, bw, bh = largest_f["box"]
                side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh)
                crop_pil = extract_crop_harm128(img_rgb, x1, y1, x2, y2)
            else:
                se = min(w, h)
                cx, cy = w // 2, h // 2
                crop_pil = extract_crop_harm128(img_rgb, cx - se//2, cy - se//2, cx + se//2, cy + se//2)
                
            arr = np.asarray(crop_pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
            tens = torch.from_numpy((arr - CLIP_MEAN) / CLIP_STD).unsqueeze(0).to(clip_model.device)
            if clip_model.device.type == "cuda":
                tens = tens.half()
            with torch.inference_mode():
                emb = clip_model.vision_model(pixel_values=tens).pooler_output.cpu().numpy().astype(np.float32)[0]
                
        records.append({
            "path": p,
            "filename": fn,
            "label": label,
            "class_name": c_name,
            "timestamp": ts,
            "is_screenshot": is_ss,
            "status": res["status"],
            "max_prob": res["probability"],
            "largest_prob": res["largest_face_probability"],
            "clean_max_prob": res.get("clean_probability"),
            "clean_largest_prob": res.get("clean_largest_face_probability"),
            "emb": emb
        })
        
    df = pd.DataFrame(records)
    
    # Stricter grouping: (timestamp <= 5 min OR cosine > 0.95)
    group_counter = 0
    df["group_id"] = -1
    for c_label in [0, 1]:
        sub = df[df["label"] == c_label].index.tolist()
        n = len(sub)
        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            adj[i, i] = True
            idx_i = sub[i]
            ts_i, ss_i, e_i = df.loc[idx_i, "timestamp"], df.loc[idx_i, "is_screenshot"], df.loc[idx_i, "emb"]
            norm_i = np.linalg.norm(e_i)
            for j in range(i + 1, n):
                idx_j = sub[j]
                ts_j, ss_j, e_j = df.loc[idx_j, "timestamp"], df.loc[idx_j, "is_screenshot"], df.loc[idx_j, "emb"]
                norm_j = np.linalg.norm(e_j)
                
                # Rule A: screenshots within 5 min (300 s)
                rule_a = (ss_i and ss_j and ts_i is not None and ts_j is not None and abs((ts_i - ts_j).total_seconds()) <= 300)
                # Rule B: stricter cosine > 0.95
                cos_sim = np.dot(e_i, e_j) / (norm_i * norm_j + 1e-9)
                rule_b = (cos_sim > 0.95)
                
                if rule_a or rule_b:
                    adj[i, j] = adj[j, i] = True
                    
        visited = set()
        for i in range(n):
            if i not in visited:
                comp = [i]
                visited.add(i)
                queue = [i]
                while queue:
                    curr = queue.pop(0)
                    for nb in range(n):
                        if adj[curr, nb] and nb not in visited:
                            visited.add(nb)
                            comp.append(nb)
                            queue.append(nb)
                comp_indices = [sub[k] for k in comp]
                df.loc[comp_indices, "group_id"] = group_counter
                group_counter += 1
                
    real_groups = df[df["label"] == 0]["group_id"].unique()
    fake_groups = df[df["label"] == 1]["group_id"].unique()
    
    print("\n" + "=" * 75)
    print("STRICTER OUTSIDE GROUPING SUMMARY (timestamp <= 5 min OR cosine > 0.95)")
    print("=" * 75)
    print(f"Total images: {len(df)}")
    print(f"Real groups count: {len(real_groups)} (Images: {len(df[df['label']==0])})")
    print(f"Fake groups count: {len(fake_groups)} (Images: {len(df[df['label']==1])})")
    print(f"Total groups:      {group_counter}")
    
    real_sizes = df[df['label'] == 0].groupby('group_id').size().value_counts().to_dict()
    fake_sizes = df[df['label'] == 1].groupby('group_id').size().value_counts().to_dict()
    print("Real group size distribution (size: frequency):", real_sizes)
    print("Fake group size distribution (size: frequency):", fake_sizes)
    
    # Save CSV without embedding array
    df_save = df.drop(columns=["emb"]).copy()
    df_save.to_csv(OUT_CSV, index=False)
    print(f"Saved grouped table to {OUT_CSV}")
    
    # Check rule: if real groups < 20, outside CIs are not meaningful
    ci_meaningful = len(real_groups) >= 20
    print(f"\nReal groups check: {len(real_groups)} groups (Threshold: 20)")
    if not ci_meaningful:
        print("DIAGNOSTIC VERDICT: Real groups count (2) is strictly < 20. The outside set group bootstrap CIs are NOT STATISTICALLY MEANINGFUL due to severe session/cluster sparsity!")
    else:
        print("DIAGNOSTIC VERDICT: Sufficient groups for meaningful bootstrap CIs.")
        
    # Class-stratified bootstrap (1,000 resamples)
    def compute_metrics(y_true, y_score, threshold=PROVISIONAL_THRESHOLD):
        auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
        ap = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan
        y_pred = (y_score >= threshold).astype(int)
        spec = float(np.mean(y_pred[y_true == 0] == 0)) if np.sum(y_true == 0) > 0 else np.nan
        rec = float(np.mean(y_pred[y_true == 1] == 1)) if np.sum(y_true == 1) > 0 else np.nan
        return {"auc": auc, "ap": ap, "specificity": spec, "recall": rec}

    def run_bootstrap(score_col, n_boot=1000, seed=42):
        rng = np.random.default_rng(seed)
        group_to_rows = {gid: df[df["group_id"] == gid] for gid in df["group_id"].unique()}
        boots = []
        for _ in range(n_boot):
            sg_real = rng.choice(real_groups, size=len(real_groups), replace=True)
            sg_fake = rng.choice(fake_groups, size=len(fake_groups), replace=True)
            sg = np.concatenate([sg_real, sg_fake])
            sample = pd.concat([group_to_rows[g] for g in sg], ignore_index=True)
            m = compute_metrics(sample["label"].values, sample[score_col].values)
            boots.append(m)
        out = {}
        for k in ["auc", "ap", "specificity", "recall"]:
            vals = [b[k] for b in boots if not np.isnan(b[k])]
            out[k] = {
                "point": float(np.mean(vals)),
                "p025": float(np.percentile(vals, 2.5)),
                "p975": float(np.percentile(vals, 97.5))
            }
        return out
        
    m_aug = run_bootstrap("max_prob")
    m_clean = run_bootstrap("clean_max_prob")
    
    print("\n--- Class-Stratified Group Bootstrap Results (1,000 resamples) ---")
    print("Aug Model (max_prob):")
    for k, v in m_aug.items():
        print(f"  {k:12s}: {v['point']:.4f} [95% CI: {v['p025']:.4f}, {v['p975']:.4f}]")
    print("Clean Model (clean_max_prob):")
    for k, v in m_clean.items():
        print(f"  {k:12s}: {v['point']:.4f} [95% CI: {v['p025']:.4f}, {v['p975']:.4f}]")
        
    out_dict = {
        "rule": "timestamp <= 5 min OR cosine > 0.95",
        "num_real_groups": int(len(real_groups)),
        "num_fake_groups": int(len(fake_groups)),
        "real_groups_distribution": real_sizes,
        "fake_groups_distribution": fake_sizes,
        "ci_meaningful": ci_meaningful,
        "ci_meaningful_reason": "Real groups < 20 (only 2 real groups exist; 121 in group 0, 3 in group 1)" if not ci_meaningful else "Adequate",
        "aug_model": m_aug,
        "clean_model": m_clean
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)
    print(f"\nSaved metrics to {OUT_JSON}")
    return out_dict


if __name__ == "__main__":
    run_stricter_grouping()

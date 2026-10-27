"""
module3/outside_eval.py

Phase 3: Outside Dataset Evaluation & Stress Testing.
Evaluates the frozen harm128 primary model on C:\Dataset\outside\real (124) and fake (106).
Strictly follows the Step 6 spec and all prompt adjustments.
"""

import os
import sys
import glob
import math
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import imagehash
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold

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
from module3.face_extraction import extract_crop_harm128

REAL_DIR = r"C:\Dataset\outside\real"
FAKE_DIR = r"C:\Dataset\outside\fake"
CHECKS_DIR = r"C:\Dataset\outside_checks"
CLUSTER_SHEET_DIR = os.path.join(CHECKS_DIR, "cluster_examples")
os.makedirs(CHECKS_DIR, exist_ok=True)
os.makedirs(CLUSTER_SHEET_DIR, exist_ok=True)


def load_outside_inventory():
    real_files = sorted(glob.glob(os.path.join(REAL_DIR, "*.*")))
    fake_files = sorted(glob.glob(os.path.join(FAKE_DIR, "*.*")))
    
    records = []
    for p in real_files:
        fn = os.path.basename(p)
        sz = os.path.getsize(p)
        ext = os.path.splitext(fn)[1].lower()
        records.append({
            "path": p,
            "filename": fn,
            "label": 0,
            "class_name": "real",
            "file_size": sz,
            "ext": ext,
        })
    for p in fake_files:
        fn = os.path.basename(p)
        sz = os.path.getsize(p)
        ext = os.path.splitext(fn)[1].lower()
        records.append({
            "path": p,
            "filename": fn,
            "label": 1,
            "class_name": "fake",
            "file_size": sz,
            "ext": ext,
        })
    return pd.DataFrame(records)


def extract_features_and_predictions(df, detector, clip_model, aug_bundle):
    print(f"Running inference and feature extraction on {len(df)} outside images...")
    
    results = []
    
    for idx, row in df.iterrows():
        p = row["path"]
        with Image.open(p) as img_opened:
            w, h = img_opened.size
            fmt = img_opened.format.lower() if img_opened.format else row["ext"].replace(".", "")
            img_rgb = ImageOps.exif_transpose(img_opened).convert("RGB")
            
            # pHash (hash_size 8)
            phash = imagehash.phash(img_rgb, hash_size=8)
            
            # Inference
            res = predict(img_rgb, detector=detector, clip_model=clip_model, aug_bundle=aug_bundle)
            
            # Fallback embedding for clustering if no face detected
            # (center crop 224 with harm128 degradation)
            if res["status"] == "ok" and res["faces"]:
                largest_f = max(res["faces"], key=lambda f: f["area"])
                emb = largest_f["embedding"]
            else:
                import torch
                short_edge = min(w, h)
                cx, cy = w // 2, h // 2
                x1 = cx - short_edge // 2
                y1 = cy - short_edge // 2
                x2 = x1 + short_edge
                y2 = y1 + short_edge
                crop_pil = extract_crop_harm128(img_rgb, x1, y1, x2, y2)
                arr = np.asarray(crop_pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
                mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
                std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
                norm = (arr - mean) / std
                tens = torch.from_numpy(norm).unsqueeze(0).to(clip_model.device)
                if clip_model.device.type == "cuda":
                    tens = tens.half()
                with torch.inference_mode():
                    vision_out = clip_model.vision_model(pixel_values=tens, output_hidden_states=True)
                    layers = torch.stack([vision_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
                    raw_emb = layers[:, 8:12, :].reshape(1, 4 * 768).cpu().numpy().astype(np.float32)
                    emb = raw_emb[0]

        clean_max_score = res.get("clean_probability")
        clean_largest_score = res.get("clean_largest_face_probability")
            
        is_screenshot = 1 if "screenshot" in row["filename"].lower() else 0
        is_jpeg = 1 if row["ext"] in [".jpg", ".jpeg"] else 0
        is_png = 1 if row["ext"] == ".png" else 0
        is_webp = 1 if row["ext"] == ".webp" else 0
        aspect_ratio = float(w) / float(h) if h > 0 else 1.0

        rec = {
            "path": p,
            "filename": row["filename"],
            "label": row["label"],
            "class_name": row["class_name"],
            "file_size": row["file_size"],
            "ext": row["ext"],
            "width": w,
            "height": h,
            "aspect_ratio": aspect_ratio,
            "is_screenshot": is_screenshot,
            "is_jpeg": is_jpeg,
            "is_png": is_png,
            "is_webp": is_webp,
            "phash": phash,
            "embedding": emb,
            "status": res["status"],
            "reject_reason": res["reject_reason"],
            "num_faces": res["num_faces"],
            "max_prob": res["probability"],
            "largest_prob": res["largest_face_probability"],
            "clean_max_prob": clean_max_score,
            "clean_largest_prob": clean_largest_score,
            "faces": res["faces"],
        }
        results.append(rec)
        
    return pd.DataFrame(results)


def cluster_dataset(df):
    """
    Cluster images with pHash Hamming <= 8 OR embedding cosine > 0.95.
    Clusters are defined within class (or connected components).
    """
    df = df.copy()
    df["cluster_id"] = -1
    
    cluster_counter = 0
    cluster_info = {}
    
    for c_label, c_name in [(0, "real"), (1, "fake")]:
        sub_indices = df[df["label"] == c_label].index.tolist()
        n = len(sub_indices)
        
        # Build adjacency matrix
        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            adj[i, i] = True
            idx_i = sub_indices[i]
            ph_i = df.loc[idx_i, "phash"]
            emb_i = df.loc[idx_i, "embedding"]
            norm_i = np.linalg.norm(emb_i)
            
            for j in range(i + 1, n):
                idx_j = sub_indices[j]
                ph_j = df.loc[idx_j, "phash"]
                emb_j = df.loc[idx_j, "embedding"]
                norm_j = np.linalg.norm(emb_j)
                
                # Hamming distance
                h_dist = ph_i - ph_j
                # Cosine similarity
                cos_sim = np.dot(emb_i, emb_j) / (norm_i * norm_j + 1e-9)
                
                if h_dist <= 8 or cos_sim > 0.95:
                    adj[i, j] = True
                    adj[j, i] = True
                    
        # Connected components via BFS
        visited = set()
        c_clusters = []
        for i in range(n):
            if i not in visited:
                comp = []
                queue = [i]
                visited.add(i)
                while queue:
                    curr = queue.pop(0)
                    comp.append(curr)
                    for neighbor in range(n):
                        if adj[curr, neighbor] and neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                            
                c_clusters.append(comp)
                
        # Assign cluster IDs
        for comp in c_clusters:
            comp_indices = [sub_indices[k] for k in comp]
            df.loc[comp_indices, "cluster_id"] = cluster_counter
            cluster_info[cluster_counter] = {
                "label": c_label,
                "class_name": c_name,
                "size": len(comp_indices),
                "indices": comp_indices
            }
            cluster_counter += 1
            
    return df, cluster_info


def save_cluster_contact_sheet(df, cluster_info, top_k=5):
    """
    Saves a contact sheet of the top_k largest clusters to CLUSTER_SHEET_DIR.
    """
    sorted_clusters = sorted(cluster_info.items(), key=lambda x: x[1]["size"], reverse=True)
    
    for rank, (cid, info) in enumerate(sorted_clusters[:top_k], 1):
        c_size = info["size"]
        c_name = info["class_name"]
        imgs = []
        for idx in info["indices"]:
            p = df.loc[idx, "path"]
            with Image.open(p) as im:
                im_thumb = im.convert("RGB").resize((180, 180), Image.Resampling.BILINEAR)
                imgs.append(im_thumb)
                
        # Arrange in a grid
        ncols = min(len(imgs), 6)
        nrows = math.ceil(len(imgs) / ncols)
        sheet = Image.new("RGB", (ncols * 180, nrows * 180 + 40), color=(30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 10), f"Cluster {cid} ({c_name}): {c_size} images", fill=(255, 255, 255))
        
        for k, im_thumb in enumerate(imgs):
            r = k // ncols
            c = k % ncols
            sheet.paste(im_thumb, (c * 180, r * 180 + 40))
            
        sheet_path = os.path.join(CLUSTER_SHEET_DIR, f"largest_cluster_{rank}_{c_name}_id{cid}_size{c_size}.png")
        sheet.save(sheet_path)
        print(f"Saved cluster sheet: {sheet_path}")


def compute_metrics(y_true, y_score, threshold=PROVISIONAL_THRESHOLD):
    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan
    ap = average_precision_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan
    
    y_pred = (y_score >= threshold).astype(int)
    real_mask = (y_true == 0)
    fake_mask = (y_true == 1)
    
    spec = np.mean(y_pred[real_mask] == 0) if np.sum(real_mask) > 0 else np.nan
    rec = np.mean(y_pred[fake_mask] == 1) if np.sum(fake_mask) > 0 else np.nan
    acc = np.mean(y_pred == y_true)
    
    return {
        "auc": auc,
        "ap": ap,
        "specificity": spec,
        "recall": rec,
        "accuracy": acc,
    }


def cluster_bootstrap_ci(sub_df, score_col, n_boot=1000, seed=42):
    """
    Cluster bootstrap: resample clusters with replacement.
    Stratified by class (real clusters and fake clusters).
    """
    rng = np.random.default_rng(seed)
    
    real_clusters = sub_df[sub_df["label"] == 0]["cluster_id"].unique()
    fake_clusters = sub_df[sub_df["label"] == 1]["cluster_id"].unique()
    
    # Pre-group indices by cluster
    cluster_to_rows = {cid: sub_df[sub_df["cluster_id"] == cid] for cid in sub_df["cluster_id"].unique()}
    
    boot_metrics = []
    for _ in range(n_boot):
        sample_real_c = rng.choice(real_clusters, size=len(real_clusters), replace=True)
        sample_fake_c = rng.choice(fake_clusters, size=len(fake_clusters), replace=True)
        
        sample_c = np.concatenate([sample_real_c, sample_fake_c])
        sampled_rows = pd.concat([cluster_to_rows[cid] for cid in sample_c], ignore_index=True)
        
        y_true = sampled_rows["label"].values
        y_score = sampled_rows[score_col].values
        
        m = compute_metrics(y_true, y_score)
        boot_metrics.append(m)
        
    res = {}
    for k in ["auc", "ap", "specificity", "recall", "accuracy"]:
        vals = [m[k] for m in boot_metrics if not np.isnan(m[k])]
        lo = np.percentile(vals, 2.5) if vals else np.nan
        hi = np.percentile(vals, 97.5) if vals else np.nan
        res[k] = (lo, hi)
    return res


def image_bootstrap_ci(sub_df, score_col, n_boot=1000, seed=42):
    """
    Image-level bootstrap (labelled as optimistic).
    """
    rng = np.random.default_rng(seed)
    n = len(sub_df)
    
    boot_metrics = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        sample = sub_df.iloc[idx]
        y_true = sample["label"].values
        y_score = sample[score_col].values
        m = compute_metrics(y_true, y_score)
        boot_metrics.append(m)
        
    res = {}
    for k in ["auc", "ap", "specificity", "recall", "accuracy"]:
        vals = [m[k] for m in boot_metrics if not np.isnan(m[k])]
        lo = np.percentile(vals, 2.5) if vals else np.nan
        hi = np.percentile(vals, 97.5) if vals else np.nan
        res[k] = (lo, hi)
    return res


def evaluate_metadata_shortcut(df):
    """
    Metadata shortcut test on outside set:
    Features: file_size, width, height, is_jpeg, is_png, is_webp, aspect_ratio, is_screenshot
    DecisionTree depth 3, 5-fold GroupKFold CV AUC (grouped by cluster_id).
    """
    feature_cols = ["file_size", "width", "height", "is_jpeg", "is_png", "is_webp", "aspect_ratio", "is_screenshot"]
    X = df[feature_cols].values
    y = df["label"].values
    groups = df["cluster_id"].values
    
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(df))
    
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        dt = DecisionTreeClassifier(max_depth=3, random_state=42)
        dt.fit(X[train_idx], y[train_idx])
        oof_preds[val_idx] = dt.predict_proba(X[val_idx])[:, 1]
        
    cv_auc = roc_auc_score(y, oof_preds)
    return cv_auc, dt, feature_cols


def save_prediction_contact_sheets(df_accepted):
    """
    Saves contact sheets of up to 12 correct and 12 wrong per class under C:\Dataset\outside_checks\
    """
    pred_dir = os.path.join(CHECKS_DIR, "prediction_examples")
    os.makedirs(pred_dir, exist_ok=True)
    
    df_accepted = df_accepted.copy()
    df_accepted["y_pred"] = (df_accepted["max_prob"] >= PROVISIONAL_THRESHOLD).astype(int)
    
    categories = {
        "real_correct_tn": df_accepted[(df_accepted["label"] == 0) & (df_accepted["y_pred"] == 0)],
        "real_wrong_fp": df_accepted[(df_accepted["label"] == 0) & (df_accepted["y_pred"] == 1)],
        "fake_correct_tp": df_accepted[(df_accepted["label"] == 1) & (df_accepted["y_pred"] == 1)],
        "fake_wrong_fn": df_accepted[(df_accepted["label"] == 1) & (df_accepted["y_pred"] == 0)],
    }
    
    for cat_name, sub in categories.items():
        if len(sub) == 0:
            print(f"No examples for {cat_name}")
            continue
        sample_rows = sub.head(12)
        imgs = []
        for _, row in sample_rows.iterrows():
            with Image.open(row["path"]) as im:
                thumb = im.convert("RGB").resize((180, 180), Image.Resampling.BILINEAR)
                # Annotate prob
                draw = ImageDraw.Draw(thumb)
                draw.rectangle([(0, 155), (180, 180)], fill=(0, 0, 0))
                draw.text((5, 158), f"p={row['max_prob']:.3f}", fill=(255, 255, 255))
                imgs.append(thumb)
                
        ncols = min(len(imgs), 6)
        nrows = math.ceil(len(imgs) / ncols)
        sheet = Image.new("RGB", (ncols * 180, nrows * 180 + 30), color=(20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 8), f"{cat_name.upper()} (Showing {len(imgs)} of {len(sub)})", fill=(255, 255, 255))
        
        for k, thumb in enumerate(imgs):
            r = k // ncols
            c = k % ncols
            sheet.paste(thumb, (c * 180, r * 180 + 30))
            
        sheet_path = os.path.join(pred_dir, f"{cat_name}.png")
        sheet.save(sheet_path)
        print(f"Saved prediction sheet: {sheet_path}")


def run_outside_evaluation():
    print("=" * 80)
    print("PHASE 3: OUTSIDE EVALUATION ON C:\\Dataset\\outside")
    print("=" * 80)
    
    df_raw = load_outside_inventory()
    print(f"Loaded {len(df_raw)} files: {sum(df_raw['label'] == 0)} real, {sum(df_raw['label'] == 1)} fake")
    
    detector = get_default_detector()
    clip_model = get_default_clip_model()
    aug_bundle = get_default_aug_bundle()
    
    df_feat = extract_features_and_predictions(df_raw, detector, clip_model, aug_bundle)
    
    # Near-duplicate clustering
    print("\nComputing near-duplicate clustering (pHash <= 8 or cosine > 0.95)...")
    df_clustered, cluster_info = cluster_dataset(df_feat)
    
    real_clusters = [c for c in cluster_info.values() if c["label"] == 0]
    fake_clusters = [c for c in cluster_info.values() if c["label"] == 1]
    
    print(f"Clustering Results:")
    print(f"  Real images (124): {len(real_clusters)} clusters (sizes: {[c['size'] for c in sorted(real_clusters, key=lambda x: x['size'], reverse=True)[:10]]}...)")
    print(f"  Fake images (106): {len(fake_clusters)} clusters (sizes: {[c['size'] for c in sorted(fake_clusters, key=lambda x: x['size'], reverse=True)[:10]]}...)")
    
    save_cluster_contact_sheet(df_clustered, cluster_info, top_k=5)
    
    # Rejection analysis
    print("\n" + "=" * 50)
    print("REJECTION ANALYSIS")
    print("=" * 50)
    rejection_summary = []
    for c_label, c_name in [(0, "real"), (1, "fake")]:
        sub = df_clustered[df_clustered["label"] == c_label]
        n_total = len(sub)
        n_no_face = sum(sub["reject_reason"] == "no_face")
        n_too_small = sum(sub["reject_reason"] == "face_too_small")
        n_rejected = n_no_face + n_too_small
        n_accepted = n_total - n_rejected
        rej_rate = (n_rejected / n_total) * 100.0
        
        # Accuracy including rejects as errors:
        # For real: correct = accepted AND max_prob < tau
        # For fake: correct = accepted AND max_prob >= tau
        if c_label == 0:
            n_correct = sum((sub["status"] == "ok") & (sub["max_prob"] < PROVISIONAL_THRESHOLD))
        else:
            n_correct = sum((sub["status"] == "ok") & (sub["max_prob"] >= PROVISIONAL_THRESHOLD))
        acc_incl_rej = (n_correct / n_total) * 100.0
        
        rejection_summary.append({
            "Class": c_name,
            "Total": n_total,
            "No Face": n_no_face,
            "Face Too Small": n_too_small,
            "Rejections": n_rejected,
            "Reject Rate (%)": rej_rate,
            "Accepted": n_accepted,
            "Acc Incl Rejects (%)": acc_incl_rej,
        })
        
    df_rej = pd.DataFrame(rejection_summary)
    print(df_rej.to_string(index=False))
    
    # Overall acc incl rejects
    total_imgs = len(df_clustered)
    total_correct = (
        sum((df_clustered["label"] == 0) & (df_clustered["status"] == "ok") & (df_clustered["max_prob"] < PROVISIONAL_THRESHOLD)) +
        sum((df_clustered["label"] == 1) & (df_clustered["status"] == "ok") & (df_clustered["max_prob"] >= PROVISIONAL_THRESHOLD))
    )
    overall_acc_incl_rej = (total_correct / total_imgs) * 100.0
    print(f"Overall Accuracy including rejects as errors: {overall_acc_incl_rej:.2f}% ({total_correct}/{total_imgs})")
    
    # Multi-face analysis
    print("\n" + "=" * 50)
    print("MULTI-FACE ANALYSIS")
    print("=" * 50)
    for c_label, c_name in [(0, "real"), (1, "fake")]:
        sub = df_clustered[df_clustered["label"] == c_label]
        n_multi = sum(sub["num_faces"] > 1)
        print(f"{c_name} images with >1 face: {n_multi} / {len(sub)} ({n_multi / len(sub) * 100:.1f}%)")
        
    # Headline vs largest face metrics on accepted images
    df_acc = df_clustered[df_clustered["status"] == "ok"].copy()
    print(f"\nAccepted images for evaluation: {len(df_acc)} ({sum(df_acc['label'] == 0)} real, {sum(df_acc['label'] == 1)} fake)")
    
    # Headline (max face)
    m_head = compute_metrics(df_acc["label"].values, df_acc["max_prob"].values)
    ci_head_cluster = cluster_bootstrap_ci(df_acc, "max_prob")
    ci_head_img = image_bootstrap_ci(df_acc, "max_prob")
    
    # Largest face
    m_larg = compute_metrics(df_acc["label"].values, df_acc["largest_prob"].values)
    ci_larg_cluster = cluster_bootstrap_ci(df_acc, "largest_prob")
    ci_larg_img = image_bootstrap_ci(df_acc, "largest_prob")
    
    # Clean model (headline max prob)
    m_clean = compute_metrics(df_acc["label"].values, df_acc["clean_max_prob"].values)
    ci_clean_cluster = cluster_bootstrap_ci(df_acc, "clean_max_prob")
    ci_clean_img = image_bootstrap_ci(df_acc, "clean_max_prob")
    
    print("\n" + "=" * 70)
    print("OUTSIDE DATASET PERFORMANCE (ACCEPTED IMAGES)")
    print("=" * 70)
    print(f"{'Metric':<14} | {'Aug (Headline/Max)':<25} | {'Aug (Largest Face)':<25} | {'Clean Model':<25}")
    print("-" * 95)
    for k in ["auc", "ap", "specificity", "recall", "accuracy"]:
        # format: val [cluster_lo, cluster_hi]
        s_head = f"{m_head[k]:.4f} [{ci_head_cluster[k][0]:.4f}, {ci_head_cluster[k][1]:.4f}]"
        s_larg = f"{m_larg[k]:.4f} [{ci_larg_cluster[k][0]:.4f}, {ci_larg_cluster[k][1]:.4f}]"
        s_clean = f"{m_clean[k]:.4f} [{ci_clean_cluster[k][0]:.4f}, {ci_clean_cluster[k][1]:.4f}]"
        print(f"{k.upper():<14} | {s_head:<25} | {s_larg:<25} | {s_clean:<25}")
    print("-" * 95)
    
    print("\nOPTIMISTIC (IMAGE-LEVEL BOOTSTRAP) CIs FOR AUG HEADLINE:")
    for k in ["auc", "ap", "specificity", "recall", "accuracy"]:
        print(f"  {k.upper()}: {m_head[k]:.4f} [{ci_head_img[k][0]:.4f}, {ci_head_img[k][1]:.4f}]")
        
    # Metadata Shortcut Test
    print("\n" + "=" * 70)
    print("METADATA SHORTCUT TEST (DecisionTree depth 3, 5-fold GroupKFold)")
    print("=" * 70)
    meta_auc, dt_model, feat_cols = evaluate_metadata_shortcut(df_clustered)
    print(f"Metadata 5-fold CV ROC-AUC: {meta_auc:.4f}")
    if meta_auc > 0.70:
        print(">> WARNING: Metadata CV AUC > 0.70! The outside set contains a shortcut and CLIP results must be read with that in mind.")
    else:
        print(">> Metadata CV AUC <= 0.70: No strong metadata shortcut detected.")
        
    # Feature importances
    for col, imp in zip(feat_cols, dt_model.feature_importances_):
        print(f"  {col}: {imp:.4f}")
        
    # Screenshot-only subset
    print("\n" + "=" * 70)
    print("SCREENSHOT-NAMED SUBSET EVALUATION (REMOVING CONTAINER BIAS)")
    print("=" * 70)
    df_ss = df_acc[df_acc["is_screenshot"] == 1]
    print(f"Screenshot subset: {len(df_ss)} images ({sum(df_ss['label'] == 0)} real, {sum(df_ss['label'] == 1)} fake)")
    if len(df_ss) > 0 and len(np.unique(df_ss["label"])) > 1:
        m_ss = compute_metrics(df_ss["label"].values, df_ss["max_prob"].values)
        ci_ss = cluster_bootstrap_ci(df_ss, "max_prob")
        print(f"  ROC-AUC:     {m_ss['auc']:.4f} [{ci_ss['auc'][0]:.4f}, {ci_ss['auc'][1]:.4f}]")
        print(f"  AP:          {m_ss['ap']:.4f} [{ci_ss['ap'][0]:.4f}, {ci_ss['ap'][1]:.4f}]")
        print(f"  Specificity: {m_ss['specificity']:.4f} [{ci_ss['specificity'][0]:.4f}, {ci_ss['specificity'][1]:.4f}]")
        print(f"  Recall:      {m_ss['recall']:.4f} [{ci_ss['recall'][0]:.4f}, {ci_ss['recall'][1]:.4f}]")
        print(f"  Accuracy:    {m_ss['accuracy']:.4f} [{ci_ss['accuracy'][0]:.4f}, {ci_ss['accuracy'][1]:.4f}]")
    else:
        print("Cannot evaluate screenshot subset (insufficient classes).")
        
    # Save contact sheets of predictions
    save_prediction_contact_sheets(df_acc)
    
    return {
        "df_clustered": df_clustered,
        "m_head": m_head,
        "ci_head_cluster": ci_head_cluster,
        "ci_head_img": ci_head_img,
        "m_larg": m_larg,
        "ci_larg_cluster": ci_larg_cluster,
        "m_clean": m_clean,
        "ci_clean_cluster": ci_clean_cluster,
        "meta_auc": meta_auc,
        "rejection_summary": rejection_summary,
    }


if __name__ == "__main__":
    run_outside_evaluation()

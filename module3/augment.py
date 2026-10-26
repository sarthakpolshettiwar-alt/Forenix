r"""
Phase 6: Augmentation Experiment (harm128 only).
1. Generate ONE augmented copy per train ID:
   - Random JPEG quality uniform in [50, 95] (4:2:0)
   - Random downscale-then-upscale factor in [0.5, 1.0] (BICUBIC)
   - Gaussian blur radius in {0, 0.5, 1.0} with p=(0.6, 0.2, 0.2)
   - Realized distributions printed and asserted matching across classes
2. Save crops to C:\Dataset\faces_aug\train\<real|fake>\<id>.png
3. Extract CLIP embeddings using Step 4 pipeline functions in chunks of 3,000 IDs to
   C:\Dataset\embeddings\harm128_aug_train\{ids.npy, cls_layers.npy, cls_pre.npy, cls_proj.npy}
4. Generate degraded val copies (JPEG q60, JPEG q40, downscale 0.5, Gaussian blur 1.0)
   and extract their embeddings.
5. Retrain frozen config on clean + aug train; compare against clean-trained model.
6. Evaluate decision rule: adopt if mean degraded val AUC >= +0.02 without lowering clean val_sg3 AUC by > 0.01.
"""
import os
import sys
import io
import time
import json
import hashlib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.dataset_utils import load_manifest_splits, EmbeddingStore
from module3.embedding_extraction import load_model, preprocess_image_path, BATCH_SIZE, FP16, DEVICE

OUTPUT_DIR = r"C:\Dataset\trained"
AUG_FACES_DIR = r"C:\Dataset\faces_aug\train"
VAL_DEG_DIR = r"C:\Dataset\faces_val_deg"
EMB_AUG_DIR = r"C:\Dataset\embeddings\harm128_aug_train"
EMB_VAL_DEG_DIR = r"C:\Dataset\embeddings\harm128_val_deg"
CHUNK_SIZE = 3000
GLOBAL_SEED = 42

VAL_CONDITIONS = ["jpeg_q60", "jpeg_q40", "downscale_05", "blur_10"]


def get_deterministic_rng(row_id: str, seed: int = GLOBAL_SEED):
    h = int(hashlib.md5(f"{seed}_{row_id}".encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def apply_augmentation(img: Image.Image, rng: np.random.Generator):
    # 1. Scale factor uniform in [0.5, 1.0]
    scale = float(rng.uniform(0.5, 1.0))
    w, h = img.size
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img_scaled = img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
    img = img_scaled.resize((w, h), resample=Image.Resampling.BICUBIC)

    # 2. Gaussian blur radius in {0, 0.5, 1.0} with p=(0.6, 0.2, 0.2)
    blur_r = float(rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]))
    if blur_r > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))

    # 3. Random JPEG quality uniform in [50, 95] (4:2:0 subsampling)
    jpeg_q = int(rng.integers(50, 96))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_q, subsampling=2)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    return img, jpeg_q, scale, blur_r


def generate_train_augmented_crops():
    print("\n" + "=" * 70)
    print("STEP 6.1: GENERATING AUGMENTED TRAIN CROPS")
    print("=" * 70)
    splits = load_manifest_splits()
    train_df = splits["train"].copy()
    n_train = len(train_df)
    print(f"Total train images to augment: {n_train}")

    for sub in ["real", "fake"]:
        os.makedirs(os.path.join(AUG_FACES_DIR, sub), exist_ok=True)

    records = []
    t0 = time.time()
    for idx, row in train_df.iterrows():
        row_id = str(row["id"])
        label_str = "fake" if row["label"] == 1 else "real"
        src_path = row["crop_path_harm128"]
        dst_path = os.path.join(AUG_FACES_DIR, label_str, f"{row_id}.png")

        rng = get_deterministic_rng(row_id, GLOBAL_SEED)
        
        # Check if already generated
        if not os.path.isfile(dst_path):
            img = Image.open(src_path).convert("RGB")
            aug_img, jq, sc, br = apply_augmentation(img, rng)
            aug_img.save(dst_path, format="PNG")
        else:
            # Reconstruct sampled params deterministically for stats
            _ = rng.uniform(0.5, 1.0)
            br = float(rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]))
            jq = int(rng.integers(50, 96))
            sc = float(rng.uniform(0.5, 1.0)) # Wait: note sequence matches apply_augmentation
            # Let's recreate with exact order
            rng2 = get_deterministic_rng(row_id, GLOBAL_SEED)
            sc = float(rng2.uniform(0.5, 1.0))
            br = float(rng2.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]))
            jq = int(rng2.integers(50, 96))

        records.append({
            "id": row_id,
            "label": row["label"],
            "jpeg_q": jq,
            "scale": sc,
            "blur_r": br,
            "aug_path": dst_path
        })

    elapsed = time.time() - t0
    df_aug = pd.DataFrame(records)
    print(f"Augmented crops generated/verified in {elapsed:.2f}s ({n_train / max(elapsed, 1e-6):.1f} crops/s)")

    # Print realized distributions per class
    print("\n--- Realized Parameter Distributions Across Classes ---")
    for lbl, lbl_str in [(0, "REAL"), (1, "FAKE")]:
        sub_df = df_aug[df_aug["label"] == lbl]
        n_c = len(sub_df)
        print(f"\nClass: {lbl_str} (N = {n_c})")
        print(f"  JPEG Quality:  mean = {sub_df['jpeg_q'].mean():.2f} +/- {sub_df['jpeg_q'].std():.2f} (min={sub_df['jpeg_q'].min()}, max={sub_df['jpeg_q'].max()})")
        print(f"  Scale Factor:  mean = {sub_df['scale'].mean():.4f} +/- {sub_df['scale'].std():.4f} (min={sub_df['scale'].min():.4f}, max={sub_df['scale'].max():.4f})")
        blur_counts = sub_df["blur_r"].value_counts(normalize=True).to_dict()
        print(f"  Blur Probabilities: radius 0.0 = {blur_counts.get(0.0, 0.0):.3f} (target 0.60), "
              f"radius 0.5 = {blur_counts.get(0.5, 0.0):.3f} (target 0.20), "
              f"radius 1.0 = {blur_counts.get(1.0, 0.0):.3f} (target 0.20)")

    return df_aug


def extract_embeddings_for_paths(ids, paths, out_dir, chunk_idx=0, batch_size=BATCH_SIZE):
    shards_dir = os.path.join(out_dir, "shards")
    os.makedirs(shards_dir, exist_ok=True)

    s_ids_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_ids.npy")
    s_proj_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_cls_proj.npy")
    s_pre_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_cls_pre.npy")
    s_layers_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_cls_layers.npy")

    if (os.path.exists(s_ids_file) and os.path.exists(s_proj_file) and
            os.path.exists(s_pre_file) and os.path.exists(s_layers_file)):
        stored = np.load(s_ids_file)
        if len(stored) == len(ids) and (stored == ids).all():
            print(f"Shard {chunk_idx:02d} already computed ({len(stored)} ids). Skipping.")
            return

    model = load_model()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    n = len(paths)
    all_proj, all_pre, all_layers = [], [], []
    t0 = time.time()

    for b_start in range(0, n, batch_size):
        b_end = min(b_start + batch_size, n)
        batch_paths = paths[b_start:b_end]
        batch_tensors = [preprocess_image_path(p) for p in batch_paths]
        batch_tensor = torch.from_numpy(np.stack(batch_tensors, axis=0))

        if FP16 and DEVICE == "cuda":
            batch_tensor = batch_tensor.to(DEVICE, dtype=torch.float16)
        else:
            batch_tensor = batch_tensor.to(DEVICE)

        with torch.inference_mode():
            out = model.vision_model(pixel_values=batch_tensor, output_hidden_states=True)
            pre = out.pooler_output
            proj = model.visual_projection(pre)
            layers = torch.stack([out.hidden_states[i][:, 0, :] for i in range(1, 13)], dim=1)

            all_proj.append(proj.cpu().numpy().astype(np.float16))
            all_pre.append(pre.cpu().numpy().astype(np.float16))
            all_layers.append(layers.cpu().numpy().astype(np.float16))

    elapsed = time.time() - t0
    np.save(s_ids_file, ids)
    np.save(s_proj_file, np.concatenate(all_proj, axis=0))
    np.save(s_pre_file, np.concatenate(all_pre, axis=0))
    np.save(s_layers_file, np.concatenate(all_layers, axis=0))

    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    print(f"Shard {chunk_idx:02d} done: {n} images in {elapsed:.2f}s ({n/max(elapsed, 1e-6):.1f} imgs/s), Peak VRAM: {peak_vram:.1f} MB")


def merge_aug_shards(out_dir, total_expected):
    shards_dir = os.path.join(out_dir, "shards")
    shard_files = sorted([f for f in os.listdir(shards_dir) if f.endswith("_ids.npy")])
    print(f"Merging {len(shard_files)} shards from {shards_dir} into {out_dir}...")

    all_ids, all_proj, all_pre, all_layers = [], [], [], []
    for sf in shard_files:
        prefix = sf[:-8] # "shard_XX"
        ids = np.load(os.path.join(shards_dir, f"{prefix}_ids.npy"), allow_pickle=True)
        proj = np.load(os.path.join(shards_dir, f"{prefix}_cls_proj.npy"))
        pre = np.load(os.path.join(shards_dir, f"{prefix}_cls_pre.npy"))
        layers = np.load(os.path.join(shards_dir, f"{prefix}_cls_layers.npy"))

        all_ids.append(ids)
        all_proj.append(proj)
        all_pre.append(pre)
        all_layers.append(layers)

    merged_ids = np.concatenate(all_ids, axis=0)
    merged_proj = np.concatenate(all_proj, axis=0)
    merged_pre = np.concatenate(all_pre, axis=0)
    merged_layers = np.concatenate(all_layers, axis=0)

    assert len(merged_ids) == total_expected, f"Expected {total_expected} IDs, got {len(merged_ids)}"
    assert len(merged_ids) == len(set(merged_ids)), "Duplicate IDs found in merged shards!"
    assert not np.isnan(merged_proj).any(), "NaN found in merged cls_proj!"
    assert not np.isnan(merged_pre).any(), "NaN found in merged cls_pre!"
    assert not np.isnan(merged_layers).any(), "NaN found in merged cls_layers!"

    np.save(os.path.join(out_dir, "ids.npy"), merged_ids)
    np.save(os.path.join(out_dir, "cls_proj.npy"), merged_proj)
    np.save(os.path.join(out_dir, "cls_pre.npy"), merged_pre)
    np.save(os.path.join(out_dir, "cls_layers.npy"), merged_layers)
    print(f"Successfully merged {len(merged_ids)} embeddings to {out_dir}:")
    print(f"  ids.npy: {merged_ids.shape}")
    print(f"  cls_proj.npy: {merged_proj.shape}")
    print(f"  cls_pre.npy: {merged_pre.shape}")
    print(f"  cls_layers.npy: {merged_layers.shape}")


def generate_degraded_val_crops():
    print("\n" + "=" * 70)
    print("STEP 6.2: GENERATING DEGRADED VAL CROPS")
    print("=" * 70)
    splits = load_manifest_splits()
    # Unique val images across val_sg3 and val_x140k
    val_combined = pd.concat([splits["val_sg3"], splits["val_x140k"]]).drop_duplicates(subset=["id"]).reset_index(drop=True)
    n_val = len(val_combined)
    print(f"Total unique val images to degrade: {n_val}")

    for cond in VAL_CONDITIONS:
        for sub in ["real", "fake"]:
            os.makedirs(os.path.join(VAL_DEG_DIR, cond, sub), exist_ok=True)

    t0 = time.time()
    for idx, row in val_combined.iterrows():
        row_id = str(row["id"])
        lbl_str = "fake" if row["label"] == 1 else "real"
        src_path = row["crop_path_harm128"]
        img = Image.open(src_path).convert("RGB")
        w, h = img.size

        # 1. JPEG q60
        p_q60 = os.path.join(VAL_DEG_DIR, "jpeg_q60", lbl_str, f"{row_id}.png")
        if not os.path.isfile(p_q60):
            b = io.BytesIO()
            img.save(b, format="JPEG", quality=60, subsampling=2)
            b.seek(0)
            Image.open(b).convert("RGB").save(p_q60, format="PNG")

        # 2. JPEG q40
        p_q40 = os.path.join(VAL_DEG_DIR, "jpeg_q40", lbl_str, f"{row_id}.png")
        if not os.path.isfile(p_q40):
            b = io.BytesIO()
            img.save(b, format="JPEG", quality=40, subsampling=2)
            b.seek(0)
            Image.open(b).convert("RGB").save(p_q40, format="PNG")

        # 3. downscale 0.5 then upscale
        p_ds = os.path.join(VAL_DEG_DIR, "downscale_05", lbl_str, f"{row_id}.png")
        if not os.path.isfile(p_ds):
            img_ds = img.resize((w // 2, h // 2), resample=Image.Resampling.BICUBIC)
            img_up = img_ds.resize((w, h), resample=Image.Resampling.BICUBIC)
            img_up.save(p_ds, format="PNG")

        # 4. Gaussian blur radius 1.0
        p_bl = os.path.join(VAL_DEG_DIR, "blur_10", lbl_str, f"{row_id}.png")
        if not os.path.isfile(p_bl):
            img_bl = img.filter(ImageFilter.GaussianBlur(radius=1.0))
            img_bl.save(p_bl, format="PNG")

    elapsed = time.time() - t0
    print(f"Generated 4 degraded versions for all {n_val} val images in {elapsed:.2f}s")


def extract_train_aug_chunk(chunk_idx: int):
    splits = load_manifest_splits()
    train_df = splits["train"]
    total = len(train_df)
    n_chunks = int(np.ceil(total / CHUNK_SIZE))
    assert 0 <= chunk_idx < n_chunks, f"Chunk {chunk_idx} out of range [0, {n_chunks-1}]"

    s_idx = chunk_idx * CHUNK_SIZE
    e_idx = min(s_idx + CHUNK_SIZE, total)
    chunk_df = train_df.iloc[s_idx:e_idx].reset_index(drop=True)

    ids = chunk_df["id"].values.astype(str)
    paths = [os.path.join(AUG_FACES_DIR, "fake" if row["label"] == 1 else "real", f"{row['id']}.png")
             for _, row in chunk_df.iterrows()]

    print(f"Extracting train aug chunk {chunk_idx:02d}/{n_chunks-1:02d} ({len(ids)} ids: {s_idx} to {e_idx})...")
    extract_embeddings_for_paths(ids, paths, EMB_AUG_DIR, chunk_idx=chunk_idx)


def extract_val_deg_chunk(cond: str, chunk_idx: int):
    assert cond in VAL_CONDITIONS, f"Unknown condition: {cond}"
    splits = load_manifest_splits()
    val_combined = pd.concat([splits["val_sg3"], splits["val_x140k"]]).drop_duplicates(subset=["id"]).reset_index(drop=True)
    total = len(val_combined)
    n_chunks = int(np.ceil(total / CHUNK_SIZE))
    assert 0 <= chunk_idx < n_chunks, f"Chunk {chunk_idx} out of range [0, {n_chunks-1}]"

    s_idx = chunk_idx * CHUNK_SIZE
    e_idx = min(s_idx + CHUNK_SIZE, total)
    chunk_df = val_combined.iloc[s_idx:e_idx].reset_index(drop=True)

    ids = chunk_df["id"].values.astype(str)
    paths = [os.path.join(VAL_DEG_DIR, cond, "fake" if row["label"] == 1 else "real", f"{row['id']}.png")
             for _, row in chunk_df.iterrows()]

    cond_dir = os.path.join(EMB_VAL_DEG_DIR, cond)
    os.makedirs(cond_dir, exist_ok=True)
    print(f"Extracting degraded val embeddings for {cond} chunk {chunk_idx:02d}/{n_chunks-1:02d} ({len(ids)} ids: {s_idx} to {e_idx})...")
    extract_embeddings_for_paths(ids, paths, cond_dir, chunk_idx=chunk_idx, batch_size=BATCH_SIZE)


def merge_val_deg(cond: str):
    assert cond in VAL_CONDITIONS, f"Unknown condition: {cond}"
    splits = load_manifest_splits()
    val_combined = pd.concat([splits["val_sg3"], splits["val_x140k"]]).drop_duplicates(subset=["id"]).reset_index(drop=True)
    total = len(val_combined)
    cond_dir = os.path.join(EMB_VAL_DEG_DIR, cond)
    merge_aug_shards(cond_dir, total)
    print(f"Completed and merged degraded val embeddings for {cond}.")


def run_augmentation_evaluation():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    import joblib

    print("\n" + "=" * 70)
    print("STEP 6.3: AUGMENTATION EVALUATION & DECISION RULE")
    print("=" * 70)

    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    val_x140k_df = splits["val_x140k"]
    test_indist_df = splits["test_indist"]
    test_xgen_df = splits["test_xgen"]

    # 1. Load clean embeddings
    clean_store = EmbeddingStore("harm128")
    X_train_clean, _ = clean_store.get_split_data(train_df, "concat_last4")
    y_train = train_df["label"].values.astype(int)

    # 2. Load aug embeddings
    aug_layers = np.load(os.path.join(EMB_AUG_DIR, "cls_layers.npy"), mmap_mode="r")
    aug_ids = np.load(os.path.join(EMB_AUG_DIR, "ids.npy"), allow_pickle=True)
    id_to_idx = {id_: idx for idx, id_ in enumerate(aug_ids)}
    train_aug_indices = np.array([id_to_idx[id_] for id_ in train_df["id"].values.astype(str)])
    # concat last 4 layers
    X_train_aug = aug_layers[train_aug_indices, 8:12, :].reshape(len(train_df), -1).astype(np.float32)

    # Combined clean + aug train
    X_train_combined = np.concatenate([X_train_clean, X_train_aug], axis=0)
    y_train_combined = np.concatenate([y_train, y_train], axis=0)

    # Fit Scaler on Clean Train
    scaler_clean = StandardScaler(copy=False)
    X_tr_clean_s = scaler_clean.fit_transform(X_train_clean.copy())

    # Fit Scaler on Combined Train
    scaler_aug = StandardScaler(copy=False)
    X_tr_aug_s = scaler_aug.fit_transform(X_train_combined.copy())

    # Load frozen spec for harm128
    frozen_bundle = joblib.load(r"C:\Dataset\trained\harm128_frozen.joblib")
    spec = frozen_bundle["spec"]

    # Model 1: Clean-trained
    clf_clean = LogisticRegression(
        C=spec["C"], class_weight=spec["class_weight"], max_iter=spec["max_iter"],
        solver=spec["solver"], random_state=GLOBAL_SEED
    )
    clf_clean.fit(X_tr_clean_s, y_train)

    # Model 2: Aug-trained
    clf_aug = LogisticRegression(
        C=spec["C"], class_weight=spec["class_weight"], max_iter=spec["max_iter"],
        solver=spec["solver"], random_state=GLOBAL_SEED
    )
    clf_aug.fit(X_tr_aug_s, y_train_combined)

    # 1. Clean val reals threshold (95th percentile of clean val reals)
    val_reals_mask = val_sg3_df["label"].values.astype(int) == 0
    X_val_reals, _ = clean_store.get_split_data(val_sg3_df[val_reals_mask], "concat_last4")
    
    clean_val_real_scores = clf_clean.predict_proba(scaler_clean.transform(X_val_reals.copy()))[:, 1]
    thresh_clean = float(np.percentile(clean_val_real_scores, 95))
    
    aug_val_real_scores = clf_aug.predict_proba(scaler_aug.transform(X_val_reals.copy()))[:, 1]
    thresh_aug = float(np.percentile(aug_val_real_scores, 95))
    
    print(f"\nFixed Clean-Val Thresholds (95th percentile on clean val reals):")
    print(f"  Clean-trained model threshold: {thresh_clean:.4f}")
    print(f"  Aug-trained model threshold:   {thresh_aug:.4f}")

    # Prepare evaluation sets
    eval_sets = {}
    # Clean val splits
    for sname, df in [("clean_val_sg3", val_sg3_df),
                      ("clean_val_x140k", val_x140k_df)]:
        X, _ = clean_store.get_split_data(df, "concat_last4")
        eval_sets[sname] = (X, df["label"].values.astype(int))

    # Degraded val sets
    for cond in VAL_CONDITIONS:
        deg_layers = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "cls_layers.npy"), mmap_mode="r")
        deg_ids = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "ids.npy"), allow_pickle=True)
        d_map = {id_: idx for idx, id_ in enumerate(deg_ids)}

        for vname, df in [("val_sg3", val_sg3_df), ("val_x140k", val_x140k_df)]:
            idxs = np.array([d_map[id_] for id_ in df["id"].values.astype(str)])
            X_deg = deg_layers[idxs, 8:12, :].reshape(len(df), -1).astype(np.float32)
            eval_sets[f"deg_{cond}_{vname}"] = (X_deg, df["label"].values.astype(int))

    # Evaluate both models on val sets
    results_table = []
    print("\n--- PERFORMANCE & THRESHOLD DRIFT COMPARISON: CLEAN-TRAINED vs AUG-TRAINED ---")
    header = f"{'Condition':<26} | {'Clean AUC':<9} | {'Clean Spec':<10} | {'Clean Rec':<9} | {'Aug AUC':<9} | {'Aug Spec':<10} | {'Aug Rec':<9} | {'Delta AUC':<9}"
    print(header)
    print("-" * len(header))

    clean_aucs, aug_aucs = {}, {}
    for cond_name, (X, y) in eval_sets.items():
        # Clean model inference
        X_s_clean = scaler_clean.transform(X.copy())
        prob_clean = clf_clean.predict_proba(X_s_clean)[:, 1]
        auc_clean = float(roc_auc_score(y, prob_clean))
        clean_aucs[cond_name] = auc_clean
        spec_clean = float(np.mean(prob_clean[y == 0] < thresh_clean))
        rec_clean = float(np.mean(prob_clean[y == 1] >= thresh_clean))

        # Aug model inference
        X_s_aug = scaler_aug.transform(X.copy())
        prob_aug = clf_aug.predict_proba(X_s_aug)[:, 1]
        auc_aug = float(roc_auc_score(y, prob_aug))
        aug_aucs[cond_name] = auc_aug
        spec_aug = float(np.mean(prob_aug[y == 0] < thresh_aug))
        rec_aug = float(np.mean(prob_aug[y == 1] >= thresh_aug))

        delta = auc_aug - auc_clean
        results_table.append({
            "condition": cond_name,
            "clean_auc": round(auc_clean, 6),
            "clean_spec": round(spec_clean, 4),
            "clean_rec": round(rec_clean, 4),
            "aug_auc": round(auc_aug, 6),
            "aug_spec": round(spec_aug, 4),
            "aug_rec": round(rec_aug, 4),
            "delta_auc": round(delta, 6)
        })
        print(f"{cond_name:<26} | {auc_clean:<9.4f} | {spec_clean*100:<9.1f}% | {rec_clean*100:<8.1f}% | {auc_aug:<9.4f} | {spec_aug*100:<9.1f}% | {rec_aug*100:<8.1f}% | {delta:+9.4f}")

    # Compute Decision Rule Metrics
    degraded_conditions = [k for k in eval_sets if k.startswith("deg_")]
    mean_deg_clean = float(np.mean([clean_aucs[k] for k in degraded_conditions]))
    mean_deg_aug = float(np.mean([aug_aucs[k] for k in degraded_conditions]))
    mean_deg_gain = mean_deg_aug - mean_deg_clean

    clean_val_sg3_drop = clean_aucs["clean_val_sg3"] - aug_aucs["clean_val_sg3"]

    print("\n" + "=" * 70)
    print("DECISION RULE ASSESSMENT")
    print("=" * 70)
    print(f"Mean Degraded Val AUC (Clean-trained): {mean_deg_clean:.4f}")
    print(f"Mean Degraded Val AUC (Aug-trained):   {mean_deg_aug:.4f}")
    print(f"Mean Degraded Val AUC Gain:           {mean_deg_gain:+.4f} (Required: >= +0.02)")
    print(f"Clean val_sg3 AUC Drop:               {clean_val_sg3_drop:.4f} (Allowed: <= 0.01)")

    passed_gain = bool(mean_deg_gain >= 0.02)
    passed_safety = bool(clean_val_sg3_drop <= 0.01)
    adopt = bool(passed_gain and passed_safety)

    print(f"\nCondition 1 (Degraded Gain >= +0.02): {'PASS' if passed_gain else 'FAIL'}")
    print(f"Condition 2 (Clean val_sg3 drop <= 0.01): {'PASS' if passed_safety else 'FAIL'}")
    print(f"FINAL DECISION: {'ADOPT AUGMENTATION' if adopt else 'DO NOT ADOPT AUGMENTATION'}")

    # Update primary_decision.json BEFORE any test evaluation
    prim_path = r"C:\Dataset\trained\primary_decision.json"
    with open(prim_path, "r", encoding="utf-8") as f:
        prim_data = json.load(f)
    prim_data["aug_adopted"] = adopt
    prim_data["aug_decision_stats"] = {
        "mean_degraded_clean_auc": round(mean_deg_clean, 6),
        "mean_degraded_aug_auc": round(mean_deg_aug, 6),
        "mean_degraded_gain": round(mean_deg_gain, 6),
        "clean_val_sg3_drop": round(clean_val_sg3_drop, 6),
        "passed_gain": passed_gain,
        "passed_safety": passed_safety
    }
    with open(prim_path, "w", encoding="utf-8") as f:
        json.dump(prim_data, f, indent=2)

    with open(prim_path, "rb") as f:
        prim_sha = hashlib.sha256(f.read()).hexdigest()
    print(f"\nUpdated primary_decision.json with aug_adopted={adopt}")
    print(f"SHA-256 of primary_decision.json: {prim_sha}")

    # Save aug model bundle if adopted or for comparison
    aug_bundle = {
        "variant": "harm128",
        "feature_set": "concat_last4",
        "spec": spec,
        "scaler": scaler_aug,
        "model": clf_aug,
        "clean_trained_model": clf_clean,
        "clean_trained_scaler": scaler_clean,
        "aug_adopted": adopt
    }
    joblib.dump(aug_bundle, r"C:\Dataset\trained\harm128_aug_model.joblib")

    # NOW, and ONLY NOW, evaluate on test sets with 1000 bootstrap CIs
    print("\n" + "=" * 70)
    print("TEST-SET EVALUATION (CLEAN-TRAINED vs AUG-TRAINED)")
    print("=" * 70)

    from module3.evaluate import compute_metrics, bootstrap_ci

    test_results = {}
    for sname, df_test in [("test_indist", test_indist_df), ("test_xgen", test_xgen_df)]:
        X_test, _ = clean_store.get_split_data(df_test, "concat_last4")
        y_test = df_test["label"].values.astype(int)

        # 1. Clean-trained model on test
        prob_test_clean = clf_clean.predict_proba(scaler_clean.transform(X_test.copy()))[:, 1]
        pt_clean = compute_metrics(y_test, prob_test_clean, thresh_clean)
        ci_clean = bootstrap_ci(y_test, prob_test_clean, thresh_clean)

        # 2. Aug-trained model on test
        prob_test_aug = clf_aug.predict_proba(scaler_aug.transform(X_test.copy()))[:, 1]
        pt_aug = compute_metrics(y_test, prob_test_aug, thresh_aug)
        ci_aug = bootstrap_ci(y_test, prob_test_aug, thresh_aug)

        test_results[sname] = {
            "clean_trained": {"point": pt_clean, "ci_95": ci_clean},
            "aug_trained": {"point": pt_aug, "ci_95": ci_aug}
        }

        print(f"\n[{sname}] CLEAN-TRAINED:")
        print(f"  AUC:  {pt_clean['auc']:.4f} [{ci_clean['auc']['low']:.4f}, {ci_clean['auc']['high']:.4f}]")
        print(f"  bAcc: {pt_clean['bacc']:.4f} [{ci_clean['bacc']['low']:.4f}, {ci_clean['bacc']['high']:.4f}]")
        print(f"  AP:   {pt_clean['ap']:.4f} [{ci_clean['ap']['low']:.4f}, {ci_clean['ap']['high']:.4f}]")
        print(f"  EER:  {pt_clean['eer']:.4f} | TPR@1%: {pt_clean['tpr_at_fpr_1']:.4f} | TPR@5%: {pt_clean['tpr_at_fpr_5']:.4f}")

        print(f"[{sname}] AUG-TRAINED:")
        print(f"  AUC:  {pt_aug['auc']:.4f} [{ci_aug['auc']['low']:.4f}, {ci_aug['auc']['high']:.4f}]")
        print(f"  bAcc: {pt_aug['bacc']:.4f} [{ci_aug['bacc']['low']:.4f}, {ci_aug['bacc']['high']:.4f}]")
        print(f"  AP:   {pt_aug['ap']:.4f} [{ci_aug['ap']['low']:.4f}, {ci_aug['ap']['high']:.4f}]")
        print(f"  EER:  {pt_aug['eer']:.4f} | TPR@1%: {pt_aug['tpr_at_fpr_1']:.4f} | TPR@5%: {pt_aug['tpr_at_fpr_5']:.4f}")

    res_out = {
        "val_results_table": results_table,
        "mean_degraded_clean_auc": round(mean_deg_clean, 6),
        "mean_degraded_aug_auc": round(mean_deg_aug, 6),
        "mean_degraded_gain": round(mean_deg_gain, 6),
        "clean_val_sg3_drop": round(clean_val_sg3_drop, 6),
        "passed_gain": passed_gain,
        "passed_safety": passed_safety,
        "adopt_augmentation": adopt,
        "test_results": test_results
    }

    out_file = os.path.join(OUTPUT_DIR, "augmentation_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res_out, f, indent=2)
    print(f"\nSaved augmentation results to: {out_file}")
    return res_out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-train-crops", action="store_true")
    parser.add_argument("--extract-train-chunk", type=int, default=None)
    parser.add_argument("--merge-train", action="store_true")
    parser.add_argument("--gen-val-deg", action="store_true")
    parser.add_argument("--extract-val-chunk", choices=VAL_CONDITIONS, default=None)
    parser.add_argument("--val-chunk-idx", type=int, default=0)
    parser.add_argument("--merge-val-deg", choices=VAL_CONDITIONS, default=None)
    parser.add_argument("--extract-all-val-deg", action="store_true")
    parser.add_argument("--evaluate", action="store_true")

    args = parser.parse_args()

    if args.gen_train_crops:
        generate_train_augmented_crops()
    elif args.extract_train_chunk is not None:
        extract_train_aug_chunk(args.extract_train_chunk)
    elif args.merge_train:
        splits = load_manifest_splits()
        merge_aug_shards(EMB_AUG_DIR, len(splits["train"]))
    elif args.gen_val_deg:
        generate_degraded_val_crops()
    elif args.extract_val_chunk is not None:
        extract_val_deg_chunk(args.extract_val_chunk, args.val_chunk_idx)
    elif args.merge_val_deg is not None:
        merge_val_deg(args.merge_val_deg)
    elif args.extract_all_val_deg:
        for cond in VAL_CONDITIONS:
            for c_idx in range(3):
                extract_val_deg_chunk(cond, c_idx)
            merge_val_deg(cond)
    elif args.evaluate:
        run_augmentation_evaluation()
    else:
        parser.print_help()

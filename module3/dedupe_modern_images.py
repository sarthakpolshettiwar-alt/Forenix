r"""
module3/dedupe_modern_images.py

Step 7: Filter type=image rows with status ok (1,152 fake, 1,096 real).
Computes pHash (hash_size 8) on each image.
Clusters / dedupes with pHash Hamming distance <= 4 within each class.
Checks for cross-class identical/near-duplicate images.
Saves C:\Dataset\modern\deduped_image_candidates.csv
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import glob
import io
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import imagehash
import pyarrow.ipc as ipc
CSV_PATH = r"C:\Dataset\modern\openfake_detections.csv"
DATASET_DIR = r"C:\Dataset\modern\OpenFake\test"
OUT_CSV = r"C:\Dataset\modern\deduped_image_candidates.csv"


def run_deduplication():
    t0 = time.time()
    
    # 1. Load detections
    df = pd.read_csv(CSV_PATH)
    
    # Load type column from arrow
    shards = sorted(glob.glob(os.path.join(DATASET_DIR, "data-*.arrow")))
    types = []
    for s in shards:
        with ipc.open_stream(s) as reader:
            types.extend(reader.read_all().select(["type"]).column("type").to_pylist())
    df["type"] = types
    
    # 2. Filter type=image and status=ok
    df_usable = df[(df["type"] == "image") & (df["status"] == "ok")].copy().reset_index(drop=True)
    print("=" * 80)
    print("STEP 7: OPENFAKE MODERN IMAGE-ONLY SUBSET DEDUPLICATION")
    print("=" * 80)
    print(f"Total usable image inputs: {len(df_usable)} ({sum(df_usable['label'] == 'fake')} fake, {sum(df_usable['label'] == 'real')} real)")
    
    # Map index to shard and local index
    from module3.openfake_detector import build_shard_index
    shards, shard_lengths, shard_map = build_shard_index()
    
    # Load image bytes and compute pHash
    print("Computing pHash (hash_size=8) for usable images...")
    
    # Group by shard
    by_shard = {}
    for row_idx, row in df_usable.iterrows():
        global_idx = int(row["index"])
        s_path, local_idx = shard_map[global_idx]
        if s_path not in by_shard:
            by_shard[s_path] = []
        by_shard[s_path].append((row_idx, local_idx))
        
    phashes = [None] * len(df_usable)
    
    for s_path, items in by_shard.items():
        with ipc.open_stream(s_path) as reader:
            tbl = reader.read_all()
            images_col = tbl.column("image")
            for row_idx, local_idx in items:
                img_data = images_col[local_idx].as_py()
                b = img_data.get("bytes")
                with Image.open(io.BytesIO(b)) as im:
                    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                    ph = imagehash.phash(im_rgb, hash_size=8)
                    phashes[row_idx] = ph
                    
    df_usable["phash"] = phashes
    df_usable["phash_str"] = [str(p) for p in phashes]
    
    # 3. Cluster and deduplicate with pHash Hamming <= 4 within each class
    print("\nClustering near-duplicates (Hamming <= 4) within each class...")
    df_usable["phash_cluster_id"] = -1
    cluster_counter = 0
    
    for c_label in ["fake", "real"]:
        sub_indices = df_usable[df_usable["label"] == c_label].index.tolist()
        n = len(sub_indices)
        adj = np.zeros((n, n), dtype=bool)
        
        for i in range(n):
            adj[i, i] = True
            ph_i = df_usable.loc[sub_indices[i], "phash"]
            for j in range(i + 1, n):
                ph_j = df_usable.loc[sub_indices[j], "phash"]
                if (ph_i - ph_j) <= 4:
                    adj[i, j] = True
                    adj[j, i] = True
                    
        # Connected components
        visited = set()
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
                            
                for k in comp:
                    df_usable.loc[sub_indices[k], "phash_cluster_id"] = cluster_counter
                cluster_counter += 1
                
    # Keep 1 representative image per cluster (first seen)
    df_deduped = df_usable.drop_duplicates(subset=["phash_cluster_id"], keep="first").copy().reset_index(drop=True)
    
    # Cross-class check: check if any real and fake share pHash <= 4
    real_df = df_deduped[df_deduped["label"] == "real"]
    fake_df = df_deduped[df_deduped["label"] == "fake"]
    
    cross_leaks = 0
    for _, r_row in real_df.iterrows():
        r_ph = r_row["phash"]
        for _, f_row in fake_df.iterrows():
            f_ph = f_row["phash"]
            if (r_ph - f_ph) <= 4:
                cross_leaks += 1
                
    print(f"Cross-class near-duplicates (pHash <= 4 between real and fake): {cross_leaks}")
    
    # Counts before and after
    n_fake_before = sum(df_usable["label"] == "fake")
    n_real_before = sum(df_usable["label"] == "real")
    n_fake_after = sum(df_deduped["label"] == "fake")
    n_real_after = sum(df_deduped["label"] == "real")
    
    print("\n" + "=" * 80)
    print("DEDUPLICATION RESULTS (pHash Hamming <= 4):")
    print("=" * 80)
    print(f"Fake images: {n_fake_before} before -> {n_fake_after} after ({n_fake_before - n_fake_after} near-duplicates dropped)")
    print(f"Real images: {n_real_before} before -> {n_real_after} after ({n_real_before - n_real_after} near-duplicates dropped)")
    print(f"Total images: {len(df_usable)} before -> {len(df_deduped)} after")
    
    # Save CSV
    save_cols = [
        "index", "generator", "label", "n_faces", "box", "confidence",
        "status", "width", "height", "format", "bytes", "phash_str", "phash_cluster_id"
    ]
    df_deduped[save_cols].to_csv(OUT_CSV, index=False)
    print(f"Saved deduped candidates to: {OUT_CSV}")
    
    t1 = time.time()
    print(f"Completed in {t1 - t0:.2f} seconds.")
    return df_deduped


if __name__ == "__main__":
    run_deduplication()

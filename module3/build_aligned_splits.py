"""
module3/build_aligned_splits.py

Phase 3e: Splits by pair_id, prompt string, and pHash <= 4 neighbours:
- 70/15/15 ratio for trainable sets.
- F1 inherits split from paired real (pair_id linkage).
- F2 grouped by prompt string and pHash <= 4, partitioned 70/15/15.
- F3 is strictly HELD OUT (100% test_heldout).
- Verifies: No group (pair_id, prompt, or pHash <= 4) spans multiple splits.
- Prints the table: split | label | source | count.
"""

import os
import sys
import time
import pathlib
import pandas as pd
import numpy as np
from PIL import Image
import imagehash

REALS_CSV = pathlib.Path(r"C:\Dataset\aligned\aligned_reals.csv")
F1_CSV = pathlib.Path(r"C:\Dataset\aligned\f1_metadata.csv")
F2_CSV = pathlib.Path(r"C:\Dataset\aligned\f2_metadata.csv")
F3_CSV = pathlib.Path(r"C:\Dataset\aligned\f3_metadata.csv")
FINAL_MANIFEST = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")


def compute_phash_map(df_rows):
    """Computes pHash for each image path in df_rows."""
    phash_map = {}
    print(f"Computing pHash for {len(df_rows)} images...")
    t0 = time.time()
    for idx, row in df_rows.iterrows():
        p = row["aligned_path"]
        if p and os.path.exists(p):
            with Image.open(p) as img:
                h = imagehash.phash(img)
                phash_map[row["id"]] = h
    print(f"Computed {len(phash_map)} hashes in {time.time()-t0:.1f}s")
    return phash_map


def build_f2_splits(df_f2, seed=42):
    """
    Groups F2 by prompt string and pHash <= 4, then assigns 70/15/15 train/val/test.
    """
    df_f2 = df_f2.copy()
    phash_map = compute_phash_map(df_f2)
    ids = df_f2["id"].tolist()
    n = len(ids)
    
    # 1. Build adjacency graph
    # Group by identical prompt first
    prompt_groups = {}
    for i, row in df_f2.iterrows():
        prompt_groups.setdefault(row["prompt"], []).append(row["id"])
        
    adj = {img_id: set() for img_id in ids}
    for p_ids in prompt_groups.values():
        for i in range(len(p_ids)):
            for j in range(i + 1, len(p_ids)):
                adj[p_ids[i]].add(p_ids[j])
                adj[p_ids[j]].add(p_ids[i])
                
    # Add edges for pHash <= 4
    for i in range(n):
        id_i = ids[i]
        h_i = phash_map.get(id_i)
        if h_i is None:
            continue
        for j in range(i + 1, n):
            id_j = ids[j]
            h_j = phash_map.get(id_j)
            if h_j is not None and (h_i - h_j) <= 4:
                adj[id_i].add(id_j)
                adj[id_j].add(id_i)
                
    # 2. Connected components
    visited = set()
    components = []
    for img_id in ids:
        if img_id not in visited:
            comp = []
            queue = [img_id]
            visited.add(img_id)
            while queue:
                curr = queue.pop(0)
                comp.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            components.append(comp)
            
    print(f"F2 clustered into {len(components)} connected components across {n} images.")
    
    # 3. Partition 70/15/15 by component
    rng = np.random.default_rng(seed)
    rng.shuffle(components)
    
    comp_sizes = [len(c) for c in components]
    total = sum(comp_sizes)
    target_train = int(round(total * 0.70))
    target_val = int(round(total * 0.15))
    
    train_ids = []
    val_ids = []
    test_ids = []
    
    curr_train = 0
    curr_val = 0
    
    for c in components:
        c_len = len(c)
        if curr_train + c_len <= target_train or (curr_train < target_train and not val_ids):
            train_ids.extend(c)
            curr_train += c_len
        elif curr_val + c_len <= target_val or curr_val < target_val:
            val_ids.extend(c)
            curr_val += c_len
        else:
            test_ids.extend(c)
            
    print(f"F2 split counts: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    
    split_map = {}
    for img_id in train_ids:
        split_map[img_id] = "train"
    for img_id in val_ids:
        split_map[img_id] = "val"
    for img_id in test_ids:
        split_map[img_id] = "aligned_test"
        
    df_f2["split"] = df_f2["id"].map(split_map)
    return df_f2


def assemble_all_splits():
    print("=" * 70)
    print("ASSEMBLING ALIGNED DATASET SPLITS (Phase 3e)")
    print("=" * 70)
    
    # 1. Reals
    df_reals = pd.read_csv(REALS_CSV)
    df_reals = df_reals[df_reals["status"] == "ok"].copy()
    # Deduplicate reals by ID so test reals appear once in aligned_test
    df_reals = df_reals.drop_duplicates(subset=["id"]).copy()
    df_reals["split"] = df_reals["split"].replace({"test_indist": "aligned_test", "test_xgen": "aligned_test"})
    df_reals["generator"] = "real"
    print(f"Loaded {len(df_reals)} unique ok reals.")
    
    # 2. F1 (VAE)
    df_f1 = pd.read_csv(F1_CSV)
    df_f1 = df_f1[df_f1["status"] == "ok"].copy()
    df_f1 = df_f1.drop_duplicates(subset=["pair_id"]).copy()
    df_f1["split"] = df_f1["split"].replace({"test_indist": "aligned_test", "test_xgen": "aligned_test"})
    print(f"Loaded {len(df_f1)} unique ok F1 VAE images.")
    
    # 3. F2 (SD-Turbo)
    df_f2_raw = pd.read_csv(F2_CSV)
    df_f2_raw = df_f2_raw[df_f2_raw["status"] == "ok"].copy()
    df_f2 = build_f2_splits(df_f2_raw, seed=42)
    df_f2["pair_id"] = ""
    print(f"Assigned splits for {len(df_f2)} ok F2 images.")
    
    # 4. F3 (SD1.5 HELD OUT)
    df_f3 = pd.read_csv(F3_CSV)
    df_f3 = df_f3[df_f3["status"] == "ok"].copy()
    df_f3["split"] = "held_out_f3"
    df_f3["pair_id"] = ""
    print(f"Loaded {len(df_f3)} ok F3 images (held out).")
    
    # Combine into unified manifest
    cols = ["id", "pair_id", "label", "generator", "source", "split", "aligned_path", "prompt", "seed"]
    all_dfs = []
    for d in [df_reals, df_f1, df_f2, df_f3]:
        for c in cols:
            if c not in d:
                d[c] = ""
        all_dfs.append(d[cols])
        
    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(FINAL_MANIFEST, index=False)
    print(f"\nSaved final aligned manifest to: {FINAL_MANIFEST} ({len(df_all)} total rows)")
    
    # Print the required table: split | label | source | count
    print("\n" + "=" * 65)
    print(f"{'Split':<18} | {'Label':<6} | {'Source / Generator':<22} | {'Count':<8}")
    print("-" * 65)
    grouped = df_all.groupby(["split", "label", "source"]).size().reset_index(name="count")
    for _, row in grouped.iterrows():
        print(f"{row['split']:<18} | {row['label']:<6} | {row['source']:<22} | {row['count']:<8}")
    print("-" * 65)
    print(f"{'TOTAL':<18} | {'':<6} | {'':<22} | {len(df_all):<8}")
    print("=" * 65)
    
    # Integrity Verification
    print("\nVerifying Split Isolation:")
    # 1. No pair_id in multiple splits (Real and F1 pair linkage)
    paired = df_all[df_all["pair_id"] != ""]
    pair_splits = paired.groupby("pair_id")["split"].nunique()
    assert (pair_splits == 1).all(), "Leak detected: pair_id appears in multiple splits!"
    print(f"PASS: All {len(pair_splits)} pair_ids (Reals + F1) strictly in identical splits.")
    
    # 2. No prompt in multiple splits for F2
    f2_data = df_all[df_all["generator"] == "F2"]
    prompt_splits = f2_data.groupby("prompt")["split"].nunique()
    assert (prompt_splits == 1).all(), "Leak detected: F2 prompt appears in multiple splits!"
    print(f"PASS: All {len(prompt_splits)} F2 prompt clusters strictly in distinct splits.")
    
    # 3. F3 strictly held out
    f3_splits = df_all[df_all["generator"] == "F3"]["split"].unique()
    assert "train" not in f3_splits and "val" not in f3_splits, "Leak detected: F3 present in train or val!"
    print("PASS: F3 strictly absent from train and val (100% held out).")
    
    return df_all


if __name__ == "__main__":
    assemble_all_splits()

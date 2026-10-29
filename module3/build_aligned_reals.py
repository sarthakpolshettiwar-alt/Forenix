"""
module3/build_aligned_reals.py

Normalizes real pool images according to Path N:
decode -> EXIF transpose -> RGB -> Step 3 BlazeFace detector
-> face-centered square crop (margin 0.30, edge-replicated padding)
-> resize 512x512 BICUBIC -> lossless PNG under C:\Dataset\aligned\reals\

Capped at 2,500 per split (seed 42):
- train: 2,500
- val: 2,500
- test: 2,500 (1,250 test_indist, 1,250 test_xgen)
Total: 7,500 real images.
"""

import os
import sys
import time
import pathlib
import pandas as pd
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from module3.face_extraction import (
    get_face_detector,
    detect_faces,
    get_crop_geometry,
    crop_with_edge_replication
)

MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
OUT_DIR = pathlib.Path(r"C:\Dataset\aligned\reals")
OUT_CSV = pathlib.Path(r"C:\Dataset\aligned\aligned_reals.csv")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sample_reals(df_manifest, seed=42, cap_per_split=2500):
    reals = df_manifest[df_manifest["label"] == 0].copy()
    
    # Stratified sampling per split
    sampled_dfs = []
    
    # 1. train
    df_train = reals[reals["split"] == "train"]
    if len(df_train) > cap_per_split:
        df_train = df_train.sample(n=cap_per_split, random_state=seed)
    sampled_dfs.append(df_train)
    
    # 2. val
    df_val = reals[reals["split"] == "val"]
    if len(df_val) > cap_per_split:
        df_val = df_val.sample(n=cap_per_split, random_state=seed)
    sampled_dfs.append(df_val)
    
    # 3. test splits (combine test_indist and test_xgen to 2500 total)
    df_ti = reals[reals["split"] == "test_indist"]
    df_tx = reals[reals["split"] == "test_xgen"]
    half_cap = cap_per_split // 2
    
    s_ti = df_ti.sample(n=min(half_cap, len(df_ti)), random_state=seed)
    s_tx = df_tx.sample(n=min(cap_per_split - len(s_ti), len(df_tx)), random_state=seed)
    sampled_dfs.extend([s_ti, s_tx])
    
    sample_all = pd.concat(sampled_dfs, ignore_index=True)
    return sample_all


def process_reals():
    print("=" * 70)
    print("STARTING NORMALIZATION PATH N ON REAL POOL")
    print("=" * 70)
    
    df_manifest = pd.read_csv(MANIFEST_PATH)
    sample_df = sample_reals(df_manifest, seed=42, cap_per_split=2500)
    print(f"Sampled {len(sample_df)} reals across splits:")
    print(sample_df["split"].value_counts())
    print("\nSource breakdown:")
    print(sample_df["source"].value_counts())
    
    detector = get_face_detector("short_range", min_confidence=0.5)
    
    records = []
    failures = {"ffhq": 0, "sg3": 0, "x140k": 0}
    successes = {"ffhq": 0, "sg3": 0, "x140k": 0}
    
    t0 = time.time()
    n_total = len(sample_df)
    
    for idx, row in sample_df.iterrows():
        img_id = row["id"]
        p = row["path"]
        src = row["source"]
        split = row["split"]
        out_path = OUT_DIR / f"{img_id}.png"
        
        status = "ok"
        crop_side = 0
        is_padded = 0
        pad_frac = 0.0
        
        # Resumable: if already exists, load metadata
        if out_path.exists():
            status = "ok"
            successes[src] = successes.get(src, 0) + 1
            records.append({
                "id": img_id,
                "pair_id": img_id,
                "label": 0,
                "split": split,
                "source": src,
                "aligned_path": str(out_path),
                "status": "ok",
                "crop_side_px": 512,
                "padded": 0,
                "padded_fraction": 0.0
            })
            continue

        try:
            with Image.open(p) as img_raw:
                img_rgb = ImageOps.exif_transpose(img_raw).convert("RGB")
                dets = detect_faces(img_rgb, detector)
                
                if not dets:
                    status = "no_face"
                    failures[src] = failures.get(src, 0) + 1
                else:
                    # Multi-face check (Step 3 rule: 2+ faces and second-best within 0.15 of best -> ambiguous)
                    if len(dets) >= 2 and (dets[0]["score"] - dets[1]["score"]) < 0.15:
                        status = "ambiguous_multi_face"
                        failures[src] = failures.get(src, 0) + 1
                    else:
                        best_face = dets[0]
                        bx, by, bw, bh = best_face["box"]
                        crop_side, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=0.30)
                        crop_pil, is_padded, pad_frac = crop_with_edge_replication(img_rgb, x1, y1, x2, y2)
                        
                        # Resize 512x512 BICUBIC and save as lossless PNG
                        aligned_512 = crop_pil.resize((512, 512), Image.Resampling.BICUBIC)
                        aligned_512.save(out_path, format="PNG")
                        successes[src] = successes.get(src, 0) + 1
                        status = "ok"
        except Exception as e:
            status = f"error: {e}"
            failures[src] = failures.get(src, 0) + 1
            
        records.append({
            "id": img_id,
            "pair_id": img_id,
            "label": 0,
            "split": split,
            "source": src,
            "aligned_path": str(out_path) if status == "ok" else "",
            "status": status,
            "crop_side_px": crop_side,
            "padded": is_padded,
            "padded_fraction": pad_frac
        })
        
        if (len(records)) % 1000 == 0:
            elapsed = time.time() - t0
            s_per_img = elapsed / len(records)
            print(f"[{len(records)}/{n_total}] Elapsed: {elapsed:.1f}s ({s_per_img*1000:.1f} ms/img) | Success: {sum(successes.values())}, Failures: {sum(failures.values())}")
            
    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_CSV, index=False)
    
    total_time = time.time() - t0
    print("\n" + "=" * 70)
    print("NORMALIZATION PATH N COMPLETE")
    print(f"Total processed: {len(df_out)} in {total_time:.1f}s ({total_time/len(df_out)*1000:.1f} ms/img)")
    print(f"Successful: {sum(successes.values())}")
    print(f"Failures per source: {failures}")
    print(f"Saved manifest to: {OUT_CSV}")
    print("=" * 70)
    return df_out


if __name__ == "__main__":
    process_reals()

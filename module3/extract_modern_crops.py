r"""
module3/extract_modern_crops.py

Extracts harm128 crops for the 2,155 deduped modern images (1,124 fake, 1,031 real).
Reuses Step 3 functions:
- get_crop_geometry (with CROP_MARGIN = 0.25)
- extract_crop_harm128 (intermediate_size = 128, out_size = 224, jpeg_q = 90)
- compute_image_stats (blur_lapvar and brightness)

Saves crops to C:\Dataset\faces_modern\harm128\{real,fake}\openfake_{index}.png
Writes C:\Dataset\modern\crop_features.csv with features:
[original_width, original_height, format, bytes, upscale_factor, crop_file_size, blur_lapvar, brightness, label, index]
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import io
import time
import glob
import ast
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pyarrow.ipc as ipc

from module3.face_extraction import (
    get_crop_geometry,
    extract_crop_harm128,
    compute_image_stats,
    CROP_MARGIN,
    OUT_SIZE,
    JPEG_Q,
    PNG_COMPRESS_LEVEL,
)
from module3.openfake_detector import build_shard_index

DEDUPED_CSV = r"C:\Dataset\modern\deduped_image_candidates.csv"
CROPS_DIR = r"C:\Dataset\faces_modern\harm128"
FEATURES_CSV = r"C:\Dataset\modern\crop_features.csv"
os.makedirs(os.path.join(CROPS_DIR, "real"), exist_ok=True)
os.makedirs(os.path.join(CROPS_DIR, "fake"), exist_ok=True)
os.makedirs(os.path.dirname(FEATURES_CSV), exist_ok=True)


def run_crop_extraction():
    t0 = time.time()
    df_deduped = pd.read_csv(DEDUPED_CSV)
    print(f"Loaded {len(df_deduped)} deduped candidates ({sum(df_deduped['label'] == 'fake')} fake, {sum(df_deduped['label'] == 'real')} real).")
    
    shards, shard_lengths, shard_map = build_shard_index()
    
    # Group by shard to load images in batches
    by_shard = {}
    for row_idx, row in df_deduped.iterrows():
        global_idx = int(row["index"])
        s_path, local_idx = shard_map[global_idx]
        if s_path not in by_shard:
            by_shard[s_path] = []
        by_shard[s_path].append((row_idx, global_idx, local_idx))
        
    records = []
    
    for s_path, items in by_shard.items():
        with ipc.open_stream(s_path) as reader:
            tbl = reader.read_all()
            images_col = tbl.column("image")
            
            for row_idx, global_idx, local_idx in items:
                row = df_deduped.loc[row_idx]
                lbl = row["label"]
                orig_w = int(row["width"])
                orig_h = int(row["height"])
                fmt = row["format"]
                orig_bytes = int(row["bytes"])
                
                # Parse box string "(x,y,w,h)"
                box_str = row["box"]
                bx, by, bw, bh = ast.literal_eval(box_str)
                
                side_px, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=CROP_MARGIN)
                upscale_factor = float(OUT_SIZE) / float(side_px)
                
                img_data = images_col[local_idx].as_py()
                b = img_data.get("bytes")
                with Image.open(io.BytesIO(b)) as orig_im:
                    orig_rgb = ImageOps.exif_transpose(orig_im).convert("RGB")
                    crop_h128 = extract_crop_harm128(
                        orig_rgb, x1, y1, x2, y2,
                        intermediate_size=128, out_size=OUT_SIZE, jpeg_q=JPEG_Q
                    )
                    
                crop_path = os.path.join(CROPS_DIR, lbl, f"openfake_{global_idx}.png")
                crop_h128.save(crop_path, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
                
                crop_sz = os.path.getsize(crop_path)
                lapvar, bri = compute_image_stats(crop_h128)
                
                records.append({
                    "index": global_idx,
                    "crop_id": f"openfake_{global_idx}",
                    "crop_path": crop_path,
                    "label": lbl,
                    "label_num": 1 if lbl == "fake" else 0,
                    "original_width": orig_w,
                    "original_height": orig_h,
                    "format": fmt,
                    "bytes": orig_bytes,
                    "upscale_factor": upscale_factor,
                    "crop_file_size": crop_sz,
                    "blur_lapvar": lapvar,
                    "brightness": bri,
                })
                
    df_feat = pd.DataFrame(records)
    df_feat.to_csv(FEATURES_CSV, index=False)
    t1 = time.time()
    print(f"\nExtracted {len(df_feat)} harm128 crops in {t1 - t0:.2f} s ({(t1 - t0) / len(df_feat):.4f} s/crop).")
    print(f"Saved crop features table to: {FEATURES_CSV}")
    return df_feat


if __name__ == "__main__":
    run_crop_extraction()

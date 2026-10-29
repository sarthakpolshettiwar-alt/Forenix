r"""
module3/openfake_detector.py

Phase 2 Face Detection on OpenFake.
Runs MediaPipe BlazeFace short-range @ 0.5 (reusing module3.face_extraction).
Extracts dominant faces (MIN_FACE_PX = 40):
- Exactly one face >= 40px -> status 'ok'
- 2+ faces >= 40px: keep only if (score_1 - score_2) >= 0.15 -> status 'ok'
- Otherwise:
    - 0 faces detected -> 'no_face'
    - all detected faces < 40px -> 'too_small'
    - 2+ faces >= 40px and (score_1 - score_2) < 0.15 -> 'multi_face'
    - decode error -> 'unreadable'

Writes C:\Dataset\modern\openfake_detections.csv
Schema: (index, generator, label, n_faces, box, confidence, status, width, height, format, bytes)
Resumable in chunks of 1,500 images.
"""

import os
import sys
import glob
import time
import io
import json
import argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pyarrow.ipc as ipc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.face_extraction import (
    get_face_detector,
    detect_faces,
    MIN_FACE_PX,
)

CSV_PATH = r"C:\Dataset\modern\openfake_detections.csv"
DATASET_DIR = r"C:\Dataset\modern\OpenFake\test"
SHARD_INDEX_CACHE = r"C:\Dataset\modern\shard_index_cache.json"
os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
Image.MAX_IMAGE_PIXELS = None


def build_shard_index():
    shards = sorted(glob.glob(os.path.join(DATASET_DIR, "data-*.arrow")))
    if os.path.exists(SHARD_INDEX_CACHE):
        with open(SHARD_INDEX_CACHE, "r") as f:
            shard_lengths = json.load(f)
    else:
        shard_lengths = []
        for s in shards:
            with ipc.open_stream(s) as reader:
                col = reader.read_all().select(["label"])
                shard_lengths.append(len(col))
        with open(SHARD_INDEX_CACHE, "w") as f:
            json.dump(shard_lengths, f)
            
    shard_map = []
    for s_idx, (s, l) in enumerate(zip(shards, shard_lengths)):
        for local_i in range(l):
            shard_map.append((s, local_i))
            
    assert len(shard_map) == 36087, f"Expected 36087 rows, got {len(shard_map)}"
    return shards, shard_lengths, shard_map


def get_completed_indices():
    if not os.path.exists(CSV_PATH):
        return set()
    try:
        df = pd.read_csv(CSV_PATH, usecols=["index"])
        return set(df["index"].values)
    except Exception:
        return set()


def run_detection_chunk(chunk_size=1500, max_time_sec=95):
    completed = get_completed_indices()
    total_expected = 36087
    print(f"Total already completed: {len(completed)} / {total_expected}")
    if len(completed) >= total_expected:
        print("All 36,087 detections completed!")
        return 0
        
    shards, shard_lengths, shard_map = build_shard_index()
    
    # Determine the slice of indices to process
    remaining = [i for i in range(total_expected) if i not in completed]
    chunk_indices = remaining[:chunk_size]
    print(f"Processing chunk of {len(chunk_indices)} images (indices {chunk_indices[0]} to {chunk_indices[-1]})...")
    
    detector = get_face_detector(min_confidence=0.5)
    
    # Group chunk indices by shard to minimize disk re-reading
    by_shard = {}
    for global_idx in chunk_indices:
        s_path, local_idx = shard_map[global_idx]
        if s_path not in by_shard:
            by_shard[s_path] = []
        by_shard[s_path].append((global_idx, local_idx))
        
    records = []
    t0 = time.time()
    
    for s_path, items in by_shard.items():
        with ipc.open_stream(s_path) as reader:
            tbl = reader.read_all()
            images_col = tbl.column("image")
            labels_col = tbl.column("label")
            models_col = tbl.column("model")
            types_col = tbl.column("type")
            
            for global_idx, local_idx in items:
                lbl = labels_col[local_idx].as_py()
                mdl = models_col[local_idx].as_py()
                tp = types_col[local_idx].as_py()
                generator_name = mdl  # "reddit"
                
                img_data = images_col[local_idx].as_py()
                b = img_data.get("bytes")
                
                if b is None or len(b) == 0:
                    records.append({
                        "index": global_idx,
                        "generator": generator_name,
                        "label": lbl,
                        "n_faces": 0,
                        "box": "",
                        "confidence": "",
                        "status": "unreadable",
                        "width": 0,
                        "height": 0,
                        "format": "",
                        "bytes": 0,
                    })
                    continue
                    
                sz_bytes = len(b)
                try:
                    with Image.open(io.BytesIO(b)) as im:
                        w, h = im.size
                        fmt = im.format if im.format else "JPEG"
                        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                except Exception:
                    records.append({
                        "index": global_idx,
                        "generator": generator_name,
                        "label": lbl,
                        "n_faces": 0,
                        "box": "",
                        "confidence": "",
                        "status": "unreadable",
                        "width": 0,
                        "height": 0,
                        "format": "UNKNOWN",
                        "bytes": sz_bytes,
                    })
                    continue
                    
                # Face detection
                raw_dets = detect_faces(im_rgb, detector)
                
                if len(raw_dets) == 0:
                    records.append({
                        "index": global_idx,
                        "generator": generator_name,
                        "label": lbl,
                        "n_faces": 0,
                        "box": "",
                        "confidence": "",
                        "status": "no_face",
                        "width": w,
                        "height": h,
                        "format": fmt,
                        "bytes": sz_bytes,
                    })
                else:
                    # Filter valid faces >= MIN_FACE_PX (40)
                    valid_dets = [d for d in raw_dets if d["box"][2] >= MIN_FACE_PX and d["box"][3] >= MIN_FACE_PX]
                    if len(valid_dets) == 0:
                        records.append({
                            "index": global_idx,
                            "generator": generator_name,
                            "label": lbl,
                            "n_faces": len(raw_dets),
                            "box": "",
                            "confidence": "",
                            "status": "too_small",
                            "width": w,
                            "height": h,
                            "format": fmt,
                            "bytes": sz_bytes,
                        })
                    elif len(valid_dets) == 1:
                        d0 = valid_dets[0]
                        bx, by, bw, bh = d0["box"]
                        box_str = f"({int(bx)},{int(by)},{int(bw)},{int(bh)})"
                        conf = float(d0["score"])
                        records.append({
                            "index": global_idx,
                            "generator": generator_name,
                            "label": lbl,
                            "n_faces": 1,
                            "box": box_str,
                            "confidence": f"{conf:.4f}",
                            "status": "ok",
                            "width": w,
                            "height": h,
                            "format": fmt,
                            "bytes": sz_bytes,
                        })
                    else:
                        # 2+ valid faces: check dominant face rule (score_0 - score_1 >= 0.15)
                        score_0 = valid_dets[0]["score"]
                        score_1 = valid_dets[1]["score"]
                        d0 = valid_dets[0]
                        bx, by, bw, bh = d0["box"]
                        box_str = f"({int(bx)},{int(by)},{int(bw)},{int(bh)})"
                        conf = float(d0["score"])
                        
                        if (score_0 - score_1) >= 0.15:
                            status_val = "ok"
                        else:
                            status_val = "multi_face"
                            
                        records.append({
                            "index": global_idx,
                            "generator": generator_name,
                            "label": lbl,
                            "n_faces": len(valid_dets),
                            "box": box_str,
                            "confidence": f"{conf:.4f}",
                            "status": status_val,
                            "width": w,
                            "height": h,
                            "format": fmt,
                            "bytes": sz_bytes,
                        })

    t1 = time.time()
    elapsed = t1 - t0
    sec_per_img = elapsed / len(records) if records else 0.0
    print(f"Processed {len(records)} images in {elapsed:.2f} s ({sec_per_img:.4f} s/image, {len(records)/elapsed:.1f} img/s)")
    
    # Write to CSV
    df_chunk = pd.DataFrame(records)
    write_header = not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0
    df_chunk.to_csv(CSV_PATH, mode="a", index=False, header=write_header)
    
    # Cumulative stats
    df_all = pd.read_csv(CSV_PATH)
    print(f"\nChunk status breakdown ({len(records)} images):")
    print(df_chunk["status"].value_counts().to_string())
    print(f"\nCumulative detections status breakdown ({len(df_all)} / {total_expected} images):")
    print(df_all["status"].value_counts().to_string())
    
    return len(records)


def print_final_table():
    if not os.path.exists(CSV_PATH):
        print("openfake_detections.csv does not exist yet.")
        return
        
    df = pd.read_csv(CSV_PATH)
    print("\n" + "=" * 90)
    print(f"OPENFAKE FACE DETECTION SUMMARY (TOTAL IMAGES: {len(df)})")
    print("=" * 90)
    
    # Group by generator and label
    groups = df.groupby(["generator", "label"])
    summary = []
    
    for (gen, lbl), group in groups:
        n_imgs = len(group)
        n_ok = sum(group["status"] == "ok")
        n_no_face = sum(group["status"] == "no_face")
        n_too_small = sum(group["status"] == "too_small")
        n_multi_face = sum(group["status"] == "multi_face")
        n_unreadable = sum(group["status"] == "unreadable")
        
        summary.append({
            "Generator": gen,
            "Class": lbl,
            "Images": n_imgs,
            "Usable Faces (ok)": n_ok,
            "Usable %": f"{n_ok / n_imgs * 100:.1f}%",
            "No Face": n_no_face,
            "Too Small (<40px)": n_too_small,
            "Multi Face": n_multi_face,
            "Unreadable": n_unreadable,
        })
        
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_size", type=int, default=1500)
    parser.add_argument("--print_summary", action="store_true")
    args = parser.parse_args()
    
    if args.print_summary:
        print_final_table()
    else:
        run_detection_chunk(chunk_size=args.chunk_size)

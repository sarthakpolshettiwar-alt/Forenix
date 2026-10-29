"""
module3/inventory_openfake.py

Phase 2: Inventory of OpenFake (reddit subset)
- Features, columns, and dtypes
- Label definitions and meaning (from dataset README)
- Generator/model column and counts
- Format and size distributions per class (width, height, bytes, format)
- License text and README details
- Generates 8 example contact sheets (4 real, 4 fake) in C:\Dataset\modern_checks\
"""

import os
import sys
import glob
import io
import math
import collections
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pyarrow.ipc as ipc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKS_DIR = r"C:\Dataset\modern_checks"
os.makedirs(CHECKS_DIR, exist_ok=True)

DATASET_PATH = r"C:\Dataset\modern\OpenFake\test"


def sample_inventory_and_sheets():
    shards = sorted(glob.glob(os.path.join(DATASET_PATH, "data-*.arrow")))
    print(f"Inspecting {len(shards)} shards in {DATASET_PATH}...")
    
    real_images_for_sheets = []
    fake_images_for_sheets = []
    
    stats = {
        "real": {"widths": [], "heights": [], "bytes": [], "formats": collections.Counter()},
        "fake": {"widths": [], "heights": [], "bytes": [], "formats": collections.Counter()}
    }
    
    # We will sample shards evenly to get distribution and 64 real + 64 fake images for sheets
    # 50 shards, sample across shards
    sampled_count = 0
    for s_idx, s in enumerate(shards):
        with ipc.open_stream(s) as reader:
            tbl = reader.read_all()
            labels = tbl.column("label").to_pylist()
            images_struct = tbl.column("image")
            
            # Stride sampling for size/format distribution
            stride = max(1, len(tbl) // 30)  # ~30 samples per shard = ~1500 images sampled
            for i in range(0, len(tbl), stride):
                lbl = labels[i]
                img_data = images_struct[i].as_py()
                b = img_data.get("bytes")
                if b is not None:
                    sz_bytes = len(b)
                    stats[lbl]["bytes"].append(sz_bytes)
                    try:
                        with Image.open(io.BytesIO(b)) as im:
                            w, h = im.size
                            fmt = im.format if im.format else "UNKNOWN"
                            stats[lbl]["widths"].append(w)
                            stats[lbl]["heights"].append(h)
                            stats[lbl]["formats"][fmt] += 1
                    except Exception:
                        pass
                        
            # Collect images for 8 example sheets (64 real = 4 sheets of 16, 64 fake = 4 sheets of 16)
            for i in range(len(tbl)):
                lbl = labels[i]
                if lbl == "real" and len(real_images_for_sheets) < 64:
                    img_data = images_struct[i].as_py()
                    b = img_data.get("bytes")
                    if b:
                        try:
                            with Image.open(io.BytesIO(b)) as im:
                                real_images_for_sheets.append(im.convert("RGB"))
                        except Exception:
                            pass
                elif lbl == "fake" and len(fake_images_for_sheets) < 64:
                    img_data = images_struct[i].as_py()
                    b = img_data.get("bytes")
                    if b:
                        try:
                            with Image.open(io.BytesIO(b)) as im:
                                fake_images_for_sheets.append(im.convert("RGB"))
                        except Exception:
                            pass

    print(f"Sampled {len(stats['real']['bytes'])} real and {len(stats['fake']['bytes'])} fake images for size/format distributions.")
    print(f"Collected {len(real_images_for_sheets)} real and {len(fake_images_for_sheets)} fake images for contact sheets.")
    
    # Generate 4 real sheets
    for sheet_idx in range(4):
        batch = real_images_for_sheets[sheet_idx * 16 : (sheet_idx + 1) * 16]
        sheet = make_sheet(batch, f"OpenFake Reddit Reals - Sheet {sheet_idx + 1}/4")
        sp = os.path.join(CHECKS_DIR, f"real_sheet_{sheet_idx + 1}.png")
        sheet.save(sp)
        print(f"Saved real sheet: {sp}")
        
    # Generate 4 fake sheets
    for sheet_idx in range(4):
        batch = fake_images_for_sheets[sheet_idx * 16 : (sheet_idx + 1) * 16]
        sheet = make_sheet(batch, f"OpenFake Reddit Fakes - Sheet {sheet_idx + 1}/4")
        sp = os.path.join(CHECKS_DIR, f"fake_sheet_{sheet_idx + 1}.png")
        sheet.save(sp)
        print(f"Saved fake sheet: {sp}")
        
    return stats


def make_sheet(images, title):
    cell_w, cell_h = 160, 160
    ncols = 4
    nrows = 4
    sheet = Image.new("RGB", (ncols * cell_w, nrows * cell_h + 30), color=(25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), title, fill=(255, 255, 255))
    
    for k, im in enumerate(images[:16]):
        r = k // ncols
        c = k % ncols
        thumb = im.resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        sheet.paste(thumb, (c * cell_w, r * cell_h + 30))
        
    return sheet


def print_distributions(stats):
    print("\n" + "=" * 80)
    print("OPENFAKE IMAGE FORMAT AND SIZE DISTRIBUTIONS PER CLASS")
    print("=" * 80)
    
    for cls in ["real", "fake"]:
        w = np.array(stats[cls]["widths"])
        h = np.array(stats[cls]["heights"])
        b = np.array(stats[cls]["bytes"]) / 1024.0  # KB
        fmts = stats[cls]["formats"]
        total_fmt = sum(fmts.values())
        
        print(f"\nClass: {cls.upper()} (Sample size N = {len(w)}):")
        print(f"  Width (min / median / max):  {np.min(w)} / {np.median(w):.0f} / {np.max(w)} px")
        print(f"  Height (min / median / max): {np.min(h)} / {np.median(h):.0f} / {np.max(h)} px")
        print(f"  File size (min / median / max): {np.min(b):.1f} / {np.median(b):.1f} / {np.max(b):.1f} KB")
        print("  Format breakdown:")
        for fmt, cnt in fmts.most_common():
            print(f"    {fmt}: {cnt} ({cnt / total_fmt * 100:.1f}%)")


if __name__ == "__main__":
    stats = sample_inventory_and_sheets()
    print_distributions(stats)

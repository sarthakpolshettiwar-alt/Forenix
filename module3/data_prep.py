"""
module3/data_prep.py

Step 2: Data Preparation & Integrity Pipeline for Module 3 (Deepfake Detection)
Phases 0-6: Inspect, Sample, Extract, Audit, Deduplicate, and Leakage-Safe Splits.
"""

import os
import sys
import io
import time
import json
import random
import hashlib
import zipfile
import argparse
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional, Any, Set

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import imagehash
from tqdm import tqdm
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

# =====================================================================
# CONFIGURATION CONSTANTS (Fixed random seed = 42 everywhere)
# =====================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ZIP_X140K = r"C:\Dataset\140k real and fake.zip"
ZIP_FFHQ = r"C:\Dataset\ffhq faces.zip"
ZIP_SG3 = r"C:\Dataset\StyleGAN3.zip"

RAW_DIR = r"C:\Dataset\raw"
MANIFESTS_DIR = r"C:\Dataset\manifests"
DUP_CHECKS_DIR = r"C:\Dataset\manifests\dup_checks"

TARGET_FFHQ_REAL = 12000
TARGET_X140K_REAL = 12000
TARGET_SG3_REAL = None  # ALL
TARGET_SG3_FAKE = None  # ALL
TARGET_X140K_FAKE = 16000

CAP_TOTAL_REAL_AFTER_DEDUP = 20000
MAX_X140K_FAKE_VAL = 2000

# 64-bit perceptual hash: 5 bands (13, 13, 13, 13, 12) for Hamming distance <= 4
BAND_SHIFTS = [51, 38, 25, 12, 0]
BAND_MASKS = [0x1FFF, 0x1FFF, 0x1FFF, 0x1FFF, 0xFFF]
HAMMING_THRESHOLD = 4

# Standard IJG 50 quantization luminance table for JPEG quality estimation
STD_LUM_TABLE = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
]


def estimate_jpeg_quality(qtable: Optional[List[int]]) -> Optional[int]:
    """Estimates JPEG quality factor (1-100) from DQT luminance table."""
    if not qtable or len(qtable) < 64:
        return None
    ratios = [q / s for q, s in zip(qtable[:64], STD_LUM_TABLE)]
    avg_ratio = sum(ratios) / len(ratios)
    scale = avg_ratio * 100
    if scale <= 100:
        quality = round(100 - scale / 2)
    else:
        quality = round(5000 / scale)
    return int(max(1, min(100, quality)))


def is_safe_zip_path(target_folder: str, path: str) -> bool:
    """Zip-slip safety check: ensures path resolves strictly within target_folder."""
    abs_target = os.path.abspath(target_folder)
    abs_dest = os.path.abspath(path)
    return abs_dest.startswith(abs_target + os.sep) or abs_dest == abs_target


# =====================================================================
# UNION-FIND (DISJOINT SET UNION)
# =====================================================================
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, i: int) -> int:
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                self.parent[root_i] = root_j
            elif self.rank[root_i] > self.rank[root_j]:
                self.parent[root_j] = root_i
            else:
                self.parent[root_j] = root_i
                self.rank[root_i] += 1
            return True
        return False


# =====================================================================
# PIPELINE EXECUTION
# =====================================================================
def run_phase0_precheck():
    print("=== PHASE 0: PRE-CHECK ===")
    print("Interpreter:", sys.executable)
    print("Python Version:", sys.version)
    
    # Check GPU / PyTorch
    try:
        import torch
        print("PyTorch:", torch.__version__)
        print("CUDA Available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA Device:", torch.cuda.get_device_name(0))
    except ImportError:
        print("Warning: torch not imported")

    # Check zip existence and size
    zips = [ZIP_X140K, ZIP_FFHQ, ZIP_SG3]
    for zp in zips:
        if not os.path.exists(zp):
            raise FileNotFoundError(f"Missing required archive: {zp}")
        size = os.path.getsize(zp)
        print(f"Archive: {zp} -> {size} bytes ({size / (1024**2):.2f} MB)")

    print("Phase 0 check passed.\n")


def run_phase1_inspect(dry_run: bool = False) -> Dict[str, Any]:
    print("=== PHASE 1: INSPECT ZIPS WITHOUT EXTRACTING ===")
    sources = {
        'x140k': ZIP_X140K,
        'ffhq': ZIP_FFHQ,
        'sg3': ZIP_SG3
    }
    
    inspection_results = {}
    table_rows = []

    for src, zpath in sources.items():
        print(f"\n--- Inspecting {src}: {zpath} ---")
        with zipfile.ZipFile(zpath, 'r') as zf:
            infolist = zf.infolist()
            ext_counts = Counter()
            folder_counts = Counter()
            non_images = []
            samples_by_folder = defaultdict(list)

            for info in infolist:
                if info.is_dir():
                    continue
                filename = info.filename
                _, ext = os.path.splitext(filename.lower())
                parts = filename.split('/')
                folder = '/'.join(parts[:-1]) if len(parts) > 1 else '<root>'

                if ext in {'.jpg', '.jpeg', '.png', '.webp'}:
                    ext_counts[ext] += 1
                    folder_counts[folder] += 1
                    if len(samples_by_folder[folder]) < 10:
                        samples_by_folder[folder].append(parts[-1])
                else:
                    non_images.append(filename)

            print(f"Total entries: {len(infolist)}")
            print("Image extension counts:", dict(ext_counts))
            print(f"Non-image files ({len(non_images)}):", non_images[:10])

            # Label encoding rules:
            # x140k: real_vs_fake/real-vs-fake/{split}/{label_str}/...
            # ffhq: thumbnails128x128 -> real
            # sg3: 'Real faces' -> real, 'Fake faces' -> fake
            for folder, count in sorted(folder_counts.items()):
                if src == 'x140k':
                    folder_leaf = folder.split('/')[-1].lower()
                    if folder_leaf == 'real':
                        label = 'real (0)'
                    elif folder_leaf == 'fake':
                        label = 'fake (1)'
                    else:
                        label = 'AMBIGUOUS'
                elif src == 'ffhq':
                    label = 'real (0)'
                elif src == 'sg3':
                    if 'real' in folder.lower():
                        label = 'real (0)'
                    elif 'fake' in folder.lower():
                        label = 'fake (1)'
                    else:
                        label = 'AMBIGUOUS'
                else:
                    label = 'AMBIGUOUS'

                if label == 'AMBIGUOUS':
                    raise ValueError(f"Ambiguous label for folder '{folder}' in {src}")

                table_rows.append({
                    "source": src,
                    "folder": folder,
                    "label": label,
                    "image count": count
                })
                print(f"  Folder: {folder} | Label: {label} | Count: {count}")
                print(f"    Sample names: {samples_by_folder[folder][:5]}")

            inspection_results[src] = {
                "total_entries": len(infolist),
                "ext_counts": dict(ext_counts),
                "non_images": non_images,
                "folder_counts": dict(folder_counts),
                "samples_by_folder": dict(samples_by_folder)
            }

    summary_df = pd.DataFrame(table_rows)
    print("\n=== SUMMARY TABLE (source | folder | label | image count) ===")
    print(summary_df.to_string(index=False))

    if dry_run:
        print("\n[--dry-run enabled] Inspection complete. Exiting.")
        sys.exit(0)

    return inspection_results


def run_phase2_sample_and_extract() -> List[Dict[str, Any]]:
    print("\n=== PHASE 2: BUILD CANDIDATE SAMPLE & EXTRACT ===")
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)
    os.makedirs(DUP_CHECKS_DIR, exist_ok=True)

    candidates = []

    # 1. FFHQ: ~12,000 random real from 70,000
    print(f"Sampling ffhq real images (target: {TARGET_FFHQ_REAL})...")
    with zipfile.ZipFile(ZIP_FFHQ, 'r') as zf:
        ffhq_entries = sorted([
            f.filename for f in zf.infolist()
            if not f.is_dir() and f.filename.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        print(f"  Total ffhq real available: {len(ffhq_entries)}")
        sampled_ffhq = random.Random(SEED).sample(ffhq_entries, min(TARGET_FFHQ_REAL, len(ffhq_entries)))
        for entry in sampled_ffhq:
            candidates.append({
                "source": "ffhq",
                "zip_path": ZIP_FFHQ,
                "zip_entry": entry,
                "label": 0,
                "label_str": "real",
                "original_split": None,
                "basename": os.path.basename(entry)
            })

    # 2. X140K: ~12,000 real and ~16,000 fake
    print(f"Sampling x140k real (target: {TARGET_X140K_REAL}) and fake (target: {TARGET_X140K_FAKE})...")
    with zipfile.ZipFile(ZIP_X140K, 'r') as zf:
        x140k_reals = []
        x140k_fakes = []
        for f in zf.infolist():
            if f.is_dir() or not f.filename.lower().endswith('.jpg'):
                continue
            parts = f.filename.split('/')
            orig_split = parts[2] if len(parts) > 3 else "unknown"
            if len(parts) >= 4:
                folder_leaf = parts[-2].lower()
                if folder_leaf == 'real':
                    x140k_reals.append((f.filename, orig_split))
                elif folder_leaf == 'fake':
                    x140k_fakes.append((f.filename, orig_split))

        x140k_reals.sort()
        x140k_fakes.sort()
        print(f"  Total x140k real available: {len(x140k_reals)}")
        print(f"  Total x140k fake available: {len(x140k_fakes)}")

        sampled_x140k_real = random.Random(SEED).sample(x140k_reals, min(TARGET_X140K_REAL, len(x140k_reals)))
        sampled_x140k_fake = random.Random(SEED).sample(x140k_fakes, min(TARGET_X140K_FAKE, len(x140k_fakes)))

        for entry, orig_split in sampled_x140k_real:
            candidates.append({
                "source": "x140k",
                "zip_path": ZIP_X140K,
                "zip_entry": entry,
                "label": 0,
                "label_str": "real",
                "original_split": orig_split,
                "basename": os.path.basename(entry)
            })

        for entry, orig_split in sampled_x140k_fake:
            candidates.append({
                "source": "x140k",
                "zip_path": ZIP_X140K,
                "zip_entry": entry,
                "label": 1,
                "label_str": "fake",
                "original_split": orig_split,
                "basename": os.path.basename(entry)
            })

    # 3. StyleGAN3: ALL real (10,000) and ALL fake (10,000)
    print("Sampling sg3 real (ALL) and fake (ALL)...")
    with zipfile.ZipFile(ZIP_SG3, 'r') as zf:
        sg3_reals = []
        sg3_fakes = []
        for f in zf.infolist():
            if f.is_dir() or not f.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            if 'real faces/' in f.filename.lower():
                sg3_reals.append(f.filename)
            elif 'fake faces/' in f.filename.lower():
                sg3_fakes.append(f.filename)

        sg3_reals.sort()
        sg3_fakes.sort()
        print(f"  Total sg3 real available: {len(sg3_reals)} (taking all)")
        print(f"  Total sg3 fake available: {len(sg3_fakes)} (taking all)")

        for entry in sg3_reals:
            candidates.append({
                "source": "sg3",
                "zip_path": ZIP_SG3,
                "zip_entry": entry,
                "label": 0,
                "label_str": "real",
                "original_split": None,
                "basename": os.path.basename(entry)
            })

        for entry in sg3_fakes:
            candidates.append({
                "source": "sg3",
                "zip_path": ZIP_SG3,
                "zip_entry": entry,
                "label": 1,
                "label_str": "fake",
                "original_split": None,
                "basename": os.path.basename(entry)
            })

    print(f"\nTotal candidate images to extract: {len(candidates)}")
    cand_counts = Counter((c["source"], c["label_str"]) for c in candidates)
    for (src, lbl), cnt in sorted(cand_counts.items()):
        print(f"  Candidate ({src}, {lbl}): {cnt}")

    # Selective extraction
    print("\nExtracting candidates to C:\\Dataset\\raw\\<source>\\<label>\\...")
    # Group candidates by zip_path for faster streaming
    by_zip = defaultdict(list)
    for cand in candidates:
        by_zip[cand["zip_path"]].append(cand)

    for zip_path, zip_cands in by_zip.items():
        src_name = zip_cands[0]["source"]
        print(f"  Extracting {len(zip_cands)} files from {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for cand in tqdm(zip_cands, desc=f"Extracting {src_name}"):
                dest_folder = os.path.join(RAW_DIR, cand["source"], cand["label_str"])
                os.makedirs(dest_folder, exist_ok=True)
                dest_filename = f"{cand['source']}_{cand['basename']}"
                dest_path = os.path.join(dest_folder, dest_filename)

                # Zip-slip check
                if not is_safe_zip_path(dest_folder, dest_path):
                    raise SecurityError(f"Zip-slip path traversal attempt: {dest_path}")

                cand["dest_path"] = dest_path

                # If file already extracted and non-zero size, skip rewriting
                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                    continue

                with zf.open(cand["zip_entry"]) as src_file, open(dest_path, "wb") as dst_file:
                    dst_file.write(src_file.read())

    print("Candidate extraction complete.\n")
    return candidates


def run_phase3_metadata_and_corruption(candidates: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("=== PHASE 3: METADATA & CORRUPTION CHECK ===")
    records = []
    dropped_records = []

    for idx, cand in enumerate(tqdm(candidates, desc="Auditing images")):
        filepath = cand["dest_path"]
        file_id = f"img_{idx:06d}"
        cand["id"] = file_id

        if not os.path.exists(filepath):
            dropped_records.append({
                "id": file_id,
                "path": filepath,
                "source": cand["source"],
                "label": cand["label"],
                "reason": "corrupt",
                "details": "File does not exist on disk"
            })
            continue

        try:
            file_bytes = open(filepath, "rb").read()
            file_size = len(file_bytes)
            file_sha256 = hashlib.sha256(file_bytes).hexdigest()

            with Image.open(io.BytesIO(file_bytes)) as img:
                img.load()  # Full decode verification
                width, height = img.size
                img_mode = img.mode
                img_format = img.format or "UNKNOWN"

                # Perceptual hash for Phase 5
                ph = imagehash.phash(img, hash_size=8)
                phash_hex = str(ph)
                phash_int = int(phash_hex, 16)

                # Estimate JPEG quality
                q_tables = getattr(img, "quantization", None)
                jpeg_quality = estimate_jpeg_quality(q_tables.get(0)) if (q_tables and 0 in q_tables) else None

            _, ext = os.path.splitext(filepath.lower())

            records.append({
                "id": file_id,
                "path": filepath,
                "source": cand["source"],
                "label": cand["label"],
                "label_str": cand["label_str"],
                "original_split": cand["original_split"],
                "width": width,
                "height": height,
                "mode": img_mode,
                "format": img_format,
                "ext": ext,
                "file_size": file_size,
                "sha256": file_sha256,
                "phash": phash_hex,
                "phash_int": phash_int,
                "jpeg_quality": jpeg_quality
            })

        except Exception as e:
            dropped_records.append({
                "id": file_id,
                "path": filepath,
                "source": cand["source"],
                "label": cand["label"],
                "reason": "corrupt",
                "details": f"PIL decode error: {type(e).__name__} - {str(e)}"
            })

    df = pd.DataFrame(records)
    dropped_df = pd.DataFrame(dropped_records)

    print(f"Total valid readable images: {len(df)}")
    print(f"Total dropped corrupt images: {len(dropped_df)}")
    if len(dropped_df) > 0:
        print("Dropped corrupt images sample:")
        print(dropped_df.head(10).to_string())

    return df, dropped_df


def run_phase4_shortcut_audit(df: pd.DataFrame) -> Dict[str, Any]:
    print("\n=== PHASE 4: SHORTCUT AUDIT ===")
    audit_results = {}

    print("--- Distribution per (source, label) ---")
    grouped = df.groupby(["source", "label_str"])
    stats_list = []

    for (src, lbl), group in grouped:
        wh_counts = group.apply(lambda r: f"{r['width']}x{r['height']}", axis=1).value_counts().head(5).to_dict()
        fmt_counts = group["format"].value_counts().to_dict()
        ext_counts = group["ext"].value_counts().to_dict()
        median_size = float(group["file_size"].median())
        jq_valid = group["jpeg_quality"].dropna()
        jq_stats = {
            "count": int(len(jq_valid)),
            "median": float(jq_valid.median()) if len(jq_valid) > 0 else None,
            "min": float(jq_valid.min()) if len(jq_valid) > 0 else None,
            "max": float(jq_valid.max()) if len(jq_valid) > 0 else None
        }

        row_stat = {
            "source": src,
            "label": lbl,
            "count": int(len(group)),
            "top_resolutions": wh_counts,
            "formats": fmt_counts,
            "extensions": ext_counts,
            "median_file_size_bytes": median_size,
            "jpeg_quality": jq_stats
        }
        stats_list.append(row_stat)

        print(f"[{src} | {lbl}] (Count: {len(group)})")
        print(f"  Top Resolutions: {wh_counts}")
        print(f"  Formats: {fmt_counts} | Exts: {ext_counts}")
        print(f"  Median Size: {median_size:.0f} bytes ({median_size / 1024:.1f} KB)")
        if jq_stats["count"] > 0:
            print(f"  JPEG Quality: Median {jq_stats['median']}, Min {jq_stats['min']}, Max {jq_stats['max']}")

    # Shortcut predictability model
    print("\n--- Testing Label Predictability from Metadata [width, height, is_jpeg, file_size] ---")
    features_df = pd.DataFrame({
        "width": df["width"],
        "height": df["height"],
        "is_jpeg": (df["format"] == "JPEG").astype(int),
        "file_size": df["file_size"]
    })
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        features_df, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # 1. Decision Tree (max_depth=3)
    dt = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    dt.fit(X_train, y_train)
    dt_preds = dt.predict(X_test)
    dt_probs = dt.predict_proba(X_test)[:, 1]
    dt_acc = accuracy_score(y_test, dt_preds)
    dt_auc = roc_auc_score(y_test, dt_probs)

    # 2. Logistic Regression
    lr = LogisticRegression(random_state=SEED, max_iter=1000)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    lr_probs = lr.predict_proba(X_test)[:, 1]
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_auc = roc_auc_score(y_test, lr_probs)

    print(f"DecisionTree (depth=3): Accuracy = {dt_acc:.4f}, AUC = {dt_auc:.4f}")
    print(f"LogisticRegression:     Accuracy = {lr_acc:.4f}, AUC = {lr_auc:.4f}")

    # Feature importance
    feature_names = list(features_df.columns)
    importances = dict(zip(feature_names, dt.feature_importances_))
    print("DecisionTree Feature Importances:", importances)

    shortcut_exists = (dt_acc > 0.65 or lr_acc > 0.65)
    print(f"\nMetadata Shortcut Flag: {'HIGH SHORTCUT RISK' if shortcut_exists else 'LOW RISK'}")
    if shortcut_exists:
        responsible = [f for f, imp in importances.items() if imp > 0.1]
        print(f"  WARNING: Label is strongly predictable from metadata alone! Responsible features: {responsible}")
        print("  Reason: FFHQ real images are 128x128 PNG thumbnails, whereas StyleGAN fakes are 256x256.")

    audit_results = {
        "group_stats": stats_list,
        "shortcut_test": {
            "decision_tree": {"accuracy": float(dt_acc), "auc": float(dt_auc), "importances": importances},
            "logistic_regression": {"accuracy": float(lr_acc), "auc": float(lr_auc)},
            "shortcut_exists": bool(shortcut_exists),
            "features_tested": feature_names
        }
    }
    return audit_results


def run_phase5_deduplication(df: pd.DataFrame, dropped_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    print("\n=== PHASE 5: EXACT + NEAR-DUPLICATE DETECTION ===")
    n = len(df)
    phash_ints = df["phash_int"].values
    sha256s = df["sha256"].values

    # Exact duplicate check via SHA256
    sha_to_indices = defaultdict(list)
    for idx, s in enumerate(sha256s):
        sha_to_indices[s].append(idx)

    # Near duplicate check via Banding trick (5 bands: 13, 13, 13, 13, 12)
    print("Building pigeonhole/banded hash index for 64-bit pHash...")
    candidates_set = set()
    for b_idx in range(5):
        shift = BAND_SHIFTS[b_idx]
        mask = BAND_MASKS[b_idx]
        buckets = defaultdict(list)
        for idx in range(n):
            b_val = (phash_ints[idx] >> shift) & mask
            buckets[b_val].append(idx)

        for bucket in buckets.values():
            if len(bucket) > 1:
                # Add pairs
                for i_pos in range(len(bucket)):
                    for j_pos in range(i_pos + 1, len(bucket)):
                        u, v = bucket[i_pos], bucket[j_pos]
                        if u > v:
                            u, v = v, u
                        candidates_set.add((u, v))

    print(f"Total candidate pairs from banding: {len(candidates_set)}")

    # Verify candidates exactly & calculate Hamming distance distribution 0..8
    dist_counts = Counter()
    verified_pairs = []
    pairs_by_distance = defaultdict(list)

    for u, v in tqdm(candidates_set, desc="Verifying candidate pairs"):
        h_u = phash_ints[u]
        h_v = phash_ints[v]
        d = (h_u ^ h_v).bit_count()
        if d <= 8:
            dist_counts[d] += 1
            pairs_by_distance[d].append((u, v))
        if d <= HAMMING_THRESHOLD:
            verified_pairs.append((u, v, d))

    print(f"Verified pairs with Hamming distance <= {HAMMING_THRESHOLD}: {len(verified_pairs)}")
    print("Hamming distance pair distribution (0 to 8) within candidate set:")
    for d in range(9):
        print(f"  Distance {d}: {dist_counts[d]} pairs")

    # VALIDATE BANDING METHOD: Brute-force 2,000 random images
    print("\n--- Validating Banding Trick on 2,000 Random Images against Brute Force ---")
    val_indices = sorted(random.Random(SEED).sample(range(n), min(2000, n)))
    val_set = set(val_indices)

    # Brute-force ground truth on val_indices
    bf_pairs = set()
    for i_pos in range(len(val_indices)):
        u = val_indices[i_pos]
        h_u = phash_ints[u]
        for j_pos in range(i_pos + 1, len(val_indices)):
            v = val_indices[j_pos]
            h_v = phash_ints[v]
            if (h_u ^ h_v).bit_count() <= HAMMING_THRESHOLD:
                bf_pairs.add((u, v) if u < v else (v, u))

    # Banded pairs restricted to val_indices
    band_val_pairs = set()
    for u, v, d in verified_pairs:
        if u in val_set and v in val_set:
            band_val_pairs.add((u, v) if u < v else (v, u))

    print(f"Brute-force ground truth pairs in sample: {len(bf_pairs)}")
    print(f"Banded method pairs in sample:             {len(band_val_pairs)}")
    match = (bf_pairs == band_val_pairs)
    print(f"Banding Method Validation Match: {match}")
    if not match:
        missing = bf_pairs - band_val_pairs
        extra = band_val_pairs - bf_pairs
        print(f"Validation FAILED: missing={len(missing)}, extra={len(extra)}")
        raise AssertionError("Banding pigeonhole trick did not match brute force on validation sample!")

    # VISUAL CONTACT SHEETS: save 20 pairs at distances 0, 2, 4, 6
    print(f"\n--- Generating Visual Validation Contact Sheets in {DUP_CHECKS_DIR} ---")
    contact_sheet_paths = {}
    for target_d in [0, 2, 4, 6]:
        pairs_at_d = pairs_by_distance[target_d]
        print(f"Distance {target_d}: {len(pairs_at_d)} pairs available")
        if not pairs_at_d:
            continue
        sample_pairs = random.Random(SEED).sample(pairs_at_d, min(20, len(pairs_at_d)))

        # Create contact sheet (e.g., 4 columns x 5 rows)
        tile_w, tile_h = 256, 150  # side-by-side 128x128 + 22px text
        cols = 4
        rows = (len(sample_pairs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), color=(240, 240, 240))
        draw = ImageDraw.Draw(sheet)

        for p_idx, (u, v) in enumerate(sample_pairs):
            c = p_idx % cols
            r = p_idx // cols
            x_offset = c * tile_w
            y_offset = r * tile_h

            img1 = Image.open(df.iloc[u]["path"]).resize((128, 128))
            img2 = Image.open(df.iloc[v]["path"]).resize((128, 128))

            sheet.paste(img1, (x_offset, y_offset + 22))
            sheet.paste(img2, (x_offset + 128, y_offset + 22))

            lbl1 = f"{df.iloc[u]['source']}:{df.iloc[u]['label_str'][:1]}"
            lbl2 = f"{df.iloc[v]['source']}:{df.iloc[v]['label_str'][:1]}"
            caption = f"d={target_d} | {lbl1} vs {lbl2}"
            draw.text((x_offset + 10, y_offset + 4), caption, fill=(20, 20, 20))

        sheet_path = os.path.join(DUP_CHECKS_DIR, f"dup_dist_{target_d}.png")
        sheet.save(sheet_path)
        contact_sheet_paths[target_d] = sheet_path
        print(f"  Saved contact sheet: {sheet_path}")

    # BUILD CLUSTERS WITH UNION-FIND
    print("\n--- Building Clusters via Union-Find ---")
    uf = UnionFind(n)

    # 1. Exact SHA256 unions
    for s, idx_list in sha_to_indices.items():
        if len(idx_list) > 1:
            for k in range(1, len(idx_list)):
                uf.union(idx_list[0], idx_list[k])

    # 2. Near-duplicate pHash unions (Hamming distance <= 4)
    for u, v, d in verified_pairs:
        uf.union(u, v)

    # Group into clusters
    clusters = defaultdict(list)
    for idx in range(n):
        root = uf.find(idx)
        clusters[root].append(idx)

    print(f"Total raw clusters formed: {len(clusters)}")

    # CHECK LABEL CONFLICTS & CROSS-SOURCE OVERLAPS
    label_conflict_clusters = []
    conflict_indices = set()
    ffhq_x140k_overlap_count = 0
    real_fake_overlap_count = 0

    valid_clusters = {}

    for root, member_indices in clusters.items():
        labels = set(df.iloc[member_indices]["label"])
        sources = set(df.iloc[member_indices]["source"])

        # Cross-source overlaps
        if "ffhq" in sources and "x140k" in sources:
            if 0 in labels:
                ffhq_x140k_overlap_count += 1

        if len(labels) > 1:
            # Real vs Fake conflict!
            real_fake_overlap_count += 1
            label_conflict_clusters.append(root)
            for m in member_indices:
                conflict_indices.add(m)
                dropped_df = pd.concat([dropped_df, pd.DataFrame([{
                    "id": df.iloc[m]["id"],
                    "path": df.iloc[m]["path"],
                    "source": df.iloc[m]["source"],
                    "label": df.iloc[m]["label"],
                    "reason": "label_conflict",
                    "details": f"Cluster {root} contains mixed labels (real and fake)"
                }])], ignore_index=True)
        else:
            valid_clusters[root] = member_indices

    print(f"Clusters with LABEL CONFLICTS (real & fake): {len(label_conflict_clusters)} (Total dropped images: {len(conflict_indices)})")
    print(f"Clusters with FFHQ <-> X140k Real Overlap:   {ffhq_x140k_overlap_count}")
    print(f"Clusters with Real <-> Fake Overlap:          {real_fake_overlap_count}")

    # REPRESENTATIVE SELECTION PER CLUSTER
    # Rule: Prefer highest resolution (width * height), tie -> lowest path alphabetically
    kept_indices = []
    df_cluster_ids = [-1] * n

    for cluster_id_num, (root, member_indices) in enumerate(valid_clusters.items()):
        # Sort members by (-resolution, path)
        sorted_members = sorted(
            member_indices,
            key=lambda idx: (-(df.iloc[idx]["width"] * df.iloc[idx]["height"]), df.iloc[idx]["path"])
        )
        rep_idx = sorted_members[0]
        kept_indices.append(rep_idx)

        for m in member_indices:
            df_cluster_ids[m] = cluster_id_num
            if m != rep_idx:
                dropped_df = pd.concat([dropped_df, pd.DataFrame([{
                    "id": df.iloc[m]["id"],
                    "path": df.iloc[m]["path"],
                    "source": df.iloc[m]["source"],
                    "label": df.iloc[m]["label"],
                    "reason": "duplicate",
                    "details": f"Duplicate of rep {df.iloc[rep_idx]['id']} in cluster {cluster_id_num}"
                }])], ignore_index=True)

    df["cluster_id"] = df_cluster_ids
    dedup_df = df.iloc[kept_indices].copy().reset_index(drop=True)

    print(f"\nDedup complete: {len(df)} images -> {len(dedup_df)} unique clusters (dropped {len(df) - len(dedup_df)} duplicates/conflicts)")

    # Before / After counts per (source, label)
    print("\n--- Deduplication Counts Before and After per (source, label) ---")
    before_counts = df.groupby(["source", "label_str"]).size()
    after_counts = dedup_df.groupby(["source", "label_str"]).size()
    dedup_summary_table = []
    for key in before_counts.index:
        src, lbl = key
        b_cnt = before_counts.get(key, 0)
        a_cnt = after_counts.get(key, 0)
        dedup_summary_table.append({
            "source": src,
            "label": lbl,
            "before": b_cnt,
            "after": a_cnt,
            "dropped_duplicates": b_cnt - a_cnt
        })
        print(f"  [{src} | {lbl}]: Before={b_cnt} -> After={a_cnt} (Removed {b_cnt - a_cnt})")

    dedup_metrics = {
        "raw_clusters": len(clusters),
        "valid_clusters": len(valid_clusters),
        "label_conflicts": len(label_conflict_clusters),
        "label_conflict_images": len(conflict_indices),
        "ffhq_x140k_overlap_clusters": ffhq_x140k_overlap_count,
        "contact_sheets": contact_sheet_paths,
        "distance_distribution": dict(dist_counts),
        "dedup_summary_table": dedup_summary_table
    }

    return dedup_df, dropped_df, dedup_metrics


def run_phase6_splits(dedup_df: pd.DataFrame, dropped_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    print("\n=== PHASE 6: LEAKAGE-SAFE SPLITS ===")

    # Separate real and fake
    reals = dedup_df[dedup_df["label"] == 0].copy()
    fakes = dedup_df[dedup_df["label"] == 1].copy()

    print(f"Unique Real clusters: {len(reals)}")
    print(f"Unique Fake clusters: {len(fakes)}")

    # 1. Cap total real images at 20,000 AFTER dedup
    if len(reals) > CAP_TOTAL_REAL_AFTER_DEDUP:
        print(f"Capping real images from {len(reals)} to {CAP_TOTAL_REAL_AFTER_DEDUP} (random seed {SEED})...")
        # Stratified sampling by source
        real_sampled_indices = []
        for src, grp in reals.groupby("source"):
            frac = CAP_TOTAL_REAL_AFTER_DEDUP / len(reals)
            n_take = int(round(len(grp) * frac))
            sampled = grp.sample(n=min(n_take, len(grp)), random_state=SEED).index.tolist()
            real_sampled_indices.extend(sampled)

        # Adjust for rounding to exact cap
        if len(real_sampled_indices) > CAP_TOTAL_REAL_AFTER_DEDUP:
            real_sampled_indices = random.Random(SEED).sample(real_sampled_indices, CAP_TOTAL_REAL_AFTER_DEDUP)
        elif len(real_sampled_indices) < CAP_TOTAL_REAL_AFTER_DEDUP:
            remaining = list(set(reals.index) - set(real_sampled_indices))
            real_sampled_indices.extend(random.Random(SEED).sample(remaining, CAP_TOTAL_REAL_AFTER_DEDUP - len(real_sampled_indices)))

        dropped_reals = reals.loc[~reals.index.isin(real_sampled_indices)]
        for _, r in dropped_reals.iterrows():
            dropped_df = pd.concat([dropped_df, pd.DataFrame([{
                "id": r["id"],
                "path": r["path"],
                "source": r["source"],
                "label": r["label"],
                "reason": "cap",
                "details": f"Dropped to cap total real images at {CAP_TOTAL_REAL_AFTER_DEDUP}"
            }])], ignore_index=True)

        reals = reals.loc[real_sampled_indices].copy().reset_index(drop=True)
        print(f"Reals capped to: {len(reals)}")
    else:
        print(f"Total reals ({len(reals)}) is within cap of {CAP_TOTAL_REAL_AFTER_DEDUP}. Keeping all.")

    # 2. Split Real images: 70% train, 15% val, 15% test
    # Stratified by source
    train_reals, val_reals, test_reals = [], [], []

    for src, grp in reals.groupby("source"):
        grp_indices = grp.index.tolist()
        random.Random(SEED).shuffle(grp_indices)
        n_grp = len(grp_indices)
        n_tr = int(round(0.70 * n_grp))
        n_v = int(round(0.15 * n_grp))

        train_reals.extend(grp.loc[grp_indices[:n_tr]].to_dict("records"))
        val_reals.extend(grp.loc[grp_indices[n_tr:n_tr + n_v]].to_dict("records"))
        test_reals.extend(grp.loc[grp_indices[n_tr + n_v:]].to_dict("records"))

    print(f"Real split: Train={len(train_reals)}, Val={len(val_reals)}, Test={len(test_reals)} (Total={len(train_reals)+len(val_reals)+len(test_reals)})")

    # 3. Split Fake images:
    # sg3: 70% train, 15% val, 15% test_indist
    # x140k: up to 2,000 in val (for threshold tuning), ALL remaining in test_xgen (0 in train)
    sg3_fakes = fakes[fakes["source"] == "sg3"].to_dict("records")
    x140k_fakes = fakes[fakes["source"] == "x140k"].to_dict("records")

    random.Random(SEED).shuffle(sg3_fakes)
    random.Random(SEED).shuffle(x140k_fakes)

    n_sg3 = len(sg3_fakes)
    n_sg3_tr = int(round(0.70 * n_sg3))
    n_sg3_v = int(round(0.15 * n_sg3))

    train_sg3 = sg3_fakes[:n_sg3_tr]
    val_sg3 = sg3_fakes[n_sg3_tr:n_sg3_tr + n_sg3_v]
    test_indist_sg3 = sg3_fakes[n_sg3_tr + n_sg3_v:]

    n_x140k_val = min(MAX_X140K_FAKE_VAL, len(x140k_fakes))
    val_x140k = x140k_fakes[:n_x140k_val]
    test_xgen_x140k = x140k_fakes[n_x140k_val:]

    print(f"SG3 Fakes split:    Train={len(train_sg3)}, Val={len(val_sg3)}, Test_indist={len(test_indist_sg3)}")
    print(f"X140k Fakes split:  Train=0 (never in train), Val={len(val_x140k)}, Test_xgen={len(test_xgen_x140k)}")

    # 4. Construct Final Split Datasets
    # Manifest rows:
    manifest_rows = []

    # TRAIN: train_reals + train_sg3
    for r in train_reals:
        row = dict(r)
        row["split"] = "train"
        manifest_rows.append(row)
    for r in train_sg3:
        row = dict(r)
        row["split"] = "train"
        manifest_rows.append(row)

    # VAL: val_reals + val_sg3 + val_x140k
    for r in val_reals:
        row = dict(r)
        row["split"] = "val"
        manifest_rows.append(row)
    for r in val_sg3:
        row = dict(r)
        row["split"] = "val"
        manifest_rows.append(row)
    for r in val_x140k:
        row = dict(r)
        row["split"] = "val"
        manifest_rows.append(row)

    # TEST_INDIST: test_reals + test_indist_sg3
    for r in test_reals:
        row = dict(r)
        row["split"] = "test_indist"
        manifest_rows.append(row)
    for r in test_indist_sg3:
        row = dict(r)
        row["split"] = "test_indist"
        manifest_rows.append(row)

    # TEST_XGEN: test_reals + test_xgen_x140k
    for r in test_reals:
        row = dict(r)
        row["split"] = "test_xgen"
        manifest_rows.append(row)
    for r in test_xgen_x140k:
        row = dict(r)
        row["split"] = "test_xgen"
        manifest_rows.append(row)

    manifest_df = pd.DataFrame(manifest_rows)

    # Final split table
    print("\n=== FINAL SPLIT TABLE (split | label | source | count) ===")
    split_group = manifest_df.groupby(["split", "label", "source"]).size().reset_index(name="count")
    print(split_group.to_string(index=False))

    # Class balance per split
    print("\n--- Class Balance per Split ---")
    balance_report = {}
    for s in ["train", "val", "test_indist", "test_xgen"]:
        s_df = manifest_df[manifest_df["split"] == s]
        reals_cnt = len(s_df[s_df["label"] == 0])
        fakes_cnt = len(s_df[s_df["label"] == 1])
        ratio = (reals_cnt / fakes_cnt) if fakes_cnt > 0 else 0
        balance_report[s] = {
            "real": reals_cnt,
            "fake": fakes_cnt,
            "total": len(s_df),
            "ratio_real_to_fake": round(ratio, 4)
        }
        print(f"  {s}: Real={reals_cnt}, Fake={fakes_cnt}, Total={len(s_df)}, Ratio(Real:Fake) = {ratio:.2f}:1")

    split_metrics = {
        "split_table": split_group.to_dict("records"),
        "class_balance": balance_report
    }

    return manifest_df, dropped_df, split_metrics


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return super().default(obj)


def run_phase7_save_outputs(manifest_df: pd.DataFrame, dropped_df: pd.DataFrame, report_data: Dict[str, Any]):
    print("\n=== PHASE 7: SAVE OUTPUTS ===")
    manifest_csv = os.path.join(MANIFESTS_DIR, "manifest.csv")
    dropped_csv = os.path.join(MANIFESTS_DIR, "dropped.csv")
    report_json = os.path.join(MANIFESTS_DIR, "data_report.json")

    # Select and order required columns for manifest.csv:
    # id, path, source, label (0=real, 1=fake), original_split, split, width, height, format, ext, file_size, sha256, phash, cluster_id
    cols = [
        "id", "path", "source", "label", "original_split", "split",
        "width", "height", "format", "ext", "file_size", "sha256", "phash", "cluster_id"
    ]
    manifest_df[cols].to_csv(manifest_csv, index=False)
    print(f"Saved manifest: {manifest_csv} ({len(manifest_df)} rows)")

    dropped_df.to_csv(dropped_csv, index=False)
    print(f"Saved dropped: {dropped_csv} ({len(dropped_df)} rows)")

    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, cls=NumpyEncoder)
    print(f"Saved report json: {report_json}")


def main():
    parser = argparse.ArgumentParser(description="Step 2: Module 3 Data Preparation Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Only run Phase 0 and Phase 1 inspection, then exit")
    args = parser.parse_args()

    t_start = time.time()
    print("=" * 70)
    print("FORENIX MODULE 3 — STEP 2 DATA PREPARATION PIPELINE")
    print("=" * 70)

    # Phase 0
    run_phase0_precheck()

    # Phase 1
    inspection_res = run_phase1_inspect(dry_run=args.dry_run)

    # Phase 2
    candidates = run_phase2_sample_and_extract()

    # Phase 3
    raw_df, dropped_df = run_phase3_metadata_and_corruption(candidates)

    # Phase 4
    audit_res = run_phase4_shortcut_audit(raw_df)

    # Phase 5
    dedup_df, dropped_df, dedup_res = run_phase5_deduplication(raw_df, dropped_df)

    # Phase 6
    manifest_df, dropped_df, split_res = run_phase6_splits(dedup_df, dropped_df)

    # Phase 7
    full_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "seed": SEED,
            "target_ffhq_real": TARGET_FFHQ_REAL,
            "target_x140k_real": TARGET_X140K_REAL,
            "target_sg3_real": "ALL (10,000)",
            "target_sg3_fake": "ALL (10,000)",
            "target_x140k_fake": TARGET_X140K_FAKE,
            "cap_total_real_after_dedup": CAP_TOTAL_REAL_AFTER_DEDUP,
            "max_x140k_fake_val": MAX_X140K_FAKE_VAL,
            "hamming_threshold": HAMMING_THRESHOLD
        },
        "inspection": inspection_res,
        "candidate_counts": len(candidates),
        "valid_images": len(raw_df),
        "dropped_corrupt": int((dropped_df["reason"] == "corrupt").sum()),
        "shortcut_audit": audit_res,
        "deduplication": dedup_res,
        "splits": split_res,
        "total_manifest_rows": len(manifest_df),
        "elapsed_seconds": round(time.time() - t_start, 2)
    }

    run_phase7_save_outputs(manifest_df, dropped_df, full_report)

    print("\n" + "=" * 70)
    print(f"DATA PREP PIPELINE FINISHED IN {time.time() - t_start:.2f} SECONDS")
    print("=" * 70)


if __name__ == "__main__":
    main()

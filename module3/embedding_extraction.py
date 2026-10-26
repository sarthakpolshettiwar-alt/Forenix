"""Module 3 Step 4: Frozen CLIP ViT-B/16 Feature Extraction.

Extracts frozen features from Step 3 face crops (harm128, harm, raw):
- cls_proj (512-d): visual_projection of pooler_output (image_embeds)
- cls_pre (768-d): pooler_output from vision_model
- cls_layers (12x768-d): CLS token from all 12 transformer encoder layers
"""

import os
import sys
import time
import argparse
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPVisionModelWithProjection, CLIPProcessor

# Config
MODEL_ID = "openai/clip-vit-base-patch16"
BATCH_SIZE = 64
FP16 = True
SEED = 42
OUT_DIR = r"C:\Dataset\embeddings"
MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
CHUNK_SIZE = 3000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_unique_manifest(manifest_path=MANIFEST_PATH):
    df = pd.read_csv(manifest_path)
    df_crops = df[df["crop_path_raw"].notna() & (df["crop_path_raw"] != "")]
    df_unique = df_crops.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
    return df_unique


def prove_equivalence():
    """PROVE equivalence with CLIPProcessor on 32 random crops: max abs difference < 1e-3."""
    set_seed(SEED)
    df_unique = get_unique_manifest()
    sample_df = df_unique.sample(n=32, random_state=SEED)
    paths = sample_df["crop_path_harm128"].tolist()

    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    images = [Image.open(p).convert("RGB") for p in paths]
    proc_out = processor(images=images, return_tensors="pt", do_resize=False, do_center_crop=False)
    proc_tensor = proc_out.pixel_values.numpy()

    custom_tensors = []
    for img in images:
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        norm = (arr - CLIP_MEAN) / CLIP_STD
        custom_tensors.append(norm)
    custom_tensor = np.stack(custom_tensors, axis=0)

    max_abs_diff = np.max(np.abs(proc_tensor - custom_tensor))
    print(f"Equivalence check on 32 random crops:")
    print(f"  Processor tensor shape: {proc_tensor.shape}, min: {proc_tensor.min():.4f}, max: {proc_tensor.max():.4f}")
    print(f"  Custom tensor shape:    {custom_tensor.shape}, min: {custom_tensor.min():.4f}, max: {custom_tensor.max():.4f}")
    print(f"  Max absolute difference: {max_abs_diff:.8e}")
    if max_abs_diff < 1e-3:
        print("  Result: PASS (< 1e-3)")
    else:
        print("  Result: FAIL (>= 1e-3)")
        sys.exit(1)
    return max_abs_diff


def load_model(device=DEVICE, fp16=FP16):
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_ID)
    model.eval()
    if fp16 and device == "cuda":
        model = model.to(device, dtype=torch.float16)
    else:
        model = model.to(device)
    return model


def preprocess_image_path(path):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    norm = (arr - CLIP_MEAN) / CLIP_STD
    return norm


def extract_chunk(variant, chunk_idx, chunk_size=CHUNK_SIZE, batch_size=BATCH_SIZE):
    set_seed(SEED)
    df_unique = get_unique_manifest()
    total_ids = len(df_unique)
    num_chunks = int(np.ceil(total_ids / chunk_size))

    if chunk_idx < 0 or chunk_idx >= num_chunks:
        raise ValueError(f"chunk_idx {chunk_idx} out of range [0, {num_chunks - 1}]")

    start_idx = chunk_idx * chunk_size
    end_idx = min(start_idx + chunk_size, total_ids)
    chunk_df = df_unique.iloc[start_idx:end_idx].reset_index(drop=True)

    col_name = f"crop_path_{variant}"
    if col_name not in chunk_df.columns:
        raise ValueError(f"Column {col_name} not found in manifest")

    chunk_ids = chunk_df["id"].values.astype(str)
    assert len(chunk_ids) == len(set(chunk_ids)), f"Duplicate IDs detected in chunk {chunk_idx}!"

    chunk_paths = chunk_df[col_name].tolist()

    shards_dir = os.path.join(OUT_DIR, variant, "shards")
    os.makedirs(shards_dir, exist_ok=True)

    shard_ids_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_ids.npy")
    shard_proj_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_cls_proj.npy")
    shard_pre_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_cls_pre.npy")
    shard_layers_file = os.path.join(shards_dir, f"shard_{chunk_idx:02d}_cls_layers.npy")

    # If already done, report and return
    if (os.path.exists(shard_ids_file) and os.path.exists(shard_proj_file) and
            os.path.exists(shard_pre_file) and os.path.exists(shard_layers_file)):
        stored_ids = np.load(shard_ids_file)
        if len(stored_ids) == len(chunk_ids) and (stored_ids == chunk_ids).all():
            print(f"Chunk {chunk_idx:02d} already computed ({len(stored_ids)} ids). Skipping.")
            return

    model = load_model()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    n_samples = len(chunk_paths)
    all_proj = []
    all_pre = []
    all_layers = []

    t0 = time.time()
    for b_start in range(0, n_samples, batch_size):
        b_end = min(b_start + batch_size, n_samples)
        batch_paths = chunk_paths[b_start:b_end]

        batch_tensors = [preprocess_image_path(p) for p in batch_paths]
        batch_tensor = torch.from_numpy(np.stack(batch_tensors, axis=0))

        if FP16 and DEVICE == "cuda":
            batch_tensor = batch_tensor.to(DEVICE, dtype=torch.float16)
        else:
            batch_tensor = batch_tensor.to(DEVICE)

        with torch.inference_mode():
            vision_out = model.vision_model(pixel_values=batch_tensor, output_hidden_states=True)
            pre = vision_out.pooler_output  # (B, 768)
            proj = model.visual_projection(pre)  # (B, 512)
            layers = torch.stack([vision_out.hidden_states[i][:, 0, :] for i in range(1, 13)], dim=1)  # (B, 12, 768)

            all_proj.append(proj.cpu().numpy().astype(np.float16))
            all_pre.append(pre.cpu().numpy().astype(np.float16))
            all_layers.append(layers.cpu().numpy().astype(np.float16))

    elapsed = time.time() - t0
    imgs_sec = n_samples / max(elapsed, 1e-6)

    cls_proj_arr = np.concatenate(all_proj, axis=0)
    cls_pre_arr = np.concatenate(all_pre, axis=0)
    cls_layers_arr = np.concatenate(all_layers, axis=0)

    # Save shard
    np.save(shard_ids_file, chunk_ids)
    np.save(shard_proj_file, cls_proj_arr)
    np.save(shard_pre_file, cls_pre_arr)
    np.save(shard_layers_file, cls_layers_arr)

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

    done_so_far = end_idx
    print(f"Variant: {variant} | Chunk: {chunk_idx:02d}/{num_chunks-1:02d} | IDs done: {done_so_far}/{total_ids} ({n_samples} this chunk) | Throughput: {imgs_sec:.1f} imgs/s | Time: {elapsed:.2f}s | Peak VRAM: {peak_vram_mb:.1f} MB")


def merge_shards(variant, chunk_size=CHUNK_SIZE):
    df_unique = get_unique_manifest()
    total_ids = len(df_unique)
    num_chunks = int(np.ceil(total_ids / chunk_size))

    shards_dir = os.path.join(OUT_DIR, variant, "shards")
    target_dir = os.path.join(OUT_DIR, variant)
    os.makedirs(target_dir, exist_ok=True)

    all_ids = []
    all_proj = []
    all_pre = []
    all_layers = []

    for c in range(num_chunks):
        f_ids = os.path.join(shards_dir, f"shard_{c:02d}_ids.npy")
        f_proj = os.path.join(shards_dir, f"shard_{c:02d}_cls_proj.npy")
        f_pre = os.path.join(shards_dir, f"shard_{c:02d}_cls_pre.npy")
        f_layers = os.path.join(shards_dir, f"shard_{c:02d}_cls_layers.npy")

        if not (os.path.exists(f_ids) and os.path.exists(f_proj) and os.path.exists(f_pre) and os.path.exists(f_layers)):
            raise FileNotFoundError(f"Missing shard {c:02d} files in {shards_dir}")

        ids = np.load(f_ids, allow_pickle=True).astype(str)
        proj = np.load(f_proj)
        pre = np.load(f_pre)
        layers = np.load(f_layers)

        assert len(ids) == len(proj) == len(pre) == len(layers), f"Shard {c} length mismatch"
        all_ids.append(ids)
        all_proj.append(proj)
        all_pre.append(pre)
        all_layers.append(layers)

    merged_ids = np.concatenate(all_ids, axis=0).astype(str)
    merged_proj = np.concatenate(all_proj, axis=0)
    merged_pre = np.concatenate(all_pre, axis=0)
    merged_layers = np.concatenate(all_layers, axis=0)

    # Verifications before saving
    assert len(merged_ids) == total_ids, f"Merged count {len(merged_ids)} != expected {total_ids}"
    assert len(merged_ids) == len(set(merged_ids)), "Duplicate IDs found in merged array!"
    assert (merged_ids == df_unique["id"].values.astype(str)).all(), "Merged IDs do not match manifest unique IDs exactly!"

    out_ids = os.path.join(target_dir, "ids.npy")
    out_proj = os.path.join(target_dir, "cls_proj.npy")
    out_pre = os.path.join(target_dir, "cls_pre.npy")
    out_layers = os.path.join(target_dir, "cls_layers.npy")

    np.save(out_ids, merged_ids)
    np.save(out_proj, merged_proj)
    np.save(out_pre, merged_pre)
    np.save(out_layers, merged_layers)

    bytes_ids = os.path.getsize(out_ids)
    bytes_proj = os.path.getsize(out_proj)
    bytes_pre = os.path.getsize(out_pre)
    bytes_layers = os.path.getsize(out_layers)
    total_bytes = bytes_ids + bytes_proj + bytes_pre + bytes_layers

    print(f"=== Merged Variant: {variant} ===")
    print(f"  ids:        shape {merged_ids.shape}, dtype {merged_ids.dtype}, size {bytes_ids / (1024*1024):.2f} MB")
    print(f"  cls_proj:   shape {merged_proj.shape}, dtype {merged_proj.dtype}, size {bytes_proj / (1024*1024):.2f} MB")
    print(f"  cls_pre:    shape {merged_pre.shape}, dtype {merged_pre.dtype}, size {bytes_pre / (1024*1024):.2f} MB")
    print(f"  cls_layers: shape {merged_layers.shape}, dtype {merged_layers.dtype}, size {bytes_layers / (1024*1024):.2f} MB")
    print(f"  Total bytes on disk: {total_bytes / (1024*1024):.2f} MB ({total_bytes / (1024**3):.3f} GB)")


def main():
    parser = argparse.ArgumentParser(description="Module 3 CLIP ViT-B/16 Extractor")
    parser.add_argument("--prove-equiv", action="store_true", help="Prove normalization equivalence on 32 random crops")
    parser.add_argument("--extract-chunk", action="store_true", help="Extract one chunk")
    parser.add_argument("--variant", type=str, choices=["harm128", "harm", "raw"], help="Crop variant")
    parser.add_argument("--chunk", type=int, help="Chunk index (0 to 15)")
    parser.add_argument("--merge", action="store_true", help="Merge shards for variant")

    args = parser.parse_args()

    if args.prove_equiv:
        prove_equivalence()
    elif args.extract_chunk:
        if args.variant is None or args.chunk is None:
            print("Error: --extract-chunk requires --variant and --chunk")
            sys.exit(1)
        extract_chunk(args.variant, args.chunk)
    elif args.merge:
        if args.variant is None:
            print("Error: --merge requires --variant")
            sys.exit(1)
        merge_shards(args.variant)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

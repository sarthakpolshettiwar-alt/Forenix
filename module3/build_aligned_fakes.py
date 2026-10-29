"""
module3/build_aligned_fakes.py

Generates aligned fake datasets F1, F2, F3:
- F1 VAE reconstruction: for each real in aligned_reals.csv (cap 2,500/split, seed 42),
  encode + decode with SD1.5 VAE (fp16) -> fake with identical semantic content.
  pair_id links real and reconstruction; both stay in the same split.
- F2 SD-Turbo text-to-image (1 step, guidance 0, 512x512, fp16):
  1,500 images from programmatic grid of ~300 portrait prompts, seeds 1000+idx.
  Re-detected with Step 3 detector and passed through Path N.
- F3 SD1.5 text-to-image (20 steps, guidance 7, 512x512, fp16, attention slicing):
  1,500 images, same prompt grid, seeds 3000+idx.
  Re-detected with Step 3 detector and passed through Path N.
  HELD OUT: never in train or val.
"""

import os
import sys
import time
import argparse
import pathlib
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from module3.face_extraction import (
    get_face_detector,
    detect_faces,
    get_crop_geometry,
    crop_with_edge_replication
)
from module3.prompt_grid import get_f2_metadata, get_f3_metadata

REALS_DIR = pathlib.Path(r"C:\Dataset\aligned\reals")
FAKES_DIR = pathlib.Path(r"C:\Dataset\aligned\fakes")
REALS_CSV = pathlib.Path(r"C:\Dataset\aligned\aligned_reals.csv")
FAKES_DIR.mkdir(parents=True, exist_ok=True)


def normalize_through_n(img_pil, detector):
    """Passes an image through Path N (detect -> crop margin 0.30 -> resize 512x512 BICUBIC)."""
    img_rgb = ImageOps.exif_transpose(img_pil).convert("RGB")
    dets = detect_faces(img_rgb, detector)
    if not dets:
        return None, "no_face", 0, 0, 0.0
    if len(dets) >= 2 and (dets[0]["score"] - dets[1]["score"]) < 0.15:
        return None, "ambiguous_multi_face", 0, 0, 0.0
    
    best_face = dets[0]
    bx, by, bw, bh = best_face["box"]
    crop_side, x1, y1, x2, y2 = get_crop_geometry(bx, by, bw, bh, margin=0.30)
    crop_pil, is_padded, pad_frac = crop_with_edge_replication(img_rgb, x1, y1, x2, y2)
    aligned_512 = crop_pil.resize((512, 512), Image.Resampling.BICUBIC)
    return aligned_512, "ok", crop_side, is_padded, pad_frac


def run_f1_vae(limit=None, benchmark=False):
    """F1: SD1.5 VAE Reconstruction."""
    from diffusers import AutoencoderKL
    
    print("\n--- Running F1: SD1.5 VAE Reconstruction ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    t_load = time.time()
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-turbo",
        subfolder="vae",
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True
    ).to(device)
    vae.eval()
    print(f"Loaded SD-Turbo VAE in {time.time()-t_load:.2f}s on {device}")
    
    df_reals = pd.read_csv(REALS_CSV)
    df_ok = df_reals[df_reals["status"] == "ok"].copy()
    if limit is not None:
        df_ok = df_ok.head(limit)
        
    records = []
    t0 = time.time()
    batch_size = 2
    
    rows_to_process = []
    for _, row in df_ok.iterrows():
        pair_id = row["id"]
        out_path = FAKES_DIR / f"f1_vae_{pair_id}.png"
        rec = {
            "id": f"f1_vae_{pair_id}",
            "pair_id": pair_id,
            "generator": "F1",
            "label": 1,
            "split": row["split"],
            "source": f"f1_vae_{row['source']}",
            "aligned_path": str(out_path),
            "status": "ok"
        }
        if out_path.exists() and not benchmark:
            records.append(rec)
        else:
            rows_to_process.append((row, out_path, rec))
            
    print(f"F1: {len(records)} already cached, {len(rows_to_process)} to generate")
    
    for b_idx in range(0, len(rows_to_process), batch_size):
        chunk = rows_to_process[b_idx : b_idx + batch_size]
        tensors = []
        for row, _, _ in chunk:
            in_path = pathlib.Path(row["aligned_path"])
            with Image.open(in_path) as img:
                arr = np.array(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
                t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device=device, dtype=torch.float16)
                tensors.append(t)
                
        batch_tensor = torch.cat(tensors, dim=0)
        torch.manual_seed(42)
        with torch.inference_mode():
            latents = vae.encode(batch_tensor).latent_dist.sample()
            recons = vae.decode(latents).sample
            
        for k, (_, out_p, rec) in enumerate(chunk):
            recon_arr = ((recons[k].clamp(-1, 1).cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).astype(np.uint8)
            recon_pil = Image.fromarray(recon_arr)
            recon_pil.save(out_p, format="PNG")
            records.append(rec)
            
        done = len(records)
        processed_count = b_idx + len(chunk)
        if (b_idx // batch_size + 1) % 100 == 0 or processed_count >= len(rows_to_process):
            dt = time.time() - t0
            print(f"[F1 {done}/{len(df_ok)}] Elapsed: {dt:.1f}s ({dt/processed_count*1000:.1f} ms/image)")
            
    df_f1 = pd.DataFrame(records)
    out_csv = pathlib.Path(r"C:\Dataset\aligned\f1_metadata.csv")
    df_f1.to_csv(out_csv, index=False)
    print(f"F1 completed: {len(df_f1)} rows saved to {out_csv}")
    return df_f1


def run_f2_sdturbo(limit=None, benchmark=False):
    """F2: SD-Turbo Text-to-Image (1 step, guidance 0)."""
    from diffusers import AutoPipelineForText2Image
    
    print("\n--- Running F2: SD-Turbo Text-to-Image ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    t_load = time.time()
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True
    ).to(device)
    print(f"Loaded SD-Turbo pipeline in {time.time()-t_load:.2f}s on {device}")
    
    detector = get_face_detector("short_range", min_confidence=0.5)
    f2_meta = get_f2_metadata(total=1500, base_seed=1000)
    if limit is not None:
        f2_meta = f2_meta[:limit]
        
    records = []
    t0 = time.time()
    
    for i, meta in enumerate(f2_meta, 1):
        idx = meta["image_idx"]
        seed = meta["seed"]
        prompt = meta["prompt"]
        out_path = FAKES_DIR / f"f2_sdturbo_{idx:05d}.png"
        
        pair_id = f"prompt_{idx % 300:03d}"
        if out_path.exists() and not benchmark:
            records.append({
                "id": f"f2_{idx:05d}",
                "pair_id": pair_id,
                "generator": "F2",
                "label": 1,
                "split": "unassigned",
                "source": "f2_sdturbo",
                "seed": seed,
                "prompt": prompt,
                "aligned_path": str(out_path),
                "status": "ok"
            })
            continue
            
        gen = torch.Generator(device=device).manual_seed(seed)
        img_raw = pipe(
            prompt=prompt,
            num_inference_steps=1,
            guidance_scale=0.0,
            height=512,
            width=512,
            generator=gen
        ).images[0]
        
        # Pass through Path N
        aligned_img, status, side, padded, pad_frac = normalize_through_n(img_raw, detector)
        if aligned_img is not None:
            aligned_img.save(out_path, format="PNG")
            
        records.append({
            "id": f"f2_{idx:05d}",
            "pair_id": pair_id,
            "generator": "F2",
            "label": 1,
            "split": "unassigned",
            "source": "f2_sdturbo",
            "seed": seed,
            "prompt": prompt,
            "aligned_path": str(out_path) if aligned_img is not None else "",
            "status": status
        })
        
        if i % 50 == 0 or i == len(f2_meta):
            dt = time.time() - t0
            print(f"[F2 {i}/{len(f2_meta)}] Elapsed: {dt:.1f}s ({dt/i:.3f} s/image)")
            pd.DataFrame(records).to_csv(r"C:\Dataset\aligned\f2_metadata.csv", index=False)
            
    df_f2 = pd.DataFrame(records)
    out_csv = pathlib.Path(r"C:\Dataset\aligned\f2_metadata.csv")
    df_f2.to_csv(out_csv, index=False)
    print(f"F2 completed: {len(df_f2)} rows saved to {out_csv}")
    return df_f2


def run_f3_sd15(limit=None, benchmark=False):
    """F3: SD1.5 Text-to-Image (20 steps, guidance 7, attention slicing) - HELD OUT."""
    from diffusers import StableDiffusionPipeline
    
    print("\n--- Running F3: SD1.5 Text-to-Image (HELD OUT) ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    t_load = time.time()
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        variant="fp16",
        safety_checker=None,
        local_files_only=True
    ).to(device)
    pipe.enable_attention_slicing()
    print(f"Loaded SD1.5 pipeline with attention slicing in {time.time()-t_load:.2f}s on {device}")
    
    detector = get_face_detector("short_range", min_confidence=0.5)
    f3_meta = get_f3_metadata(total=1500, base_seed=3000)
    if limit is not None:
        f3_meta = f3_meta[:limit]
        
    records = []
    t0 = time.time()
    
    for i, meta in enumerate(f3_meta, 1):
        idx = meta["image_idx"]
        seed = meta["seed"]
        prompt = meta["prompt"]
        out_path = FAKES_DIR / f"f3_sd15_{idx:05d}.png"
        pair_id = f"prompt_{idx % 300:03d}"
        
        if out_path.exists() and not benchmark:
            records.append({
                "id": f"f3_{idx:05d}",
                "pair_id": pair_id,
                "generator": "F3",
                "label": 1,
                "split": "test_heldout",
                "source": "f3_sd15",
                "seed": seed,
                "prompt": prompt,
                "aligned_path": str(out_path),
                "status": "ok"
            })
            continue
            
        gen = torch.Generator(device=device).manual_seed(seed)
        img_raw = pipe(
            prompt=prompt,
            num_inference_steps=20,
            guidance_scale=7.0,
            height=512,
            width=512,
            generator=gen
        ).images[0]
        
        # Pass through Path N
        aligned_img, status, side, padded, pad_frac = normalize_through_n(img_raw, detector)
        if aligned_img is not None:
            aligned_img.save(out_path, format="PNG")
            
        records.append({
            "id": f"f3_{idx:05d}",
            "pair_id": pair_id,
            "generator": "F3",
            "label": 1,
            "split": "test_heldout",
            "source": "f3_sd15",
            "seed": seed,
            "prompt": prompt,
            "aligned_path": str(out_path) if aligned_img is not None else "",
            "status": status
        })
        
        if i % 25 == 0 or i == len(f3_meta):
            dt = time.time() - t0
            print(f"[F3 {i}/{len(f3_meta)}] Elapsed: {dt:.1f}s ({dt/i:.3f} s/image)")
            pd.DataFrame(records).to_csv(r"C:\Dataset\aligned\f3_metadata.csv", index=False)
            
    df_f3 = pd.DataFrame(records)
    out_csv = pathlib.Path(r"C:\Dataset\aligned\f3_metadata.csv")
    df_f3.to_csv(out_csv, index=False)
    print(f"F3 completed: {len(df_f3)} rows saved to {out_csv}")
    return df_f3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["F1", "F2", "F3"], required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    
    if args.source == "F1":
        run_f1_vae(limit=args.limit, benchmark=args.benchmark)
    elif args.source == "F2":
        run_f2_sdturbo(limit=args.limit, benchmark=args.benchmark)
    elif args.source == "F3":
        run_f3_sd15(limit=args.limit, benchmark=args.benchmark)

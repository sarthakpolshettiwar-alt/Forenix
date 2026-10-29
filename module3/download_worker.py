import os
import sys
import time
import pathlib
import pandas as pd

# Crucial configuration to prevent XET slowdown and symlink issues on Windows
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from huggingface_hub import hf_hub_download, scan_cache_dir

LOG_FILE = pathlib.Path(r"C:\Dataset\download_models.log")
CSV_FILE = pathlib.Path(r"C:\Dataset\download_progress.csv")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

def log(msg):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def record_csv(repo_id, filename, size_mb, duration_s, speed_mbs, status):
    row = {
        "repo_id": repo_id,
        "filename": filename,
        "size_mb": round(size_mb, 2),
        "duration_s": round(duration_s, 2),
        "speed_mbs": round(speed_mbs, 2),
        "status": status,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    df = pd.DataFrame([row])
    header = not CSV_FILE.exists()
    df.to_csv(CSV_FILE, mode="a", index=False, header=header)

TURBO_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
]

SD15_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "feature_extractor/preprocessor_config.json",
]

def download_file(repo_id, filename):
    t0 = time.time()
    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename)
        dt = time.time() - t0
        size_mb = os.path.getsize(path) / (1024 * 1024)
        speed = size_mb / dt if dt > 0.1 else 0
        log(f"DOWNLOADED: {repo_id} -> {filename} ({size_mb:.2f} MB in {dt:.1f}s, {speed:.2f} MB/s)")
        record_csv(repo_id, filename, size_mb, dt, speed, "OK")
        return True
    except Exception as e:
        dt = time.time() - t0
        log(f"FAILED: {repo_id} -> {filename} ({e})")
        record_csv(repo_id, filename, 0, dt, 0, f"ERR: {e}")
        return False

def main():
    log("=== STARTING MODEL DOWNLOAD WORKER ===")
    
    # 1. SD-Turbo
    log(f"Starting stabilityai/sd-turbo ({len(TURBO_FILES)} files)...")
    for fn in TURBO_FILES:
        ok = download_file("stabilityai/sd-turbo", fn)
        if not ok:
            log(f"CRITICAL: Failed to download stabilityai/sd-turbo -> {fn}")
            sys.exit(1)
            
    # 2. SD 1.5
    repo_id_sd15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    log(f"Starting {repo_id_sd15} ({len(SD15_FILES)} files)...")
    for fn in SD15_FILES:
        ok = download_file(repo_id_sd15, fn)
        if not ok:
            log(f"Warning: Primary SD 1.5 failed on {fn}. Trying runwayml mirror...")
            repo_id_sd15 = "runwayml/stable-diffusion-v1-5"
            ok2 = download_file(repo_id_sd15, fn)
            if not ok2:
                log(f"CRITICAL: Failed on runwayml mirror for {fn}")
                sys.exit(1)

    # 3. Report sizes
    log("=== CACHE SUMMARY ===")
    cache_info = scan_cache_dir()
    for repo in cache_info.repos:
        if "sd-turbo" in repo.repo_id or "stable-diffusion-v1-5" in repo.repo_id:
            size_gb = repo.size_on_disk / (1024**3)
            log(f"Repo: {repo.repo_id} | Type: {repo.repo_type} | Size: {size_gb:.2f} GB ({repo.size_on_disk:,} bytes)")

    # 4. Verify loading in diffusers
    log("=== LOADING VERIFICATION ===")
    import torch
    from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline
    
    log("Loading SD-Turbo pipeline (fp16)...")
    pipe_turbo = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True
    )
    log(f"SD-Turbo loaded successfully: {type(pipe_turbo)}")
    
    log("Loading SD-1.5 pipeline (fp16)...")
    pipe_sd15 = StableDiffusionPipeline.from_pretrained(
        repo_id_sd15,
        torch_dtype=torch.float16,
        variant="fp16",
        safety_checker=None,
        local_files_only=True
    )
    log(f"SD-1.5 loaded successfully: {type(pipe_sd15)}")
    
    log("=== PHASE 0 MODEL DOWNLOAD COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()

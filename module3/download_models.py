import os
import sys
import time
from huggingface_hub import scan_cache_dir
from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline, AutoencoderKL
import torch

def log(msg):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)

def main():
    log("Starting model download script...")
    
    # 1. SD-Turbo
    log("Checking/Downloading stabilityai/sd-turbo (fp16)...")
    try:
        t0 = time.time()
        pipe_turbo = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=torch.float16,
            variant="fp16"
        )
        elapsed = time.time() - t0
        log(f"stabilityai/sd-turbo downloaded successfully in {elapsed:.1f}s")
    except Exception as e:
        log(f"ERROR downloading stabilityai/sd-turbo: {e}")
        sys.exit(1)
        
    # 2. Stable Diffusion v1-5
    repo_id_sd15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    log(f"Checking/Downloading {repo_id_sd15} (fp16)...")
    try:
        t0 = time.time()
        pipe_sd15 = StableDiffusionPipeline.from_pretrained(
            repo_id_sd15,
            torch_dtype=torch.float16,
            variant="fp16"
        )
        elapsed = time.time() - t0
        log(f"{repo_id_sd15} downloaded successfully in {elapsed:.1f}s")
    except Exception as e:
        log(f"Warning: Primary SD 1.5 failed: {e}. Trying runwayml mirror...")
        repo_id_sd15 = "runwayml/stable-diffusion-v1-5"
        try:
            t0 = time.time()
            pipe_sd15 = StableDiffusionPipeline.from_pretrained(
                repo_id_sd15,
                torch_dtype=torch.float16,
                variant="fp16"
            )
            elapsed = time.time() - t0
            log(f"{repo_id_sd15} downloaded successfully in {elapsed:.1f}s")
        except Exception as e2:
            log(f"ERROR downloading {repo_id_sd15}: {e2}")
            sys.exit(1)

    # 3. Report sizes from cache
    log("Scanning cache for downloaded models...")
    cache_info = scan_cache_dir()
    for repo in cache_info.repos:
        size_gb = repo.size_on_disk / (1024**3)
        log(f"Cached Repo: {repo.repo_id} | Type: {repo.repo_type} | Size: {size_gb:.2f} GB ({repo.size_on_disk} bytes)")
        
    log("ALL MODELS DOWNLOADED AND VERIFIED.")

if __name__ == "__main__":
    main()

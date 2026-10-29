import os
import sys
import time
import pathlib
from huggingface_hub import hf_hub_download, scan_cache_dir

LOG_FILE = pathlib.Path(r"C:\Dataset\download_models.log")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

def log(msg):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

TURBO_FILES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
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
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "feature_extractor/preprocessor_config.json",
    "safety_checker/config.json",
    "safety_checker/model.fp16.safetensors",
]

def download_repo_files(repo_id, file_list):
    log(f"--- Starting download for repo: {repo_id} ({len(file_list)} files) ---")
    for i, fn in enumerate(file_list, 1):
        log(f"[{i}/{len(file_list)}] Downloading {repo_id} -> {fn} ...")
        t0 = time.time()
        try:
            path = hf_hub_download(repo_id=repo_id, filename=fn)
            size_mb = os.path.getsize(path) / (1024 * 1024)
            dt = time.time() - t0
            speed = size_mb / dt if dt > 0.1 else 0
            log(f"    OK: {fn} ({size_mb:.2f} MB) in {dt:.1f}s ({speed:.2f} MB/s)")
        except Exception as e:
            log(f"    ERROR downloading {fn}: {e}")
            raise e

def main():
    log("=== MODEL DOWNLOAD TASK START ===")
    
    # 1. SD-Turbo
    download_repo_files("stabilityai/sd-turbo", TURBO_FILES)
    
    # 2. SD 1.5
    repo_id_sd15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    try:
        download_repo_files(repo_id_sd15, SD15_FILES)
    except Exception as e:
        log(f"Primary SD 1.5 failed: {e}. Falling back to runwayml/stable-diffusion-v1-5...")
        repo_id_sd15 = "runwayml/stable-diffusion-v1-5"
        download_repo_files(repo_id_sd15, SD15_FILES)

    # 3. Report sizes
    log("=== SCANNING HUGGINGFACE CACHE ===")
    cache_info = scan_cache_dir()
    for repo in cache_info.repos:
        if "sd-turbo" in repo.repo_id or "stable-diffusion-v1-5" in repo.repo_id:
            size_gb = repo.size_on_disk / (1024**3)
            log(f"Repo: {repo.repo_id} | Type: {repo.repo_type} | Size: {size_gb:.2f} GB ({repo.size_on_disk:,} bytes)")

    log("=== VERIFYING MODEL LOADING IN DIFFUSERS ===")
    import torch
    from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline
    
    log("Testing AutoPipelineForText2Image from stabilityai/sd-turbo (fp16)...")
    pipe_turbo = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True
    )
    log("SD-Turbo loaded successfully!")
    
    log("Testing StableDiffusionPipeline from stable-diffusion-v1-5 (fp16)...")
    pipe_sd15 = StableDiffusionPipeline.from_pretrained(
        repo_id_sd15,
        torch_dtype=torch.float16,
        variant="fp16",
        safety_checker=None,
        local_files_only=True
    )
    log("SD-1.5 loaded successfully!")
    log("=== ALL MODELS DOWNLOADED AND VERIFIED ===")

if __name__ == "__main__":
    main()

"""
module3/run_generation_worker.py

Automated background generation worker for aligned fakes F1, F2, F3.
Logs progress to C:\\Dataset\\generation.log and stdout.
Completely resumable on interruption.
"""

import sys
import os
import time
import pathlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

from module3.build_aligned_fakes import run_f1_vae, run_f2_sdturbo, run_f3_sd15

LOG_FILE = pathlib.Path(r"C:\Dataset\generation.log")


def log(msg):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def main():
    log("=== Starting Modern Aligned Fakes Generation Worker ===")
    
    # 1. Run F1 VAE Reconstruction
    log("Starting Phase 3c: F1 VAE Reconstruction (target: 7,481 images)...")
    t0 = time.time()
    try:
        df_f1 = run_f1_vae()
        dt1 = time.time() - t0
        log(f"Phase 3c F1 COMPLETED: {len(df_f1)} rows in {dt1:.1f}s ({dt1/len(df_f1)*1000:.1f} ms/img)")
    except Exception as e:
        log(f"ERROR in F1: {e}")
        raise
        
    # 2. Run F2 SD-Turbo Text-to-Image
    log("Starting Phase 3c: F2 SD-Turbo Text-to-Image (target: 1,500 images)...")
    t0 = time.time()
    try:
        df_f2 = run_f2_sdturbo()
        dt2 = time.time() - t0
        log(f"Phase 3c F2 COMPLETED: {len(df_f2)} rows in {dt2:.1f}s ({dt2/len(df_f2):.3f} s/img)")
    except Exception as e:
        log(f"ERROR in F2: {e}")
        raise

    # 3. Run F3 SD1.5 Text-to-Image (HELD OUT)
    log("Starting Phase 3c: F3 SD1.5 Text-to-Image HELD OUT (target: 1,500 images)...")
    t0 = time.time()
    try:
        df_f3 = run_f3_sd15()
        dt3 = time.time() - t0
        log(f"Phase 3c F3 COMPLETED: {len(df_f3)} rows in {dt3:.1f}s ({dt3/len(df_f3):.3f} s/img)")
    except Exception as e:
        log(f"ERROR in F3: {e}")
        raise

    log("=== All Aligned Fakes F1, F2, F3 Successfully Generated! ===")


if __name__ == "__main__":
    main()

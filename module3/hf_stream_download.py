"""
module3/hf_stream_download.py

Resumable, chunked streaming downloader for large HuggingFace model files.
Uses HTTP 206 Partial Content Range requests with automatic reconnection on stall.
Places files directly into HuggingFace cache snapshots for instant local access.
"""

import os
import sys
import time
import pathlib
import urllib.request
import pandas as pd

HF_HUB = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
LOG_FILE = pathlib.Path(r"C:\Dataset\download_models.log")
CSV_FILE = pathlib.Path(r"C:\Dataset\download_progress.csv")


def log(msg):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def get_snapshot_dir(repo_id):
    repo_folder = HF_HUB / f"models--{repo_id.replace('/', '--')}"
    refs_main = repo_folder / "refs" / "main"
    if refs_main.exists():
        commit = refs_main.read_text().strip()
    else:
        # Default commit from snapshots
        snaps = list((repo_folder / "snapshots").glob("*"))
        if snaps:
            commit = snaps[0].name
        else:
            commit = "main"
    snap_dir = repo_folder / "snapshots" / commit
    snap_dir.mkdir(parents=True, exist_ok=True)
    return snap_dir


def download_resumable(repo_id, rel_path, expected_size=None):
    snap_dir = get_snapshot_dir(repo_id)
    target_path = snap_dir / rel_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = snap_dir / f"{rel_path}.part"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    
    url = f"https://huggingface.co/{repo_id}/resolve/main/{rel_path}"
    
    # Check if already complete
    if target_path.exists():
        cur_sz = target_path.stat().st_size
        if expected_size is None or cur_sz == expected_size:
            log(f"CACHE HIT: {repo_id} -> {rel_path} ({cur_sz/(1024*1024):.2f} MB)")
            return target_path

    # Get total size if not provided
    if expected_size is None:
        req_head = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req_head, timeout=15) as resp:
            expected_size = int(resp.headers.get("Content-Length", 0))
            
    log(f"START DOWNLOAD: {repo_id} -> {rel_path} ({expected_size/(1024*1024):.2f} MB)")
    
    chunk_size = 1024 * 1024 # 1 MB chunks
    retries = 0
    t_start = time.time()
    
    while True:
        downloaded = part_path.stat().st_size if part_path.exists() else 0
        if downloaded >= expected_size:
            break
            
        headers = {"User-Agent": "Mozilla/5.0"}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"
            
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                with open(part_path, "ab" if downloaded > 0 else "wb") as f_out:
                    last_log = time.time()
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f_out.write(chunk)
                        f_out.flush()
                        downloaded += len(chunk)
                        
                        now = time.time()
                        if (now - last_log) >= 15.0 or downloaded >= expected_size:
                            pct = downloaded / expected_size * 100 if expected_size > 0 else 0
                            dt = now - t_start
                            mb = downloaded / (1024 * 1024)
                            spd = mb / dt if dt > 0 else 0
                            log(f"  [{rel_path}] {mb:.1f} / {expected_size/(1024*1024):.1f} MB ({pct:.1f}%) @ {spd:.2f} MB/s")
                            last_log = now
        except Exception as e:
            retries += 1
            log(f"  Warning: connection dropped on {rel_path} ({e}). Retrying from {downloaded/(1024*1024):.1f} MB (attempt {retries})...")
            time.sleep(2)
            if retries > 50:
                raise RuntimeError(f"Failed to download {rel_path} after 50 retries: {e}")

    # Rename .part to final
    if target_path.exists():
        target_path.unlink()
    part_path.rename(target_path)
    
    total_dt = time.time() - t_start
    final_mb = target_path.stat().st_size / (1024 * 1024)
    avg_spd = final_mb / total_dt if total_dt > 0 else 0
    log(f"COMPLETED: {repo_id} -> {rel_path} ({final_mb:.2f} MB in {total_dt:.1f}s, {avg_spd:.2f} MB/s)")
    
    # Record to CSV
    row = {
        "repo_id": repo_id,
        "filename": rel_path,
        "size_mb": round(final_mb, 2),
        "duration_s": round(total_dt, 2),
        "speed_mbs": round(avg_spd, 2),
        "status": "OK",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    df = pd.DataFrame([row])
    header = not CSV_FILE.exists()
    df.to_csv(CSV_FILE, mode="a", index=False, header=header)
    
    return target_path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python hf_stream_download.py <repo_id> <rel_path> [expected_size]")
        sys.exit(1)
    repo = sys.argv[1]
    rel = sys.argv[2]
    sz = int(sys.argv[3]) if len(sys.argv) > 3 else None
    download_resumable(repo, rel, sz)

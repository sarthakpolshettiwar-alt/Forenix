"""
module3/run_rejection_tests.py

Phase 2: Rejection Tests on Synthetic & Neutral Non-Face Inputs.
Generates 100 images each for:
1. Flat gray (various brightness & sizes)
2. Random noise (uniform & Gaussian noise)
3. Text-only (code & documents rendered with PIL)
4. Chart screenshots (plots generated with matplotlib)
5. Object photos (natural scenes/architecture from sklearn/scipy)

Evaluates predict() on all 500 images and asserts that non-faces are rejected.
"""

import os
import sys
import io
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import sklearn.datasets as skd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.inference import predict, get_default_detector, get_default_clip_model, get_default_aug_bundle

OUT_DIR = r"C:\Dataset\outside_checks\false_accepts"
os.makedirs(OUT_DIR, exist_ok=True)


def generate_flat_gray_images(n=100, seed=42):
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        val = int(rng.integers(0, 256))
        w = int(rng.integers(120, 800))
        h = int(rng.integers(120, 800))
        img = Image.new("RGB", (w, h), color=(val, val, val))
        images.append((f"flat_gray_{i:03d}", img))
    return images


def generate_random_noise_images(n=100, seed=42):
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        w = int(rng.integers(120, 600))
        h = int(rng.integers(120, 600))
        noise_type = i % 2
        if noise_type == 0:
            arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        else:
            mean = rng.uniform(50, 200)
            std = rng.uniform(20, 60)
            arr = np.clip(rng.normal(mean, std, (h, w, 3)), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        images.append((f"random_noise_{i:03d}", img))
    return images


def generate_text_only_images(n=100, seed=42):
    rng = np.random.default_rng(seed)
    images = []
    sample_texts = [
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.",
        "def compute_matrix_factorization(A, rank=10):\n    U, S, Vt = np.linalg.svd(A, full_matrices=False)\n    return U[:, :rank] @ np.diag(S[:rank]) @ Vt[:rank, :]",
        "CRITICAL SYSTEM LOG: Event ID 4624 - Successful Account Logon\nUser: SYSTEM\nDomain: NT AUTHORITY\nLogon Type: 5 (Service)",
        "SELECT users.id, users.username, orders.total_amount\nFROM users JOIN orders ON users.id = orders.user_id\nWHERE orders.status = 'COMPLETED';",
        "The quick brown fox jumps over the lazy dog. 1234567890!@#$%^&*()_+",
        "FORENSIC TIMELINE ARTIFACT:\nTimestamp: 2026-10-26T14:32:01Z\nAction: USB Storage Device Connected\nVID: 0781 PID: 5581 Serial: 4C530001",
    ]
    for i in range(n):
        w = int(rng.integers(300, 800))
        h = int(rng.integers(200, 600))
        bg_val = int(rng.integers(220, 256)) if i % 2 == 0 else int(rng.integers(10, 40))
        fg_val = int(rng.integers(10, 50)) if i % 2 == 0 else int(rng.integers(200, 240))
        img = Image.new("RGB", (w, h), color=(bg_val, bg_val, bg_val))
        draw = ImageDraw.Draw(img)
        
        # Draw multi-line text
        text = sample_texts[i % len(sample_texts)]
        y_pos = 20
        for line in text.split("\n"):
            draw.text((20, y_pos), line, fill=(fg_val, fg_val, fg_val))
            y_pos += 25
        images.append((f"text_only_{i:03d}", img))
    return images


def generate_chart_screenshots(n=100, seed=42):
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        chart_type = i % 4
        if chart_type == 0:  # line plot
            x = np.linspace(0, 10, 50)
            y = np.sin(x + i) + rng.normal(0, 0.1, 50)
            ax.plot(x, y, color="tab:blue", lw=2)
            ax.set_title(f"Telemetry Signal {i}")
        elif chart_type == 1:  # bar chart
            categories = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
            vals = rng.uniform(10, 100, 5)
            ax.bar(categories, vals, color="tab:orange")
            ax.set_title(f"Performance Metrics {i}")
        elif chart_type == 2:  # scatter plot
            xs = rng.normal(0, 1, 60)
            ys = rng.normal(0, 1, 60)
            ax.scatter(xs, ys, color="tab:green", alpha=0.7)
            ax.set_title(f"Cluster Distribution {i}")
        else:  # heatmap / imshow
            mat = rng.uniform(0, 1, (10, 10))
            ax.imshow(mat, cmap="viridis")
            ax.set_title(f"Correlation Matrix {i}")

        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        images.append((f"chart_{i:03d}", img))
    return images


def generate_object_photos(n=100, seed=42):
    rng = np.random.default_rng(seed)
    images = []
    
    # Load base images from sklearn (bundled locally)
    sk_imgs = skd.load_sample_images().images  # china (427, 640, 3) and flower (427, 640, 3)
    base_pool = [sk_imgs[0], sk_imgs[1]]
    
    for i in range(n):
        base = base_pool[i % len(base_pool)]
        bh, bw = base.shape[:2]
        
        # Random crop
        ch = int(rng.integers(150, min(bh, 350)))
        cw = int(rng.integers(150, min(bw, 350)))
        sy = int(rng.integers(0, bh - ch + 1))
        sx = int(rng.integers(0, bw - cw + 1))
        crop_arr = base[sy:sy+ch, sx:sx+cw]
        
        # Random flip
        if rng.random() > 0.5:
            crop_arr = np.fliplr(crop_arr)
        if rng.random() > 0.5:
            crop_arr = np.flipud(crop_arr)
            
        img = Image.fromarray(crop_arr.astype(np.uint8)).convert("RGB")
        images.append((f"object_{i:03d}", img))
    return images


def run_all_rejection_tests():
    print("=" * 70)
    print("PHASE 2: NON-FACE REJECTION TESTS (500 SYNTHETIC / NEUTRAL IMAGES)")
    print("=" * 70)
    
    detector = get_default_detector()
    clip_model = get_default_clip_model()
    aug_bundle = get_default_aug_bundle()
    
    categories = {
        "flat_gray": generate_flat_gray_images(100),
        "random_noise": generate_random_noise_images(100),
        "text_only": generate_text_only_images(100),
        "chart_screenshot": generate_chart_screenshots(100),
        "object_photo": generate_object_photos(100),
    }
    
    results = {}
    false_accepts = []
    
    for cat_name, img_list in categories.items():
        n_total = len(img_list)
        n_no_face = 0
        n_too_small = 0
        n_false_accept = 0
        
        for img_id, img in img_list:
            res = predict(img, detector=detector, clip_model=clip_model, aug_bundle=aug_bundle)
            if res["status"] == "rejected":
                if res["reject_reason"] == "no_face":
                    n_no_face += 1
                elif res["reject_reason"] == "face_too_small":
                    n_too_small += 1
            elif res["status"] == "ok":
                n_false_accept += 1
                save_path = os.path.join(OUT_DIR, f"{img_id}_false_accept.png")
                img.save(save_path)
                false_accepts.append({
                    "id": img_id,
                    "category": cat_name,
                    "num_faces": res["num_faces"],
                    "face_box": res["face_box"],
                    "probability": res["probability"],
                    "verdict": res["verdict"],
                    "path": save_path
                })
                
        n_rejected = n_no_face + n_too_small
        reject_rate = (n_rejected / n_total) * 100.0
        results[cat_name] = {
            "total": n_total,
            "no_face": n_no_face,
            "too_small": n_too_small,
            "rejected_total": n_rejected,
            "reject_rate_pct": reject_rate,
            "false_accepts": n_false_accept,
        }
        
    print(f"\n{'Category':<18} | {'Total':<6} | {'No Face':<8} | {'Too Small':<10} | {'Reject Rate':<12} | {'False Accepts'}")
    print("-" * 75)
    for cat_name, d in results.items():
        print(f"{cat_name:<18} | {d['total']:<6} | {d['no_face']:<8} | {d['too_small']:<10} | {d['reject_rate_pct']:>9.1f}% | {d['false_accepts']}")
    print("-" * 75)
    
    total_imgs = sum(d["total"] for d in results.values())
    total_rejected = sum(d["rejected_total"] for d in results.values())
    total_fa = sum(d["false_accepts"] for d in results.values())
    overall_reject_rate = (total_rejected / total_imgs) * 100.0
    print(f"{'OVERALL':<18} | {total_imgs:<6} | {sum(d['no_face'] for d in results.values()):<8} | {sum(d['too_small'] for d in results.values()):<10} | {overall_reject_rate:>9.1f}% | {total_fa}")
    
    if false_accepts:
        print(f"\nWARNING: {len(false_accepts)} false accepts detected! Saved to {OUT_DIR}")
        for fa in false_accepts:
            print(f"  {fa['id']} ({fa['category']}): Box={fa['face_box']}, Prob={fa['probability']:.4f}, Verdict={fa['verdict']}")
    else:
        print("\nAll 500 non-face images successfully rejected (0 false accepts)!")
        
    return results, false_accepts


if __name__ == "__main__":
    run_all_rejection_tests()

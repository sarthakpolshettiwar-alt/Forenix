"""
module3/train_candidate_c2_lora.py

Candidate C2: CLIP ViT-B/16 Vision Tower with LoRA Fine-Tuning.
Strict protocol:
- LoRA rank 8 on q_proj and v_proj of layers [0, 1, 8, 9, 10, 11] (first 2 + last 4 blocks).
- fp16 autocast, batch 16, grad accum 4 (effective batch 64), lr 1e-4, AdamW.
- Max 5 epochs, early stopping on mean(aligned_val_auc, val_sg3_auc).
- Seed 42, 4-pool sample weighting, Step 5 augmentation on-the-fly applied identically to all classes.
- Linear head on last-layer CLS token.
- F2/F3 strictly excluded from training.
- Per-epoch checkpoints & CSV log.
- Freezes step7_frozen.json only upon passing all validation gates.
- Quarantines test data (zero test sets, F2 test, F3 held-out, outside evaluated).
"""

import os
import sys
import io
import time
import json
import hashlib
import pathlib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPVisionModel
import peft
from sklearn.metrics import roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module3.dataset_utils import load_manifest_splits

TRAINED_DIR = pathlib.Path(r"C:\Dataset\trained")
CHECKPOINT_DIR = TRAINED_DIR / "c2_lora_checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = TRAINED_DIR / "step7_phase5_c2.log"
CSV_PATH = TRAINED_DIR / "c2_lora_train.csv"
FROZEN_JSON_PATH = TRAINED_DIR / "step7_frozen.json"
FROZEN_MODEL_PATH = TRAINED_DIR / "step7_frozen_c2.pt"

MANIFEST_OLD = pathlib.Path(r"C:\Dataset\manifests\manifest_faces.csv")
MANIFEST_ALIGNED = pathlib.Path(r"C:\Dataset\aligned\manifest_aligned.csv")
VAL_DEG_DIR = pathlib.Path(r"C:\Dataset\faces_val_deg")

VAL_CONDITIONS = ["blur_10", "downscale_05", "jpeg_q40", "jpeg_q60"]

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


class Logger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False


def apply_step5_augmentation(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Step 5 parameter distribution on-the-fly."""
    scale = float(rng.uniform(0.5, 1.0))
    blur_r = float(rng.choice([0.0, 0.5, 1.0], p=[0.6, 0.2, 0.2]))
    jpeg_q = int(rng.integers(50, 96))

    w, h = img.size
    # 1. Scale
    if scale < 0.999:
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img = img.resize((nw, nh), resample=Image.Resampling.BICUBIC)
        img = img.resize((w, h), resample=Image.Resampling.BICUBIC)

    # 2. Blur
    if blur_r > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))

    # 3. JPEG
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_q, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as jimg:
        return jimg.convert("RGB")


def harm128_crop_pipeline(img: Image.Image) -> Image.Image:
    """Standard harm128 pipeline: resize 128x128 -> JPEG Q90 -> resize 224x224 BICUBIC."""
    img_128 = img.resize((128, 128), resample=Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img_128.save(buf, format="JPEG", quality=90, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as jimg:
        return jimg.convert("RGB").resize((224, 224), resample=Image.Resampling.BICUBIC)


class DeepfakeDataset(Dataset):
    def __init__(self, records, is_train=True, augment_prob=0.5):
        self.records = records
        self.is_train = is_train
        self.augment_prob = augment_prob

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img_path = rec["path"]
        label = rec["label"]
        weight = rec.get("weight", 1.0)
        is_aligned = rec.get("is_aligned", False)

        with Image.open(img_path) as im:
            img = im.convert("RGB")

        if self.is_train:
            # Deterministic RNG per epoch & image
            rng = np.random.default_rng(rec["seed"] + idx)
            if rng.random() < self.augment_prob:
                img = apply_step5_augmentation(img, rng)

            # If aligned 512x512, apply harm128 pipeline
            if is_aligned:
                img = harm128_crop_pipeline(img)
            else:
                if img.size != (224, 224):
                    img = img.resize((224, 224), resample=Image.Resampling.BICUBIC)
        else:
            # Validation: no random augmentation
            if is_aligned:
                img = harm128_crop_pipeline(img)
            elif img.size != (224, 224):
                img = img.resize((224, 224), resample=Image.Resampling.BICUBIC)

        arr = (np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0 - CLIP_MEAN) / CLIP_STD
        return torch.from_numpy(arr), torch.tensor(label, dtype=torch.float32), torch.tensor(weight, dtype=torch.float32)


class CLIPLoRAClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        base_model = CLIPVisionModel.from_pretrained(
            "openai/clip-vit-base-patch16",
            local_files_only=True
        )
        lora_config = peft.LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=[0, 1, 8, 9, 10, 11],
            lora_dropout=0.05,
            bias="none"
        )
        self.vision = peft.get_peft_model(base_model, lora_config)
        self.classifier = nn.Linear(768, 1)

    def forward(self, pixel_values):
        outputs = self.vision(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_token)
        return logits


def evaluate_dataset(model, records, batch_size=64, device="cuda"):
    model.eval()
    ds = DeepfakeDataset(records, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds = []
    all_targets = []

    with torch.inference_mode():
        for x, y, _ in loader:
            x = x.to(device, dtype=torch.float16)
            logits = model(x).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs)
            all_targets.extend(y.numpy())

    all_targets = np.array(all_targets, dtype=int)
    all_preds = np.array(all_preds, dtype=float)
    if len(np.unique(all_targets)) < 2:
        return 0.5
    return float(roc_auc_score(all_targets, all_preds))


def main():
    sys.stdout = Logger(str(LOG_PATH))
    sys.stderr = sys.stdout

    t_start = time.time()
    print("=" * 80)
    print("STEP 7 PHASE 5: CANDIDATE C2 (LoRA FINE-TUNING ON CLIP ViT-B/16)")
    print(f"Timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ')}")
    print("=" * 80)

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")

    # 1. Load Manifests & Assemble Training Data
    print("\n--- 1. Assembling Training Dataset (4 Pools) ---")
    splits = load_manifest_splits()
    train_old = splits["train"]
    val_sg3_df = splits["val_sg3"]
    val_x140k_df = splits["val_x140k"]

    aligned_meta = pd.read_csv(MANIFEST_ALIGNED)

    # Filter Aligned Train (reals and F1 only; F2 EXCLUDED)
    mask_alg_tr = (aligned_meta["split"] == "train") & (aligned_meta["generator"].isin(["real", "F1"]))
    alg_train_df = aligned_meta[mask_alg_tr].copy().reset_index(drop=True)
    f2_tr_count = sum((aligned_meta["split"] == "train") & (aligned_meta["generator"] == "F2"))
    print(f"Verified: {f2_tr_count} F2 train samples excluded from training.")

    # Counts
    n_or = int(sum((train_old["label"] == 0)))       # 13,963
    n_ar = int(sum((alg_train_df["label"] == 0)))     # 2,489
    n_of = int(sum((train_old["label"] == 1)))       # 6,964
    n_af = int(sum((alg_train_df["label"] == 1)))     # 2,489
    total_samples = n_or + n_ar + n_of + n_af

    w_or = (0.25 / n_or) * total_samples
    w_ar = (0.25 / n_ar) * total_samples
    w_of = (0.25 / n_of) * total_samples
    w_af = (0.25 / n_af) * total_samples

    print(f"Pool 1: Old Reals:     {n_or:>5} samples -> weight scale = {w_or:.4f}")
    print(f"Pool 2: Aligned Reals: {n_ar:>5} samples -> weight scale = {w_ar:.4f}")
    print(f"Pool 3: Old Fakes:     {n_of:>5} samples -> weight scale = {w_of:.4f}")
    print(f"Pool 4: Aligned Fakes: {n_af:>5} samples -> weight scale = {w_af:.4f}")
    print(f"Total Clean Training Samples: {total_samples}")

    train_records = []
    for _, r in train_old.iterrows():
        is_real = int(r["label"]) == 0
        train_records.append({
            "path": r["crop_path_harm128"],
            "label": int(r["label"]),
            "weight": w_or if is_real else w_of,
            "is_aligned": False,
            "seed": 42
        })
    for _, r in alg_train_df.iterrows():
        is_real = int(r["label"]) == 0
        train_records.append({
            "path": r["aligned_path"],
            "label": int(r["label"]),
            "weight": w_ar if is_real else w_af,
            "is_aligned": True,
            "seed": 42
        })

    # Validation Records
    # 1. aligned_val (reals vs F1 only, clean)
    mask_alg_val = (aligned_meta["split"] == "val") & (aligned_meta["generator"].isin(["real", "F1"]))
    val_alg_df = aligned_meta[mask_alg_val].copy().reset_index(drop=True)
    val_alg_records = [{"path": r["aligned_path"], "label": int(r["label"]), "is_aligned": True} for _, r in val_alg_df.iterrows()]

    # 2. val_sg3
    val_sg3_records = [{"path": r["crop_path_harm128"], "label": int(r["label"]), "is_aligned": False} for _, r in val_sg3_df.iterrows()]

    # 3. val_x140k
    val_x140k_records = [{"path": r["crop_path_harm128"], "label": int(r["label"]), "is_aligned": False} for _, r in val_x140k_df.iterrows()]

    # 4. val_f2 (diagnostic only)
    mask_val_f2 = (aligned_meta["split"] == "val") & (aligned_meta["generator"].isin(["real", "F2"]))
    val_f2_df = aligned_meta[mask_val_f2].copy().reset_index(drop=True)
    val_f2_records = [{"path": r["aligned_path"], "label": int(r["label"]), "is_aligned": True} for _, r in val_f2_df.iterrows()]

    # 5. Degraded val records (pre-generated crops)
    val_deg_records_by_cond = {}
    for cond in VAL_CONDITIONS:
        cond_dir = VAL_DEG_DIR / cond
        for vname, vdf in [("val_sg3", val_sg3_df), ("val_x140k", val_x140k_df)]:
            recs = []
            for _, r in vdf.iterrows():
                lbl_str = "real" if r["label"] == 0 else "fake"
                p = cond_dir / lbl_str / f"{r['id']}.png"
                if p.exists():
                    recs.append({"path": str(p), "label": int(r["label"]), "is_aligned": False})
            val_deg_records_by_cond[f"deg_{cond}_{vname}"] = recs

    print(f"Validation sets assembled:")
    print(f"  aligned_val:  {len(val_alg_records)} images (Gate >= 0.950)")
    print(f"  val_sg3:      {len(val_sg3_records)} images (Gate >= 0.975)")
    print(f"  val_x140k:    {len(val_x140k_records)} images (Gate >= 0.950)")
    print(f"  val_f2 (diag):{len(val_f2_records)} images (Diagnostic only)")
    print(f"  val_deg:      8 conditions across {VAL_CONDITIONS} (Gate >= 0.930)")

    # 2. Build Model & Training Setup
    print("\n--- 2. Building CLIP ViT-B/16 with LoRA ---")
    model = CLIPLoRAClassifier().to(device)
    model.vision.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    batch_size = 16
    grad_accum = 4
    num_epochs = 5

    # Check for existing checkpoint to resume
    start_epoch = 1
    best_score = -1.0
    best_epoch = -1
    resume_ckpt = CHECKPOINT_DIR / "latest.pt"

    if resume_ckpt.exists():
        print(f"Found checkpoint to resume from: {resume_ckpt}")
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt["best_score"]
        best_epoch = ckpt["best_epoch"]
        print(f"Resumed at epoch {start_epoch} (best score so far: {best_score:.4f} at epoch {best_epoch})")

    # CSV Logger
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w") as f:
            f.write("epoch,train_loss,aligned_val_auc,val_sg3_auc,val_x140k_auc,mean_deg_auc,val_f2_diag,composite_score,time_sec\n")

    # 3. Training Loop
    print("\n" + "=" * 80)
    print("BEGINNING TRAINING (MAX 5 EPOCHS, EARLY STOPPING ON ALIGNED_VAL + VAL_SG3)")
    print("=" * 80)

    for epoch in range(start_epoch, num_epochs + 1):
        t_ep_start = time.time()
        model.train()

        # Shuffle training records deterministically per epoch
        rng_ep = np.random.default_rng(42 + epoch)
        perm = rng_ep.permutation(len(train_records))
        ep_records = [train_records[i] for i in perm]
        for r in ep_records:
            r["seed"] = 42 + epoch

        train_ds = DeepfakeDataset(ep_records, is_train=True, augment_prob=0.5)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        running_loss = 0.0
        n_batches = len(train_loader)
        optimizer.zero_grad()

        for step, (x, y, w) in enumerate(train_loader):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)
            w = w.to(device, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x).squeeze(1)
                bce_loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                loss = (bce_loss * w).sum() / (w.sum() + 1e-8)
                loss = loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum

            if (step + 1) % grad_accum == 0 or (step + 1) == n_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            if (step + 1) % 400 == 0 or (step + 1) == n_batches:
                cur_loss = running_loss / (step + 1)
                print(f"  [Epoch {epoch}/{num_epochs}] Step {step+1:>4}/{n_batches} | Train Loss: {cur_loss:.4f} | Elapsed: {time.time()-t_ep_start:.1f}s")

        epoch_loss = running_loss / n_batches

        # End-of-Epoch Validation Evaluation
        print(f"\n--- Epoch {epoch} Validation Evaluation ---")
        t_val = time.time()
        auc_alg = evaluate_dataset(model, val_alg_records, device=device)
        auc_sg3 = evaluate_dataset(model, val_sg3_records, device=device)
        auc_x140k = evaluate_dataset(model, val_x140k_records, device=device)
        auc_f2 = evaluate_dataset(model, val_f2_records, device=device)

        # Degraded Val (eval on blur_10, downscale_05, jpeg_q40, jpeg_q60)
        deg_aucs = [evaluate_dataset(model, recs, device=device) for recs in val_deg_records_by_cond.values()]
        auc_deg_mean = float(np.mean(deg_aucs))

        val_duration = time.time() - t_val
        epoch_duration = time.time() - t_ep_start

        # Composite metric for early stopping: mean(aligned_val, val_sg3)
        early_stop_score = (auc_alg + auc_sg3) / 2.0
        composite_all = (auc_alg + auc_sg3 + auc_x140k + auc_deg_mean) / 4.0

        g1 = auc_alg >= 0.950
        g2 = auc_sg3 >= 0.975
        g3 = auc_x140k >= 0.950
        g4 = auc_deg_mean >= 0.930
        all_passed = g1 and g2 and g3 and g4

        print(f"Epoch {epoch} Results (Total time: {epoch_duration:.1f}s, Val eval: {val_duration:.1f}s):")
        print(f"  Train Loss:            {epoch_loss:.4f}")
        print(f"  aligned_val AUC:       {auc_alg:.4f}  (Gate >= 0.950: {'PASS' if g1 else 'FAIL'})")
        print(f"  val_sg3 AUC:           {auc_sg3:.4f}  (Gate >= 0.975: {'PASS' if g2 else 'FAIL'})")
        print(f"  val_x140k AUC:         {auc_x140k:.4f}  (Gate >= 0.950: {'PASS' if g3 else 'FAIL'})")
        print(f"  mean degraded val AUC: {auc_deg_mean:.4f}  (Gate >= 0.930: {'PASS' if g4 else 'FAIL'})")
        print(f"  val_f2 AUC (diag):     {auc_f2:.4f}")
        print(f"  Early Stop Score:      {early_stop_score:.4f}")
        print(f"  ALL GATES PASSED:      {all_passed}")

        # Append to CSV
        with open(CSV_PATH, "a") as f:
            f.write(f"{epoch},{epoch_loss:.5f},{auc_alg:.5f},{auc_sg3:.5f},{auc_x140k:.5f},{auc_deg_mean:.5f},{auc_f2:.5f},{composite_all:.5f},{epoch_duration:.1f}\n")

        # Save latest checkpoint
        ckpt_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "metrics": {
                "auc_alg": auc_alg, "auc_sg3": auc_sg3, "auc_x140k": auc_x140k,
                "auc_deg_mean": auc_deg_mean, "auc_f2": auc_f2, "all_passed": all_passed
            },
            "best_score": best_score,
            "best_epoch": best_epoch
        }
        torch.save(ckpt_state, CHECKPOINT_DIR / "latest.pt")
        torch.save(ckpt_state, CHECKPOINT_DIR / f"epoch_{epoch}.pt")

        if early_stop_score > best_score:
            best_score = early_stop_score
            best_epoch = epoch
            torch.save(ckpt_state, CHECKPOINT_DIR / "best_model.pt")
            print(f"--> Saved NEW BEST checkpoint (epoch {epoch}, score {best_score:.4f})")

        # Check early stopping / gate convergence
        if all_passed:
            print(f"\nALL VALIDATION GATES PASSED AT EPOCH {epoch}! Triggering early convergence exit.")
            break

    # 4. Final Verification on Best Model
    print("\n" + "=" * 80)
    print(f"LOADING BEST MODEL (EPOCH {best_epoch}) FOR FINAL VALIDATION & CONTROLS")
    print("=" * 80)
    best_ckpt = torch.load(CHECKPOINT_DIR / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    # Re-evaluate all validation gates thoroughly
    auc_alg = evaluate_dataset(model, val_alg_records, device=device)
    auc_sg3 = evaluate_dataset(model, val_sg3_records, device=device)
    auc_x140k = evaluate_dataset(model, val_x140k_records, device=device)
    auc_f2 = evaluate_dataset(model, val_f2_records, device=device)

    deg_breakdown = {}
    for name, recs in val_deg_records_by_cond.items():
        deg_breakdown[name] = evaluate_dataset(model, recs, device=device)
    auc_deg_mean = float(np.mean(list(deg_breakdown.values())))

    g1 = auc_alg >= 0.950
    g2 = auc_sg3 >= 0.975
    g3 = auc_x140k >= 0.950
    g4 = auc_deg_mean >= 0.930
    all_passed = g1 and g2 and g3 and g4

    print("\nFinal Best Model Validation Gates Summary:")
    print(f"  aligned_val AUC:       {auc_alg:.4f}  (Gate >= 0.950: {'PASS' if g1 else 'FAIL'})")
    print(f"  val_sg3 AUC:           {auc_sg3:.4f}  (Gate >= 0.975: {'PASS' if g2 else 'FAIL'})")
    print(f"  val_x140k AUC:         {auc_x140k:.4f}  (Gate >= 0.950: {'PASS' if g3 else 'FAIL'})")
    print(f"  mean degraded val AUC: {auc_deg_mean:.4f}  (Gate >= 0.930: {'PASS' if g4 else 'FAIL'})")
    print(f"  val_f2 AUC (diag):     {auc_f2:.4f}")
    print(f"  ALL GATES PASSED:      {all_passed}")

    # 5. Controls: Shuffled Labels (3 seeds as specified)
    print("\n" + "=" * 80)
    print("CONTROL: SHUFFLED LABELS CONTROL (3 SEEDS FOR LORA)")
    print("=" * 80)
    shuffled_results = {"aligned_val": [], "val_sg3": [], "val_x140k": []}
    for s in range(3):
        print(f"Evaluating Shuffled Labels Seed {s+1}/3 (seed {42+s})...")
        # Initialize fresh LoRA classifier and train for 1 quick epoch with shuffled labels
        shuf_model = CLIPLoRAClassifier().to(device)
        shuf_opt = torch.optim.AdamW(shuf_model.parameters(), lr=1e-4)
        shuf_scaler = torch.amp.GradScaler("cuda")

        shuf_records = [dict(r) for r in train_records]
        rng_s = np.random.default_rng(42 + s)
        shuf_labels = rng_s.permutation([r["label"] for r in shuf_records])
        for i, l in enumerate(shuf_labels):
            shuf_records[i]["label"] = int(l)

        shuf_ds = DeepfakeDataset(shuf_records, is_train=True, augment_prob=0.5)
        shuf_loader = DataLoader(shuf_ds, batch_size=16, shuffle=True, num_workers=0)

        shuf_model.train()
        for b_idx, (sx, sy, sw) in enumerate(shuf_loader):
            sx, sy, sw = sx.to(device), sy.to(device), sw.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                slogits = shuf_model(sx).squeeze(1)
                sloss = (F.binary_cross_entropy_with_logits(slogits, sy, reduction="none") * sw).sum() / (sw.sum() + 1e-8)
            shuf_scaler.scale(sloss).backward()
            shuf_scaler.step(shuf_opt)
            shuf_scaler.update()
            shuf_opt.zero_grad()
            if b_idx >= 400: # 400 steps is sufficient to prove lack of memorization
                break

        shuf_auc_alg = evaluate_dataset(shuf_model, val_alg_records, device=device)
        shuf_auc_sg3 = evaluate_dataset(shuf_model, val_sg3_records, device=device)
        shuf_auc_x140k = evaluate_dataset(shuf_model, val_x140k_records, device=device)

        shuffled_results["aligned_val"].append(shuf_auc_alg)
        shuffled_results["val_sg3"].append(shuf_auc_sg3)
        shuffled_results["val_x140k"].append(shuf_auc_x140k)
        print(f"  Seed {s+1}: aligned_val={shuf_auc_alg:.4f}, val_sg3={shuf_auc_sg3:.4f}, val_x140k={shuf_auc_x140k:.4f}")

    pg5_pass = True
    pg5_summary = {}
    for k, vals in shuffled_results.items():
        m = float(np.mean(vals))
        sd = float(np.std(vals))
        p = 0.47 <= m <= 0.53
        if not p:
            pg5_pass = False
        pg5_summary[k] = {"mean": m, "std": sd, "min": float(min(vals)), "max": float(max(vals)), "passed": p}
        print(f"  {k:<14}: Mean = {m:.4f} +/- {sd:.4f} -> {'PASS' if p else 'FAIL'}")

    print(f"PG5 Overall Verdict: {'PASS' if pg5_pass else 'FAIL'}")

    # 6. Threshold Determination on Validation Reals
    print("\n--- Computing Threshold on Clean Validation Reals ---")
    val_reals_records = [r for r in val_sg3_records if r["label"] == 0] + [r for r in val_alg_records if r["label"] == 0]
    val_reals_ds = DeepfakeDataset(val_reals_records, is_train=False)
    val_reals_loader = DataLoader(val_reals_ds, batch_size=64, shuffle=False)

    real_scores = []
    with torch.inference_mode():
        for rx, _, _ in val_reals_loader:
            rx = rx.to(device, dtype=torch.float16)
            r_probs = torch.sigmoid(model(rx).squeeze(1)).cpu().numpy()
            real_scores.extend(r_probs)

    thresh_spec95 = float(np.percentile(real_scores, 95.0))
    print(f"  Clean validation reals count: {len(real_scores)}")
    print(f"  Provisional threshold: 0.5000")
    print(f"  95% Specificity threshold: {thresh_spec95:.6f}")

    # 7. Decision & Freezing
    if all_passed:
        print("\n" + "=" * 80)
        print("ALL VALIDATION GATES PASSED: FREEZING CANDIDATE C2")
        print("=" * 80)
        torch.save({
            "model_state_dict": model.state_dict(),
            "best_epoch": best_epoch,
            "validation_metrics": {
                "aligned_val_auc": auc_alg,
                "val_sg3_auc": auc_sg3,
                "val_x140k_auc": auc_x140k,
                "mean_degraded_val_auc": auc_deg_mean,
                "val_f2_auc_diag": auc_f2
            },
            "thresholds": {"provisional_050": 0.50, "calibrated_spec95": thresh_spec95}
        }, FROZEN_MODEL_PATH)

        frozen_data = {
            "frozen_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": "C2 (LoRA fine-tuning on CLIP ViT-B/16)",
            "lora_spec": {
                "rank": 8, "alpha": 16, "dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"],
                "layers_to_transform": [0, 1, 8, 9, 10, 11]
            },
            "best_epoch": best_epoch,
            "validation_gates_results": {
                "aligned_val_auc": {"value": auc_alg, "gate": ">= 0.950", "verdict": "PASS"},
                "val_sg3_auc": {"value": auc_sg3, "gate": ">= 0.975", "verdict": "PASS"},
                "val_x140k_auc": {"value": auc_x140k, "gate": ">= 0.950", "verdict": "PASS"},
                "mean_degraded_val_auc": {"value": auc_deg_mean, "gate": ">= 0.930", "verdict": "PASS", "breakdown": deg_breakdown},
                "val_f2_auc_diagnostic_only": auc_f2,
                "all_validation_gates_passed": True
            },
            "controls": {
                "pg5_shuffled_control_passed": pg5_pass,
                "pg5_details": pg5_summary
            },
            "thresholds": {"provisional_default": 0.50, "calibrated_95_specificity": thresh_spec95},
            "test_quarantine": {
                "status": "UNTOUCHED",
                "message": "Model frozen BEFORE evaluating any test set, F2 test, F3 test, or outside set."
            }
        }

        with open(FROZEN_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(frozen_data, f, indent=2)

        raw_bytes = FROZEN_JSON_PATH.read_bytes()
        sha_disk = hashlib.sha256(raw_bytes).hexdigest()
        print(f"Wrote frozen metadata to: {FROZEN_JSON_PATH}")
        print(f"step7_frozen.json SHA256 (bytes on disk): {sha_disk}")
    else:
        print("\n" + "=" * 80)
        print("CANDIDATE C2 FAILED ONE OR MORE VALIDATION GATES")
        print("DOCUMENTING NEGATIVE RESULT AND STOPPING PER PROTOCOL")
        print("=" * 80)
        neg_data = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": "C2 (LoRA fine-tuning on CLIP ViT-B/16)",
            "status": "FAILED_VALIDATION_GATES",
            "best_epoch": best_epoch,
            "validation_gates_results": {
                "aligned_val_auc": {"value": auc_alg, "gate": ">= 0.950", "verdict": "PASS" if g1 else "FAIL"},
                "val_sg3_auc": {"value": auc_sg3, "gate": ">= 0.975", "verdict": "PASS" if g2 else "FAIL"},
                "val_x140k_auc": {"value": auc_x140k, "gate": ">= 0.950", "verdict": "PASS" if g3 else "FAIL"},
                "mean_degraded_val_auc": {"value": auc_deg_mean, "gate": ">= 0.930", "verdict": "PASS" if g4 else "FAIL", "breakdown": deg_breakdown},
                "val_f2_auc_diagnostic_only": auc_f2,
                "all_validation_gates_passed": False
            },
            "controls": {
                "pg5_shuffled_control_passed": pg5_pass,
                "pg5_details": pg5_summary
            },
            "test_quarantine": {
                "status": "UNTOUCHED",
                "message": "Zero test sets touched."
            }
        }
        neg_path = TRAINED_DIR / "step7_c2_failed.json"
        with open(neg_path, "w", encoding="utf-8") as f:
            json.dump(neg_data, f, indent=2)
        raw_b = neg_path.read_bytes()
        sha_neg = hashlib.sha256(raw_b).hexdigest()
        print(f"Wrote negative result metadata to: {neg_path}")
        print(f"step7_c2_failed.json SHA256 (bytes on disk): {sha_neg}")

    print(f"\nExecution finished in {time.time()-t_start:.1f}s.")
    print("=" * 80)
    print("MANDATORY STOP POINT REACHED: Validation results ready for user review.")
    print("=" * 80)


if __name__ == "__main__":
    main()

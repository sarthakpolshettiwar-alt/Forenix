r"""
module3/heatmap.py

Occlusion / Sensitivity Heatmap Generator for Module 3 Production Detector.
- Patch size: 32x32
- Stride: 16px (13x13 = 169 patches across 224x224 harm128 crop)
- Occlusion replacement: Neutral mean gray
- Metric: Production model score drop under patch occlusion
- Output: PNG overlay labeled "sensitivity map, not proof"
- Latency: Batched CLIP forward pass (< 0.5 s per image on GPU)
"""

import os
import time
from typing import Tuple, Optional, Any
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

from module3.embedding_extraction import CLIP_MEAN, CLIP_STD, DEVICE

PATCH_SIZE = 32
STRIDE = 16
CROP_DIM = 224
HEATMAP_LABEL = "sensitivity map, not proof"


def generate_sensitivity_heatmap(
    crop_pil: Image.Image,
    clip_model: Any,
    scaler: Any,
    clf: Any,
    out_path: Optional[str] = None,
    device: str = DEVICE
) -> Tuple[str, float]:
    """
    Generate an occlusion sensitivity heatmap on a 224x224 crop.
    Returns (saved_image_path, elapsed_seconds).
    """
    t0 = time.time()

    # Ensure 224x224 RGB
    crop_224 = crop_pil.convert("RGB").resize((CROP_DIM, CROP_DIM), Image.Resampling.BICUBIC)
    crop_np = np.array(crop_224, dtype=np.uint8)

    # 1. Un-occluded baseline score
    base_arr = crop_np.transpose(2, 0, 1).astype(np.float32) / 255.0
    base_norm = (base_arr - CLIP_MEAN) / CLIP_STD
    base_tensor = torch.from_numpy(base_norm).unsqueeze(0)
    if device == "cuda":
        base_tensor = base_tensor.to(device, dtype=torch.float16)
    else:
        base_tensor = base_tensor.to(device)

    with torch.inference_mode():
        v_out = clip_model.vision_model(pixel_values=base_tensor, output_hidden_states=True)
        layers = torch.stack([v_out.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
        base_feat = layers[:, 8:12, :].reshape(1, 4 * 768).cpu().numpy().astype(np.float32)

    base_logit = float(clf.decision_function(scaler.transform(base_feat))[0])

    # 2. Generate 169 occluded patches
    patches = []
    positions = []
    mean_val = np.array([128, 128, 128], dtype=np.uint8)

    for y in range(0, CROP_DIM - PATCH_SIZE + 1, STRIDE):
        for x in range(0, CROP_DIM - PATCH_SIZE + 1, STRIDE):
            c = crop_np.copy()
            c[y:y + PATCH_SIZE, x:x + PATCH_SIZE] = mean_val
            patches.append(c)
            positions.append((y, x))

    n_patches = len(patches)
    grid_dim = int(np.sqrt(n_patches))  # 13

    # Batch tensor preparation
    arr_all = np.stack(patches, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    norm_all = (arr_all - CLIP_MEAN) / CLIP_STD
    batch_tensor = torch.from_numpy(norm_all)
    if device == "cuda":
        batch_tensor = batch_tensor.to(device, dtype=torch.float16)
    else:
        batch_tensor = batch_tensor.to(device)

    # 3. Batched feature extraction
    with torch.inference_mode():
        v_out_batch = clip_model.vision_model(pixel_values=batch_tensor, output_hidden_states=True)
        layers_b = torch.stack([v_out_batch.hidden_states[k][:, 0, :] for k in range(1, 13)], dim=1)
        patch_feats = layers_b[:, 8:12, :].reshape(n_patches, 4 * 768).cpu().numpy().astype(np.float32)

    patch_logits = clf.decision_function(scaler.transform(patch_feats))
    score_drops = np.maximum(0.0, base_logit - patch_logits)

    # 4. Reshape to grid and upsample
    grid = score_drops.reshape((grid_dim, grid_dim))
    max_drop = float(np.max(grid))
    if max_drop > 1e-6:
        grid_norm = (grid / max_drop)
    else:
        grid_norm = np.zeros_like(grid)

    # Smooth upsample to 224x224
    heatmap_224 = cv2.resize(grid_norm, (CROP_DIM, CROP_DIM), interpolation=cv2.INTER_CUBIC)
    heatmap_224 = np.clip(heatmap_224, 0.0, 1.0)
    heatmap_uint8 = (heatmap_224 * 255.0).astype(np.uint8)

    # Color map
    colored_map = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)
    colored_map_rgb = cv2.cvtColor(colored_map, cv2.COLOR_BGR2RGB)

    # Blend overlay (55% original, 45% heatmap)
    blended = cv2.addWeighted(crop_np, 0.55, colored_map_rgb, 0.45, 0)

    # 5. Add label footer ("sensitivity map, not proof")
    footer_height = 28
    canvas = np.zeros((CROP_DIM + footer_height, CROP_DIM, 3), dtype=np.uint8)
    canvas[:CROP_DIM, :CROP_DIM] = blended
    canvas[CROP_DIM:, :] = (20, 20, 20)  # Dark footer

    # Put text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.42
    font_color = (200, 200, 200)
    thickness = 1
    text_size, _ = cv2.getTextSize(HEATMAP_LABEL, font, font_scale, thickness)
    text_x = max(6, (CROP_DIM - text_size[0]) // 2)
    text_y = CROP_DIM + int((footer_height + text_size[1]) / 2) - 3

    cv2.putText(canvas, HEATMAP_LABEL, (text_x, text_y), font, font_scale, font_color, thickness, cv2.LINE_AA)

    # 6. Save image
    if out_path is None:
        os.makedirs(r"C:\Dataset\heatmaps", exist_ok=True)
        out_path = os.path.join(r"C:\Dataset\heatmaps", f"sensitivity_{int(time.time() * 1000)}.png")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    cv2.imwrite(out_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    elapsed = time.time() - t0
    return out_path, float(elapsed)

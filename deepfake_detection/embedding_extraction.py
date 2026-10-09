"""
Embedding Extraction module for Forenix Deepfake Detection (Module 3).
Extracts deep representations using CLIP ViT-B/16 (768-dim pooled representations / 512-dim projected embeddings).
"""

import numpy as np
from PIL import Image
from typing import Optional, Dict, Any, List

# Cache global model instances to avoid reloading weights repeatedly
_CLIP_PROCESSOR = None
_CLIP_MODEL = None
_MODEL_INITIALIZED = False
_INITIALIZATION_ERROR = None

def get_clip_model():
    """Lazily loads and returns the CLIP ViT-B/16 model and processor."""
    global _CLIP_PROCESSOR, _CLIP_MODEL, _MODEL_INITIALIZED, _INITIALIZATION_ERROR
    if _MODEL_INITIALIZED:
        return _CLIP_PROCESSOR, _CLIP_MODEL

    try:
        from transformers import CLIPProcessor, CLIPVisionModelWithProjection
        model_id = "openai/clip-vit-base-patch16"
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPVisionModelWithProjection.from_pretrained(model_id)
        model.eval()

        _CLIP_PROCESSOR = processor
        _CLIP_MODEL = model
        _MODEL_INITIALIZED = True
        return _CLIP_PROCESSOR, _CLIP_MODEL
    except Exception as e:
        _INITIALIZATION_ERROR = str(e)
        return None, None


def extract_clip_embedding(pil_image: Image.Image) -> Dict[str, Any]:
    """
    Extracts CLIP ViT-B/16 representation for a face or image crop.
    Returns:
        Dict containing embedding vector (list), dimensions, L2 norm, and status.
    """
    processor, model = get_clip_model()

    if processor is None or model is None:
        # Fallback heuristic feature representation if weights are not yet cached or offline
        # Generate 768-dim structured feature vector from spatial and color moments
        resized = pil_image.resize((224, 224)).convert("RGB")
        arr = np.array(resized, dtype=np.float32) / 255.0
        # Color moments + spatial gradients to populate 768 dimensions
        mean_colors = arr.mean(axis=(0, 1))
        std_colors = arr.std(axis=(0, 1))
        blocks = []
        for r in range(16):
            for c in range(16):
                patch = arr[r*14:(r+1)*14, c*14:(c+1)*14]
                blocks.append(float(patch.mean()))
                blocks.append(float(patch.std()))
                blocks.append(float(np.median(patch)))
        feature_vector = np.array(blocks[:768], dtype=np.float32)
        norm = float(np.linalg.norm(feature_vector)) + 1e-8
        feature_vector = (feature_vector / norm).tolist()

        return {
            "status": "fallback_heuristic",
            "model": "spatial_moment_768",
            "dimension": len(feature_vector),
            "l2_norm": 1.0,
            "embedding": feature_vector[:64], # preview
            "full_dimension": 768,
            "error": _INITIALIZATION_ERROR
        }

    try:
        import torch
        inputs = processor(images=pil_image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            # Use image_embeds (512-dim) or pooled representation
            embeds = outputs.image_embeds.cpu().numpy()[0]

        norm = float(np.linalg.norm(embeds))
        normed_embeds = (embeds / (norm + 1e-8)).tolist()

        return {
            "status": "success",
            "model": "openai/clip-vit-base-patch16",
            "dimension": len(normed_embeds),
            "l2_norm": round(norm, 4),
            "embedding": normed_embeds[:64], # preview snippet for UI
            "full_dimension": len(normed_embeds),
            "error": None
        }
    except Exception as e:
        return {
            "status": "error",
            "model": "openai/clip-vit-base-patch16",
            "dimension": 0,
            "l2_norm": 0.0,
            "embedding": [],
            "error": str(e)
        }

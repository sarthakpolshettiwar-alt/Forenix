"""
Forenix Module 3: Deepfake Detection.
Provides image-based face extraction, CLIP ViT representation, Fourier spectral forensics,
and interactive investigative reporting.
"""

from .routes import deepfake_bp
from .face_extraction import extract_faces_from_image, FaceExtractionReport
from .embedding_extraction import extract_clip_embedding
from .analysis_engine import analyze_image_for_deepfake

__all__ = [
    "deepfake_bp",
    "extract_faces_from_image",
    "FaceExtractionReport",
    "extract_clip_embedding",
    "analyze_image_for_deepfake"
]

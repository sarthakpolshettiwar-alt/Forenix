"""
Shannon entropy calculation service for Forenix Module 4.
Calculates byte-level randomness in memory-bounded streaming chunks,
providing forensic interpretation and region-level analysis capabilities.
"""

import math
import os
from typing import Dict, Any, List, Optional, Tuple
from ..config import CHUNK_SIZE


def calculate_byte_entropy(byte_data: bytes) -> float:
    """Calculates Shannon entropy for a given bytes buffer. Range: 0.0 to 8.0 bits/byte."""
    if not byte_data:
        return 0.0

    length = len(byte_data)
    counts = [0] * 256
    for b in byte_data:
        counts[b] += 1

    entropy = 0.0
    for count in counts:
        if count > 0:
            p = count / length
            entropy -= p * math.log2(p)

    return round(entropy, 4)


def calculate_file_entropy(file_path: str) -> Dict[str, Any]:
    """
    Computes Shannon entropy for an entire file using memory-bounded streaming chunks.
    Reads chunk by chunk into a 256-integer histogram.
    Memory overhead is constant (< 2KB) regardless of file size.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found for entropy analysis: {os.path.basename(file_path)}")

    counts = [0] * 256
    total_bytes = 0

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            for b in chunk:
                counts[b] += 1

    if total_bytes == 0:
        return {
            "entropy": 0.0,
            "total_bytes": 0,
            "interpretation": "Empty file (0.00 bits/byte)",
            "status": "CLEAN",
            "is_sampled": False,
            "forensic_disclaimer": "File contains 0 bytes."
        }

    entropy = 0.0
    for count in counts:
        if count > 0:
            p = count / total_bytes
            entropy -= p * math.log2(p)

    entropy = round(entropy, 4)

    # Forensic Interpretation
    if entropy < 1.0:
        interpretation = "Extremely low byte randomness (repetitive or sparse data structure)"
        status = "CLEAN"
    elif entropy < 5.0:
        interpretation = "Low-to-moderate entropy (plain text, structured data, or source code)"
        status = "CLEAN"
    elif entropy < 7.0:
        interpretation = "Moderate-to-high entropy (rich formatted document, compiled code, or mixed binary)"
        status = "INFO"
    elif entropy < 7.5:
        interpretation = "High entropy (compressed data stream, modern media, or packed code)"
        status = "SUSPICIOUS"
    else:
        interpretation = "Very high byte-level entropy; typically indicates dense compression, encryption, or code packing"
        status = "SUSPICIOUS"

    return {
        "entropy": entropy,
        "total_bytes": total_bytes,
        "interpretation": interpretation,
        "status": status,
        "is_sampled": False,
        "forensic_disclaimer": (
            "High entropy is NOT definitive proof of malware. Legitimate compressed archives, "
            "media containers, and encrypted documents naturally exhibit high entropy. "
            "Entropy findings must be correlated with structural evidence."
        )
    }


def calculate_region_entropy(file_path: str, offset: int, length: int) -> Dict[str, Any]:
    """
    Calculates Shannon entropy for a bounded region/slice within a file.
    Prepares architecture for PE sections or specific archive members.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found for region entropy: {os.path.basename(file_path)}")

    counts = [0] * 256
    bytes_read = 0

    with open(file_path, "rb") as f:
        f.seek(offset)
        remaining = length
        while remaining > 0:
            to_read = min(CHUNK_SIZE, remaining)
            chunk = f.read(to_read)
            if not chunk:
                break
            bytes_read += len(chunk)
            remaining -= len(chunk)
            for b in chunk:
                counts[b] += 1

    if bytes_read == 0:
        return {"entropy": 0.0, "offset": offset, "length": 0, "status": "CLEAN"}

    entropy = 0.0
    for count in counts:
        if count > 0:
            p = count / bytes_read
            entropy -= p * math.log2(p)

    return {
        "entropy": round(entropy, 4),
        "offset": offset,
        "length": bytes_read,
        "status": "SUSPICIOUS" if entropy >= 7.5 else "INFO"
    }

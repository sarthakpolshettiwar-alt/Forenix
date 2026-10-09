"""
Cryptographic fingerprinting service for Forenix Module 4.
Computes SHA-256, SHA-1, and MD5 hashes in memory-bounded streaming chunks.
"""

import hashlib
import os
from typing import Dict
from ..config import CHUNK_SIZE


def compute_file_hashes(file_path: str) -> Dict[str, str]:
    """
    Computes SHA-256, SHA-1, and MD5 hashes using streaming chunk reads.
    Guarantees constant memory consumption regardless of file size.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Target sample not found for hashing: {os.path.basename(file_path)}")

    h_sha256 = hashlib.sha256()
    h_sha1 = hashlib.sha1()
    h_md5 = hashlib.md5()

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h_sha256.update(chunk)
            h_sha1.update(chunk)
            h_md5.update(chunk)

    return {
        "sha256": h_sha256.hexdigest().lower(),
        "sha1": h_sha1.hexdigest().lower(),
        "md5": h_md5.hexdigest().lower()
    }

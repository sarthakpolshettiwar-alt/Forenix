"""
Security helper functions for Forenix Module 4.
Guarantees strict path isolation, filename sanitization, and traversal prevention.
"""

import os
import re
import uuid
from pathlib import Path
from typing import Optional
from werkzeug.utils import secure_filename as werkzeug_secure_filename
from ..config import MAX_ANALYSIS_FILE_SIZE

# Illegal characters for filenames
ILLEGAL_CHARS_PATTERN = re.compile(r'[\x00-\x1f<>:"/\\|?*]')


def sanitize_filename(raw_filename: Optional[str]) -> str:
    """
    Sanitizes an untrusted user-supplied filename.
    Guarantees:
    - Never returns empty string (falls back to sample_<uuid>.bin)
    - Strips path components, null bytes, and shell/filesystem control characters
    - Truncates excessively long filenames to a safe length (128 chars)
    """
    if not raw_filename or not isinstance(raw_filename, str):
        return f"sample_{uuid.uuid4().hex[:8]}.bin"

    # Strip null bytes and control chars
    cleaned = ILLEGAL_CHARS_PATTERN.sub('', raw_filename).strip()
    
    # Strip any directory separators that might have slipped through
    cleaned = os.path.basename(cleaned)
    
    # Run through Werkzeug's secure_filename
    sec_name = werkzeug_secure_filename(cleaned)
    
    if not sec_name or sec_name in ('.', '..'):
        # Extract extension if safe
        ext = Path(cleaned).suffix
        clean_ext = re.sub(r'[^a-zA-Z0-9._-]', '', ext)[:16]
        return f"sample_{uuid.uuid4().hex[:8]}{clean_ext if clean_ext.startswith('.') else '.bin'}"
    
    # Restrict length
    if len(sec_name) > 128:
        base, ext = os.path.splitext(sec_name)
        sec_name = base[:120] + ext[:8]
        
    return sec_name


def generate_safe_storage_id() -> str:
    """Generates an internal UUID4 identifier used for on-disk file storage."""
    return uuid.uuid4().hex


def validate_path_traversal(base_directory: str, target_path: str) -> bool:
    """
    Validates that target_path resolves strictly within base_directory.
    Protects against directory traversal attacks (e.g. ../../../etc/passwd).
    """
    try:
        base_resolved = Path(base_directory).resolve()
        target_resolved = Path(target_path).resolve()
        return target_resolved == base_resolved or base_resolved in target_resolved.parents
    except Exception:
        return False


def sanitize_archive_member_path(member_path: str) -> Optional[str]:
    """
    Sanitizes and normalizes an archive member's path.
    Detects path traversal attempts (e.g. '../../evil.exe', '..\\evil.exe', absolute paths).
    Returns normalized forward-slash relative path if safe, or None if malicious.
    """
    if not member_path or not isinstance(member_path, str):
        return None

    # Check for null bytes or control characters
    if '\x00' in member_path:
        return None

    # Check for Windows drive letters (e.g. C:, D:)
    if re.match(r'^[a-zA-Z]:', member_path):
        return None

    # Normalize backslashes to forward slashes
    normalized = member_path.replace('\\', '/')

    # Check for leading slashes (absolute paths)
    if normalized.startswith('/'):
        return None

    # Split into path components and evaluate
    parts = normalized.split('/')
    for part in parts:
        if part in ('..', '~'):
            return None

    # Remove redundant empty parts or single dots
    clean_parts = [p for p in parts if p and p != '.']
    if not clean_parts:
        return None

    return '/'.join(clean_parts)


def is_safe_file_size(file_size_bytes: int, max_limit: int = MAX_ANALYSIS_FILE_SIZE) -> bool:
    """Verifies that the uploaded file size is within acceptable bounds."""
    return 0 < file_size_bytes <= max_limit

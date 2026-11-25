"""
File type and signature identification service for Forenix Module 4.
Detects actual file structure from magic bytes rather than trusting filename extensions.
"""

import os
import mimetypes
from pathlib import Path
from typing import Dict, Any, Optional

# Attempt puremagic import; fallback to built-in signature dictionary if not installed
try:
    import puremagic
    HAS_PUREMAGIC = True
except ImportError:
    HAS_PUREMAGIC = False

# Known static file signatures for core forensic verification
STATIC_SIGNATURES = [
    # Magic bytes, offset, extension, MIME, human description, is_archive
    (b'PK\x03\x04', 0, '.zip', 'application/zip', 'ZIP Archive', True),
    (b'PK\x05\x06', 0, '.zip', 'application/zip', 'Empty ZIP Archive', True),
    (b'PK\x07\x08', 0, '.zip', 'application/zip', 'Spanned ZIP Archive', True),
    (b'MZ', 0, '.exe', 'application/vnd.microsoft.portable-executable', 'Windows Portable Executable (PE)', False),
    (b'%PDF', 0, '.pdf', 'application/pdf', 'Adobe Portable Document (PDF)', False),
    (b'\x7fELF', 0, '.elf', 'application/x-executable', 'Linux Executable and Linkable Format (ELF)', False),
    (b'\x1f\x8b', 0, '.gz', 'application/gzip', 'GZIP Compressed Archive', True),
    (b'\x42\x5a\x68', 0, '.bz2', 'application/x-bzip2', 'BZIP2 Compressed Archive', True),
    (b'\x75\x73\x74\x61\x72', 257, '.tar', 'application/x-tar', 'TAR Archive', True),
    (b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1', 0, '.doc', 'application/x-ole-storage', 'Microsoft OLE Compound Document', False),
    (b'\x89PNG\r\n\x1a\n', 0, '.png', 'image/png', 'PNG Image', False),
    (b'\xff\xd8\xff', 0, '.jpg', 'image/jpeg', 'JPEG Image', False),
    (b'GIF87a', 0, '.gif', 'image/gif', 'GIF Image', False),
    (b'GIF89a', 0, '.gif', 'image/gif', 'GIF Image', False),
    (b'RIFF', 0, '.webp', 'image/webp', 'WebP / RIFF Container', False),
]

ARCHIVE_MIMES = {
    'application/zip', 'application/x-zip-compressed', 'application/gzip',
    'application/x-tar', 'application/x-bzip2', 'application/x-7z-compressed',
    'application/vnd.rar', 'application/x-rar-compressed'
}


def identify_file_type(file_path: str, original_filename: str) -> Dict[str, Any]:
    """
    Identifies actual file format using magic signatures and compares with claimed filename extension.
    Returns:
    {
        "declared_extension": ".pdf",
        "detected_extension": ".exe",
        "detected_mime": "application/vnd.microsoft.portable-executable",
        "detected_format": "Windows Portable Executable (PE)",
        "is_archive": False,
        "is_mismatch": True,
        "mismatch_details": "...",
        "structure_valid": True,
        "signature_match": "MZ"
    }
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found for identification: {os.path.basename(file_path)}")

    file_size = os.path.getsize(file_path)
    declared_ext = Path(original_filename).suffix.lower()

    # Read first 1024 bytes for signature inspection
    with open(file_path, "rb") as f:
        header_sample = f.read(1024)

    detected_mime = "application/octet-stream"
    detected_format = "Unknown Binary"
    detected_ext = ""
    is_archive = False
    signature_match = ""
    structure_valid = False

    # 1. First check our deterministic static signatures
    for sig, offset, ext, mime, desc, arch in STATIC_SIGNATURES:
        if len(header_sample) >= offset + len(sig):
            if header_sample[offset:offset + len(sig)] == sig:
                detected_mime = mime
                detected_format = desc
                detected_ext = ext
                is_archive = arch
                signature_match = sig.decode('latin1', errors='replace')
                structure_valid = True
                break

    # 2. If not matched, try puremagic if available
    if not structure_valid and HAS_PUREMAGIC and header_sample:
        try:
            matches = puremagic.magic_string(header_sample)
            if matches:
                top = matches[0]
                detected_mime = top.mime_type or "application/octet-stream"
                detected_format = top.name or "Binary File"
                detected_ext = top.extension or ""
                signature_match = top.byte_match.decode('latin1', errors='replace')
                structure_valid = True
                if detected_mime in ARCHIVE_MIMES or detected_ext in ('.zip', '.tar', '.gz', '.7z'):
                    is_archive = True
        except Exception:
            pass

    # 3. Handle plain text files
    if not structure_valid and file_size > 0:
        try:
            # Check if content is valid UTF-8/ASCII without null bytes
            decoded = header_sample.decode('utf-8')
            if '\x00' not in decoded:
                detected_mime = "text/plain"
                detected_format = "Plain Text / Script Document"
                detected_ext = declared_ext if declared_ext in ('.txt', '.ps1', '.bat', '.sh', '.py', '.json', '.xml', '.html') else '.txt'
                structure_valid = True
        except UnicodeDecodeError:
            pass

    # 4. Fallback if still unknown
    if not detected_ext:
        # Fall back to mime guess based on declared extension if binary
        guessed_type, _ = mimetypes.guess_type(original_filename)
        detected_mime = detected_mime if detected_mime != "application/octet-stream" else (guessed_type or "application/octet-stream")
        detected_format = detected_format if detected_format != "Unknown Binary" else "Unidentified Binary Stream"
        detected_ext = declared_ext

    # 5. Extension Mismatch Evaluation
    # Note: Document types (.docx, .docm, .xlsx, .xlsm, .pptx, .pptm) are technically ZIP containers,
    # so PK header on Office Open XML files is NOT a mismatch.
    OFFICE_ZIP_EXTENSIONS = {'.docx', '.docm', '.xlsx', '.xlsm', '.pptx', '.pptm', '.jar', '.apk'}
    is_mismatch = False
    mismatch_details = ""

    if declared_ext and detected_ext and declared_ext != detected_ext:
        if declared_ext in OFFICE_ZIP_EXTENSIONS and detected_ext == '.zip':
            # Legitimate container format
            is_mismatch = False
            detected_format = f"Microsoft Office Document ({declared_ext.upper().lstrip('.')})"
        elif declared_ext in ('.jpg', '.jpeg') and detected_ext in ('.jpg', '.jpeg'):
            is_mismatch = False
        elif declared_ext in ('.htm', '.html') and detected_ext in ('.htm', '.html'):
            is_mismatch = False
        elif declared_ext in ('.exe', '.dll', '.sys', '.scr', '.cpl', '.ocx', '.drv') and detected_ext in ('.exe', '.dll', '.sys', '.scr', '.cpl', '.ocx', '.drv'):
            is_mismatch = False
        elif declared_ext in ('.txt', '.md', '.log', '.csv', '.json', '.xml', '.yaml', '.yml', '.py', '.ps1', '.bat', '.sh', '.html') and detected_ext in ('.txt', '.md', '.log', '.csv', '.json', '.xml', '.yaml', '.yml', '.py', '.ps1', '.bat', '.sh', '.html'):
            is_mismatch = False
        else:
            is_mismatch = True
            mismatch_details = (
                f"File extension claimed '{declared_ext}', but file header magic bytes indicate "
                f"actual format is '{detected_format}' ({detected_ext})."
            )

    return {
        "declared_extension": declared_ext,
        "detected_extension": detected_ext,
        "detected_mime": detected_mime,
        "detected_format": detected_format,
        "is_archive": is_archive,
        "is_mismatch": is_mismatch,
        "mismatch_details": mismatch_details,
        "structure_valid": structure_valid,
        "signature_match": signature_match,
        "file_size": file_size
    }

"""
Defensive archive inspection service for Forenix Module 4.
Performs safe static inspection of ZIP archives, nested containers, and member metadata.
Strictly defends against Zip-Bombs, path traversal attacks, and resource exhaustion.
DO NOT EXECUTE ARCHIVE MEMBERS.
"""

import os
import io
import zipfile
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from ..config import (
    MAX_ARCHIVE_DEPTH,
    MAX_ARCHIVE_FILES,
    MAX_TOTAL_UNCOMPRESSED_SIZE,
    MAX_SINGLE_ENTRY_SIZE,
    MAX_COMPRESSION_RATIO,
    EXECUTABLE_EXTENSIONS,
    SCRIPT_EXTENSIONS,
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS
)
from ..utils.security import sanitize_archive_member_path
from ..models.finding import Finding

logger = logging.getLogger(__name__)


class ArchiveAnalysisResult:
    """Encapsulates the complete result of defensive archive inspection."""
    def __init__(self):
        self.is_archive = True
        self.entry_count = 0
        self.total_uncompressed_size = 0
        self.total_compressed_size = 0
        self.compression_ratio = 1.0
        self.nested_archive_count = 0
        self.executable_count = 0
        self.script_count = 0
        self.document_count = 0
        self.image_count = 0
        self.unknown_count = 0
        self.file_tree: List[Dict[str, Any]] = []
        self.findings: List[Finding] = []
        self.limits_exceeded = False
        self.limit_reason = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_archive": self.is_archive,
            "entry_count": self.entry_count,
            "total_uncompressed_size": self.total_uncompressed_size,
            "total_compressed_size": self.total_compressed_size,
            "compression_ratio": round(self.compression_ratio, 2),
            "nested_archive_count": self.nested_archive_count,
            "executable_count": self.executable_count,
            "script_count": self.script_count,
            "document_count": self.document_count,
            "image_count": self.image_count,
            "unknown_count": self.unknown_count,
            "limits_exceeded": self.limits_exceeded,
            "limit_reason": self.limit_reason,
            "file_tree": self.file_tree
        }


def inspect_zip_archive(file_path: str, original_filename: str) -> ArchiveAnalysisResult:
    """
    Safely inspects a ZIP archive file without extracting to disk.
    Recursively inspects nested ZIPs in memory up to MAX_ARCHIVE_DEPTH.
    Enforces strict Zip-Bomb, traversal, and file-count bounds.
    """
    result = ArchiveAnalysisResult()
    archive_size = os.path.getsize(file_path)

    # Check if file has ZIP magic bytes or declared .zip extension
    with open(file_path, "rb") as f_head:
        header_sample = f_head.read(4)

    is_pk = header_sample.startswith(b"PK")
    claims_zip = original_filename.lower().endswith(".zip")

    if not zipfile.is_zipfile(file_path):
        if is_pk or claims_zip:
            result.is_archive = True
            result.findings.append(Finding(
                category="Archive Analysis",
                check_name="Archive Integrity",
                status="ERROR",
                severity="MEDIUM",
                title="Corrupted or Truncated ZIP Archive",
                explanation="File has ZIP signature or .zip extension, but central directory records are missing or corrupted.",
                evidence={"filename": original_filename, "size": archive_size, "header": str(header_sample)}
            ))
            return result
        result.is_archive = False
        return result

    try:
        with zipfile.ZipFile(file_path, 'r') as zf:
            _inspect_zip_entries(
                zf=zf,
                parent_path="",
                current_depth=1,
                result=result,
                total_entries_counter=[0],
                total_uncompressed_counter=[0]
            )
    except zipfile.BadZipFile as exc:
        result.findings.append(Finding(
            category="Archive Analysis",
            check_name="Archive Integrity",
            status="ERROR",
            severity="MEDIUM",
            title="Corrupted or Malformed ZIP File",
            explanation=f"The uploaded ZIP archive contains corrupted central headers: {str(exc)}",
            evidence={"archive_filename": original_filename, "archive_size": archive_size}
        ))
        return result
    except Exception as exc:
        logger.warning("Error inspecting archive: %s", exc)
        result.findings.append(Finding(
            category="Archive Analysis",
            check_name="Archive Inspection",
            status="ERROR",
            severity="MEDIUM",
            title="Archive Inspection Failure",
            explanation="Failed to parse archive headers cleanly.",
            evidence={"archive_filename": original_filename}
        ))
        return result

    # Compute overall compression ratio
    comp_size = max(result.total_compressed_size, archive_size, 1)
    result.compression_ratio = result.total_uncompressed_size / comp_size

    # Check for excessive compression ratio (Zip-Bomb indicator)
    if result.compression_ratio > MAX_COMPRESSION_RATIO:
        result.limits_exceeded = True
        result.limit_reason = f"Compression ratio {result.compression_ratio:.1f}x exceeds maximum safe threshold ({MAX_COMPRESSION_RATIO}x)."
        result.findings.append(Finding(
            category="Archive Security",
            check_name="Zip-Bomb / Decompression Bomb Protection",
            status="HIGH_RISK",
            severity="HIGH",
            title="Anomalously High Compression Ratio (Potential Zip Bomb)",
            explanation=(
                f"The archive exhibits an extreme compression ratio ({result.compression_ratio:.1f}:1). "
                f"Compressed size: {comp_size} bytes expands to {result.total_uncompressed_size} bytes. "
                "This pattern is characteristic of a Zip Bomb designed to induce denial of service."
            ),
            evidence={
                "compressed_size": comp_size,
                "uncompressed_size": result.total_uncompressed_size,
                "compression_ratio": round(result.compression_ratio, 2),
                "threshold": MAX_COMPRESSION_RATIO
            },
            points=50.0
        ))

    # Add general summary finding
    result.findings.append(Finding(
        category="Archive Analysis",
        check_name="Archive Inventory",
        status="INFO",
        severity="INFO",
        title=f"ZIP Archive Inspected: {result.entry_count} Entries",
        explanation=(
            f"Successfully inventoried {result.entry_count} member items across "
            f"{result.nested_archive_count} nested archive container(s). "
            f"Total uncompressed volume: {result.total_uncompressed_size / (1024 * 1024):.2f} MB."
        ),
        evidence={
            "entry_count": result.entry_count,
            "nested_archive_count": result.nested_archive_count,
            "executable_count": result.executable_count,
            "script_count": result.script_count,
            "document_count": result.document_count,
            "image_count": result.image_count
        }
    ))

    return result


def _inspect_zip_entries(
    zf: zipfile.ZipFile,
    parent_path: str,
    current_depth: int,
    result: ArchiveAnalysisResult,
    total_entries_counter: List[int],
    total_uncompressed_counter: List[int]
) -> None:
    """Internal recursive worker to inspect zip entries with defensive limits."""
    infolist = zf.infolist()

    for info in infolist:
        total_entries_counter[0] += 1
        result.entry_count += 1

        # Enforce maximum total files across archive
        if total_entries_counter[0] > MAX_ARCHIVE_FILES:
            result.limits_exceeded = True
            result.limit_reason = f"Archive exceeds maximum entry count limit ({MAX_ARCHIVE_FILES} files)."
            result.findings.append(Finding(
                category="Archive Security",
                check_name="Resource Exhaustion Defense",
                status="HIGH_RISK",
                severity="HIGH",
                title="Archive File Count Limit Exceeded",
                explanation=f"The archive contains more than {MAX_ARCHIVE_FILES} entries. Analysis stopped defensively.",
                evidence={"entries_discovered": total_entries_counter[0], "limit": MAX_ARCHIVE_FILES},
                points=40.0
            ))
            return

        # Check for path traversal in archive member
        sanitized_rel_path = sanitize_archive_member_path(info.filename)
        if sanitized_rel_path is None:
            # Traversal attempt or illegal character detected!
            result.findings.append(Finding(
                category="Archive Security",
                check_name="Archive Path Traversal",
                status="HIGH_RISK",
                severity="CRITICAL",
                title="Unsafe Archive Member Path (Path Traversal Attempt)",
                explanation=(
                    f"Archive member '{info.filename}' contains path traversal sequences ('../' or absolute roots) "
                    "attempting to escape the controlled analysis directory."
                ),
                evidence={"raw_member_name": info.filename, "depth": current_depth},
                points=50.0
            ))
            # Continue inspecting other members, but skip processing this malicious entry
            continue

        # Accumulate uncompressed size
        total_uncompressed_counter[0] += info.file_size
        result.total_uncompressed_size += info.file_size
        result.total_compressed_size += info.compress_size

        # Check single entry size limit
        if info.file_size > MAX_SINGLE_ENTRY_SIZE:
            result.limits_exceeded = True
            result.limit_reason = f"Entry '{sanitized_rel_path}' exceeds single file size limit ({MAX_SINGLE_ENTRY_SIZE / (1024*1024):.1f}MB)."
            result.findings.append(Finding(
                category="Archive Security",
                check_name="Single Entry Size Limit",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Oversized Archive Member Discovered",
                explanation=f"Member '{sanitized_rel_path}' expands to {info.file_size / (1024*1024):.2f} MB.",
                evidence={"member": sanitized_rel_path, "size": info.file_size, "limit": MAX_SINGLE_ENTRY_SIZE},
                points=20.0
            ))

        # Check cumulative uncompressed limit
        if total_uncompressed_counter[0] > MAX_TOTAL_UNCOMPRESSED_SIZE:
            result.limits_exceeded = True
            result.limit_reason = f"Archive expands beyond total uncompressed limit ({MAX_TOTAL_UNCOMPRESSED_SIZE / (1024*1024):.1f}MB)."
            result.findings.append(Finding(
                category="Archive Security",
                check_name="Decompression Bomb Defense",
                status="HIGH_RISK",
                severity="HIGH",
                title="Decompression Size Limit Exceeded",
                explanation=f"Cumulative uncompressed size exceeds {MAX_TOTAL_UNCOMPRESSED_SIZE / (1024*1024):.1f} MB.",
                evidence={"total_uncompressed_bytes": total_uncompressed_counter[0], "limit": MAX_TOTAL_UNCOMPRESSED_SIZE},
                points=50.0
            ))
            return

        # Classify entry type
        filename = os.path.basename(sanitized_rel_path)
        ext = Path(filename).suffix.lower()
        is_executable = ext in EXECUTABLE_EXTENSIONS
        is_script = ext in SCRIPT_EXTENSIONS
        is_doc = ext in DOCUMENT_EXTENSIONS
        is_img = ext in IMAGE_EXTENSIONS
        is_nested_archive = ext == '.zip'

        full_display_path = f"{parent_path}/{sanitized_rel_path}" if parent_path else sanitized_rel_path

        if is_executable:
            result.executable_count += 1
            result.findings.append(Finding(
                category="Archive Analysis",
                check_name="Executable Discovery",
                status="HIGH_RISK" if ext in {'.exe', '.scr', '.com', '.pif', '.dll'} else "SUSPICIOUS",
                severity="HIGH" if ext in {'.exe', '.scr', '.com', '.pif', '.dll'} else "MEDIUM",
                title=f"Nested Executable Discovered Inside Archive: {filename}",
                explanation=(
                    f"Executable binary payload '{sanitized_rel_path}' ({info.file_size} bytes) "
                    "was located inside the archive. Archives delivering nested executables "
                    "represent a high-risk delivery and evasion staging pattern."
                ),
                evidence={"path": full_display_path, "size": info.file_size, "extension": ext},
                points=35.0 if ext in {'.exe', '.scr', '.com', '.pif'} else 20.0
            ))
        elif is_script:
            result.script_count += 1
            # Dangerous staging extensions often abused as dropper payloads in archives
            is_staging_script = ext in {'.vbs', '.vbe', '.js', '.jse', '.wsf', '.wsh', '.hta', '.bat', '.cmd'}
            if is_staging_script:
                result.findings.append(Finding(
                    category="Archive Analysis",
                    check_name="Script Discovery",
                    status="SUSPICIOUS",
                    severity="MEDIUM",
                    title=f"Staging Script Discovered Inside Archive: {filename}",
                    explanation=(
                        f"Executable staging script '{sanitized_rel_path}' ({ext}) discovered inside the archive. "
                        "Windows Script Host and batch files in archives are frequently utilized as dropper payloads."
                    ),
                    evidence={"path": full_display_path, "size": info.file_size, "extension": ext},
                    points=15.0
                ))
            else:
                result.findings.append(Finding(
                    category="Archive Analysis",
                    check_name="Script Discovery",
                    status="INFO",
                    severity="INFO",
                    title=f"Source Script Present in Archive: {filename}",
                    explanation=f"Text/source code script '{sanitized_rel_path}' ({ext}) identified inside archive.",
                    evidence={"path": full_display_path, "size": info.file_size, "extension": ext},
                    points=0.0
                ))
        elif is_doc:
            result.document_count += 1
        elif is_img:
            result.image_count += 1
        elif not info.is_dir() and not is_nested_archive:
            result.unknown_count += 1

        # Record tree node
        tree_node = {
            "name": filename,
            "path": full_display_path,
            "is_dir": info.is_dir(),
            "uncompressed_size": info.file_size,
            "compressed_size": info.compress_size,
            "crc": hex(info.CRC),
            "depth": current_depth,
            "is_executable": is_executable,
            "is_script": is_script,
            "is_nested_archive": is_nested_archive,
            "extension": ext
        }
        result.file_tree.append(tree_node)

        # Handle nested archive inspection
        if is_nested_archive and not info.is_dir() and info.file_size > 0:
            result.nested_archive_count += 1
            if current_depth >= MAX_ARCHIVE_DEPTH:
                result.findings.append(Finding(
                    category="Archive Analysis",
                    check_name="Archive Recursion Limit",
                    status="INFO",
                    severity="LOW",
                    title=f"Archive Recursion Limit Reached ({MAX_ARCHIVE_DEPTH} Levels)",
                    explanation=(
                        f"Nested archive '{sanitized_rel_path}' was not unrolled because the maximum recursion "
                        f"depth limit of {MAX_ARCHIVE_DEPTH} has been reached."
                    ),
                    evidence={"path": full_display_path, "depth": current_depth, "limit": MAX_ARCHIVE_DEPTH}
                ))
            else:
                # Read nested zip in-memory without disk extraction
                try:
                    nested_bytes = zf.read(info)
                    with zipfile.ZipFile(io.BytesIO(nested_bytes), 'r') as nested_zf:
                        _inspect_zip_entries(
                            zf=nested_zf,
                            parent_path=full_display_path,
                            current_depth=current_depth + 1,
                            result=result,
                            total_entries_counter=total_entries_counter,
                            total_uncompressed_counter=total_uncompressed_counter
                        )
                except Exception as nested_exc:
                    logger.info("Could not unroll nested zip '%s': %s", sanitized_rel_path, nested_exc)
                    result.findings.append(Finding(
                        category="Archive Analysis",
                        check_name="Nested Archive Extraction",
                        status="INFO",
                        severity="LOW",
                        title=f"Nested Archive Read Notice: {filename}",
                        explanation=f"Could not parse nested ZIP bytes: {str(nested_exc)}",
                        evidence={"path": full_display_path}
                    ))

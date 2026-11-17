"""
Secure file intake service for Forenix Module 4.
Orchestrates sample validation, staging, fingerprinting, static analysis, and cleanup.
CRITICAL: NEVER EXECUTES UPLOADED FILES.
"""

import os
import shutil
import tempfile
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any

from ..config import MAX_ANALYSIS_FILE_SIZE, CHUNK_SIZE
from ..utils.security import sanitize_filename, generate_safe_storage_id, is_safe_file_size
from ..utils.cleanup import safe_remove_file
from ..models.scan import ScanRecord
from ..models.finding import Finding
from .fingerprint_service import compute_file_hashes
from .file_type_service import identify_file_type
from .analyzer_registry import default_registry
from .risk_engine import evaluate_risk
from .threat_intel import ThreatIntelManager
from ..database import insert_scan

logger = logging.getLogger(__name__)


class IntakeException(Exception):
    """User-facing validation or intake error."""
    pass


def process_file_intake(
    file_storage: Any,
    user_id: int,
    db_path: Optional[str] = None,
    temp_dir: Optional[str] = None
) -> ScanRecord:
    """
    Executes the secure intake and static analysis pipeline:
    1. Validates upload presence and bounds
    2. Sanitizes filename
    3. Stages sample with a randomized internal storage ID
    4. Computes streaming SHA-256, SHA-1, MD5
    5. Identifies binary structure, MIME, and extension consistency
    6. Runs registered analyzers (Structure, Archive, Entropy)
    7. Evaluates explainable risk score
    8. Persists scan record into the database
    9. Safely removes the staged temporary sample
    10. Returns the ScanRecord
    """
    if not file_storage or not hasattr(file_storage, "filename") or not file_storage.filename:
        raise IntakeException("No file was selected for analysis.")

    original_filename = file_storage.filename
    safe_name = sanitize_filename(original_filename)
    declared_ext = Path(safe_name).suffix.lower()

    # Determine staging directory (isolated from web root)
    staging_dir = temp_dir or os.path.join(tempfile.gettempdir(), "forenix_module4_staging")
    os.makedirs(staging_dir, exist_ok=True)

    scan_id = generate_safe_storage_id()
    internal_filename = f"sample_{scan_id}.bin"
    staged_path = os.path.join(staging_dir, internal_filename)

    started_at = datetime.now(timezone.utc).isoformat()
    total_bytes = 0

    try:
        # Stream-save to disk in chunks while enforcing size bounds
        with open(staged_path, "wb") as f_out:
            while True:
                chunk = file_storage.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_ANALYSIS_FILE_SIZE:
                    raise IntakeException(
                        f"File size exceeds the maximum permitted limit of "
                        f"{MAX_ANALYSIS_FILE_SIZE // (1024 * 1024)} MB."
                    )
                f_out.write(chunk)

        if total_bytes == 0:
            raise IntakeException("The uploaded file is empty (0 bytes).")

        logger.info(
            "Sample staged successfully: scan_id=%s, size=%d bytes, safe_name=%s",
            scan_id, total_bytes, safe_name
        )

        # 1. Fingerprinting (SHA-256, SHA-1, MD5)
        hashes = compute_file_hashes(staged_path)

        # 2. File Type & Signature Inspection
        type_info = identify_file_type(staged_path, original_filename)

        # 3. Prepare initial metadata for Analyzer Pipeline
        metadata = {
            "original_filename": original_filename,
            "safe_filename": safe_name,
            "file_size": total_bytes,
            "extension": declared_ext,
            "detected_mime_type": type_info["detected_mime"],
            "detected_file_type": type_info["detected_format"],
            "is_archive": type_info["is_archive"],
            "hashes": hashes
        }

        # 4. Run Analyzer Registry (Structure, Archive, Entropy, PE, PDF, Office, YARA, IOC)
        analyzers_data, findings = default_registry.run_analyzers(staged_path, metadata)

        # 5. Threat Intelligence Enrichment (Optional external service lookup)
        ti_manager = ThreatIntelManager()
        iocs_data = analyzers_data.get("ioc_analyzer", {})
        ti_data = ti_manager.enrich_iocs(iocs_data=iocs_data, file_hashes=hashes)
        if ti_data.get("findings"):
            findings.extend(ti_data["findings"])
            ti_data["findings"] = [f.to_dict() if hasattr(f, "to_dict") else f for f in ti_data["findings"]]

        # 6. Evaluate Explainable Risk Engine (Evidence correlation & anti-inflation)
        risk_assessment = evaluate_risk(findings, iocs_data=iocs_data, ti_data=ti_data)

        # 7. Aggregate Result Data
        completed_at = datetime.now(timezone.utc).isoformat()
        full_result = {
            "metadata": {
                "scan_id": scan_id,
                "original_filename": original_filename,
                "safe_filename": safe_name,
                "file_size": total_bytes,
                "hashes": hashes,
                "started_at_utc": started_at,
                "completed_at_utc": completed_at
            },
            "file_type": analyzers_data.get("structure_analyzer", type_info),
            "archive": analyzers_data.get("archive_analyzer", {}),
            "entropy": analyzers_data.get("entropy_analyzer", {}),
            "pe": analyzers_data.get("pe_analyzer", {}),
            "pdf": analyzers_data.get("pdf_analyzer", {}),
            "office": analyzers_data.get("office_analyzer", {}),
            "yara": analyzers_data.get("yara_analyzer", {}),
            "iocs": iocs_data,
            "threat_intelligence": ti_data,
            "risk_assessment": risk_assessment.to_dict(),
            "findings": [f.to_dict() for f in findings]
        }

        # 7. Create ScanRecord
        scan_record = ScanRecord(
            scan_id=scan_id,
            user_id=user_id,
            original_filename=original_filename,
            safe_filename=safe_name,
            file_size=total_bytes,
            sha256=hashes["sha256"],
            sha1=hashes["sha1"],
            md5=hashes["md5"],
            detected_mime_type=type_info["detected_mime"],
            detected_file_type=type_info["detected_format"],
            extension=declared_ext,
            scan_status="COMPLETED",
            started_at_utc=started_at,
            completed_at_utc=completed_at,
            risk_score=risk_assessment.score,
            severity="CLEAN" if risk_assessment.score == 0 else risk_assessment.severity,
            confidence=risk_assessment.confidence,
            full_result_json="",
            created_at_utc=started_at
        )
        scan_record.set_result_data(full_result)

        # 8. Persist to SQLite
        insert_scan(scan_record, db_path=db_path)
        logger.info("Scan record persisted: scan_id=%s, score=%d", scan_id, risk_assessment.score)

        return scan_record

    finally:
        # Guarantee cleanup of the staged file
        safe_remove_file(staged_path)

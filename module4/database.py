"""
Database management for Forenix Module 4 (Malware Analysis).
Maintains an isolated `malware_scans` table without modifying existing module tables.
"""

import sqlite3
import os
import logging
from typing import Optional, List
from .models.scan import ScanRecord

logger = logging.getLogger(__name__)
DEFAULT_DB_PATH = "usb_forensics.db"


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Creates a configured connection to the SQLite database."""
    target_path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(target_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_malware_db(db_path: Optional[str] = None) -> None:
    """Initializes the malware_scans table and its indexes if not already present."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS malware_scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id TEXT UNIQUE NOT NULL,
            user_id INTEGER NOT NULL,
            original_filename TEXT NOT NULL,
            safe_filename TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            detected_mime_type TEXT,
            detected_file_type TEXT,
            extension TEXT,
            sha256 TEXT NOT NULL,
            sha1 TEXT NOT NULL,
            md5 TEXT NOT NULL,
            scan_status TEXT NOT NULL,
            started_at_utc TEXT NOT NULL,
            completed_at_utc TEXT,
            risk_score INTEGER DEFAULT 0,
            severity TEXT DEFAULT 'CLEAN',
            confidence TEXT DEFAULT 'PROVISIONAL',
            error_message TEXT,
            full_result_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES User(id)
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_malware_scans_user ON malware_scans(user_id, created_at_utc DESC)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_malware_scans_hash ON malware_scans(sha256)")

    # Threat Intelligence Cache Table (Prompt 5)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS malware_ti_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cache_key TEXT UNIQUE NOT NULL,
            provider TEXT NOT NULL,
            ioc_type TEXT NOT NULL,
            ioc_value TEXT NOT NULL,
            verdict TEXT NOT NULL,
            confidence INTEGER DEFAULT 0,
            detections TEXT,
            checked_at_utc TEXT NOT NULL,
            expires_at_utc TEXT NOT NULL,
            raw_reference TEXT,
            status TEXT NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_ti_cache_key ON malware_ti_cache(cache_key)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_ti_cache_expires ON malware_ti_cache(expires_at_utc)")
    conn.commit()
    conn.close()
    logger.info("Module 4 database schemas verified (malware_scans, malware_ti_cache).")


def insert_scan(scan: ScanRecord, db_path: Optional[str] = None) -> int:
    """Inserts a new scan record into the database and returns the row id."""
    init_malware_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO malware_scans (
            scan_id, user_id, original_filename, safe_filename, file_size,
            detected_mime_type, detected_file_type, extension,
            sha256, sha1, md5, scan_status, started_at_utc, completed_at_utc,
            risk_score, severity, confidence, error_message, full_result_json,
            created_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        scan.scan_id, scan.user_id, scan.original_filename, scan.safe_filename,
        scan.file_size, scan.detected_mime_type, scan.detected_file_type,
        scan.extension, scan.sha256, scan.sha1, scan.md5, scan.scan_status,
        scan.started_at_utc, scan.completed_at_utc, scan.risk_score,
        scan.severity, scan.confidence, scan.error_message, scan.full_result_json,
        scan.created_at_utc
    ))
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return row_id


def update_scan(scan: ScanRecord, db_path: Optional[str] = None) -> bool:
    """Updates an existing scan record in the database."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE malware_scans
        SET detected_mime_type = ?,
            detected_file_type = ?,
            extension = ?,
            sha256 = ?,
            sha1 = ?,
            md5 = ?,
            scan_status = ?,
            completed_at_utc = ?,
            risk_score = ?,
            severity = ?,
            confidence = ?,
            error_message = ?,
            full_result_json = ?
        WHERE scan_id = ?
    """, (
        scan.detected_mime_type, scan.detected_file_type, scan.extension,
        scan.sha256, scan.sha1, scan.md5, scan.scan_status,
        scan.completed_at_utc, scan.risk_score, scan.severity,
        scan.confidence, scan.error_message, scan.full_result_json,
        scan.scan_id
    ))
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def get_scan_by_id(scan_id: str, user_id: Optional[int] = None, db_path: Optional[str] = None) -> Optional[ScanRecord]:
    """Retrieves a specific scan record by scan_id, optionally restricting by user_id."""
    init_malware_db(db_path)
    conn = get_db_connection(db_path)
    if user_id is not None:
        row = conn.execute("SELECT * FROM malware_scans WHERE scan_id = ? AND user_id = ?", (scan_id, user_id)).fetchone()
    else:
        row = conn.execute("SELECT * FROM malware_scans WHERE scan_id = ?", (scan_id,)).fetchone()
    conn.close()
    return ScanRecord.from_row(row) if row else None


def get_scans_by_user(user_id: int, limit: int = 50, db_path: Optional[str] = None) -> List[ScanRecord]:
    """Retrieves past scan records for a user sorted by creation time descending."""
    init_malware_db(db_path)
    conn = get_db_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM malware_scans WHERE user_id = ? ORDER BY created_at_utc DESC LIMIT ?",
        (user_id, limit)
    ).fetchall()
    conn.close()
    return [ScanRecord.from_row(row) for row in rows]


def delete_scan(scan_id: str, user_id: int, db_path: Optional[str] = None) -> bool:
    """Deletes a scan record owned by user_id."""
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM malware_scans WHERE scan_id = ? AND user_id = ?", (scan_id, user_id))
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


# =====================================================================
# Threat Intelligence Cache Management (Prompt 5)
# =====================================================================

def get_cached_ti(cache_key: str, db_path: Optional[str] = None) -> Optional[dict]:
    """
    Retrieves a cached threat intelligence lookup by cache_key.
    Returns None if absent or expired.
    """
    from datetime import datetime, timezone
    init_malware_db(db_path)
    conn = get_db_connection(db_path)
    now_utc = datetime.now(timezone.utc).isoformat()
    row = conn.execute(
        "SELECT * FROM malware_ti_cache WHERE cache_key = ? AND expires_at_utc > ?",
        (cache_key, now_utc)
    ).fetchone()
    conn.close()
    if row:
        return dict(row)
    return None


def set_cached_ti(entry: dict, db_path: Optional[str] = None) -> None:
    """
    Upserts a threat intelligence entry into the cache table.
    """
    init_malware_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO malware_ti_cache (
            cache_key, provider, ioc_type, ioc_value, verdict,
            confidence, detections, checked_at_utc, expires_at_utc,
            raw_reference, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(cache_key) DO UPDATE SET
            provider = excluded.provider,
            ioc_type = excluded.ioc_type,
            ioc_value = excluded.ioc_value,
            verdict = excluded.verdict,
            confidence = excluded.confidence,
            detections = excluded.detections,
            checked_at_utc = excluded.checked_at_utc,
            expires_at_utc = excluded.expires_at_utc,
            raw_reference = excluded.raw_reference,
            status = excluded.status
    """, (
        entry["cache_key"],
        entry["provider"],
        entry["ioc_type"],
        entry["ioc_value"],
        entry.get("verdict", "UNKNOWN"),
        int(entry.get("confidence", 0)),
        str(entry.get("detections", "")),
        entry["checked_at_utc"],
        entry["expires_at_utc"],
        str(entry.get("raw_reference", ""))[:2048],
        entry.get("status", "SUCCESS")
    ))
    conn.commit()
    conn.close()


def clear_expired_ti_cache(db_path: Optional[str] = None) -> int:
    """Deletes expired entries from the threat intelligence cache."""
    from datetime import datetime, timezone
    init_malware_db(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    now_utc = datetime.now(timezone.utc).isoformat()
    cursor.execute("DELETE FROM malware_ti_cache WHERE expires_at_utc <= ?", (now_utc,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def query_scans_by_user(
    user_id: int,
    search: Optional[str] = None,
    status: Optional[str] = None,
    risk_level: Optional[str] = None,
    sort_by: str = "newest",
    page: int = 1,
    per_page: int = 15,
    db_path: Optional[str] = None
) -> dict:
    """
    Retrieves filtered, searched, sorted, and paginated scan records strictly for the given user_id.
    Returns:
        dict with keys: 'scans', 'total_count', 'total_pages', 'current_page', 'per_page'
    """
    import math
    init_malware_db(db_path)
    conn = get_db_connection(db_path)

    base_query = "FROM malware_scans WHERE user_id = ?"
    params: list = [user_id]

    # Search filter (filename or SHA256)
    if search and search.strip():
        s_term = f"%{search.strip()}%"
        base_query += " AND (original_filename LIKE ? OR sha256 LIKE ?)"
        params.extend([s_term, s_term])

    # Status filter
    if status and status.upper() not in {"ALL", ""}:
        base_query += " AND UPPER(scan_status) = ?"
        params.append(status.upper())

    # Risk Severity filter
    if risk_level and risk_level.upper() not in {"ALL", ""}:
        r_upper = risk_level.upper()
        if r_upper == "HIGH" or r_upper == "HIGH_RISK":
            base_query += " AND severity = 'HIGH_RISK'"
        elif r_upper == "SUSPICIOUS":
            base_query += " AND severity = 'SUSPICIOUS'"
        elif r_upper == "MODERATE":
            base_query += " AND severity = 'MODERATE'"
        elif r_upper == "LOW" or r_upper == "CLEAN":
            base_query += " AND severity IN ('LOW', 'CLEAN')"

    # Total count query
    count_cursor = conn.cursor()
    count_cursor.execute(f"SELECT COUNT(*) {base_query}", params)
    total_count = count_cursor.fetchone()[0]

    # Sort order
    sort_map = {
        "newest": "created_at_utc DESC",
        "oldest": "created_at_utc ASC",
        "highest_risk": "risk_score DESC, created_at_utc DESC",
        "lowest_risk": "risk_score ASC, created_at_utc DESC"
    }
    order_clause = sort_map.get(sort_by, "created_at_utc DESC")

    # Pagination calculation
    per_page = max(1, min(100, int(per_page)))
    total_pages = max(1, math.ceil(total_count / per_page)) if total_count > 0 else 1
    page = max(1, min(total_pages, int(page)))
    offset = (page - 1) * per_page

    data_query = f"SELECT * {base_query} ORDER BY {order_clause} LIMIT ? OFFSET ?"
    data_params = params + [per_page, offset]

    rows = conn.execute(data_query, data_params).fetchall()
    conn.close()

    scans = [ScanRecord.from_row(row) for row in rows]
    return {
        "scans": scans,
        "total_count": total_count,
        "total_pages": total_pages,
        "current_page": page,
        "per_page": per_page
    }


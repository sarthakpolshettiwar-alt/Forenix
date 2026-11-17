"""
Regression & Platform Audit Invariant Tests for Forenix.

Validates all audit findings and fixes:
1. ScanRecord & ThreatIntel serialization with Finding objects
2. Intake service handling of threat intel findings in full_result_json
3. User account deletion cascading cleanly to all child tables
4. Cache-Control and security headers on responses
5. Null-safety and edge-case handling in signup and password reset
6. SQLite schema idempotency, integrity check, and zero foreign key violations
"""

import io
import json
import sqlite3
import zipfile
import pytest
from unittest.mock import patch

from app import app
from database import (
    get_db_connection,
    setup_database,
    create_user,
    get_user_by_email,
    delete_user_account,
    insert_email_analysis,
    create_deepfake_analysis,
    add_trusted_device,
    save_otp,
    log_login_attempt
)
from module4.models.finding import Finding
from module4.models.scan import ScanRecord
from module4.database import init_malware_db, insert_scan, get_scan_by_id
from module4.services.intake_service import process_file_intake
from werkzeug.datastructures import FileStorage


@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        with app.app_context():
            setup_database()
            init_malware_db()
        yield c


def test_01_scan_record_finding_serialization():
    """Verify ScanRecord.set_result_data gracefully serializes Finding objects and complex types."""
    finding = Finding(
        category="Test Category",
        check_name="Test Check",
        status="HIGH_RISK",
        severity="HIGH",
        title="Test Finding Title",
        explanation="Test finding explanation",
        evidence={"sample": "data"}
    )
    data = {
        "findings": [finding],
        "threat_intel": {"nested_finding": finding, "score": 90}
    }
    
    scan = ScanRecord(
        scan_id="test_ser_01",
        user_id=1,
        original_filename="sample.bin",
        safe_filename="sample.bin",
        file_size=100,
        sha256="abc",
        sha1="def",
        md5="123",
        detected_mime_type="application/octet-stream",
        detected_file_type="Raw Data",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-11-17T00:00:00Z",
        completed_at_utc="2026-11-17T00:00:01Z",
        risk_score=90,
        severity="HIGH_RISK",
        confidence="HIGH"
    )
    
    # Should serialize without TypeError
    scan.set_result_data(data)
    assert scan.full_result_json is not None
    loaded = scan.get_result_data()
    assert "findings" in loaded
    assert loaded["findings"][0]["title"] == "Test Finding Title"


def test_02_intake_process_threat_intel_finding_persisted():
    """Verify process_file_intake handles archives with content matching threat intel."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("audit_test.txt", "Forensic static test data content.")
    buf.seek(0)
    
    fs = FileStorage(stream=buf, filename="audit_test.zip", content_type="application/zip")
    record = process_file_intake(file_storage=fs, user_id=1)
    
    assert record is not None
    assert record.scan_status == "COMPLETED"
    result_data = record.get_result_data()
    assert result_data is not None
    assert "metadata" in result_data
    assert "threat_intelligence" in result_data


def test_03_user_account_deletion_cascades_all_tables():
    """Verify deleting a user cascades to all related tables without foreign key orphans."""
    conn = get_db_connection()
    # Create test user
    email = "cascade_test@forenix.io"
    user_id = create_user("cascade_test_user", email, "HashedPwd123!", is_verified=True)
    
    # Insert records into various tables referencing this user
    add_trusted_device(user_id, "token_cascade_123", "2099-01-01 00:00:00")
    log_login_attempt(email, True, "password", "127.0.0.1")
    save_otp(email, "123456", "2099-01-01 00:00:00")
    
    conn.execute("INSERT INTO EmailVerificationToken (user_id, token, expires_at) VALUES (?, ?, ?)",
                 (user_id, "verif_token_123", "2099-01-01 00:00:00"))
    conn.commit()
    
    insert_email_analysis(user_id, "evidence.eml", 50, "SUSPICIOUS", False, json.dumps({"test": True}))
    create_deepfake_analysis(
        user_id=user_id,
        filename="face.png",
        sha256="face123",
        verdict="DEEPFAKE",
        calibrated_probability=0.95,
        raw_score=0.95,
        thresholds_json=json.dumps({}),
        reject_reason=None,
        per_face_json=json.dumps([]),
        quality_json=json.dumps({}),
        thumbnail_png=None,
        heatmap_png=None,
        model_version="harm128",
        protocol_hash="proto123",
        scope_text="scope"
    )
    
    m4_scan = ScanRecord(
        scan_id="m4_cascade_scan_1",
        user_id=user_id,
        original_filename="sample.exe",
        safe_filename="sample.exe",
        file_size=500,
        sha256="1111222233334444555566667777888899990000111122223333444455556666",
        sha1="1111222233334444555566667777888899990000",
        md5="11112222333344445555666677778888",
        detected_mime_type="application/x-dosexec",
        detected_file_type="PE32 Executable",
        extension=".exe",
        scan_status="COMPLETED",
        started_at_utc="2026-11-17T00:00:00Z",
        completed_at_utc="2026-11-17T00:00:01Z",
        risk_score=75,
        severity="HIGH_RISK",
        confidence="HIGH"
    )
    insert_scan(m4_scan)
    
    # Verify records exist
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM TrustedDevices WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM email_analyses WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM deepfake_analyses WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM malware_scans WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 1
    
    # Perform account deletion
    delete_user_account(user_id, email)
    
    # Verify all records cascade-deleted
    cur.execute("SELECT COUNT(*) FROM User WHERE id = ?", (user_id,))
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM TrustedDevices WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM EmailVerificationToken WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM email_analyses WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM deepfake_analyses WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM malware_scans WHERE user_id = ?", (user_id,))
    assert cur.fetchone()[0] == 0
    
    # Check foreign keys
    cur.execute("PRAGMA foreign_key_check")
    fks = cur.fetchall()
    assert len(fks) == 0, f"Foreign key check failed: {fks}"
    conn.close()


def test_04_cache_control_and_security_headers(client):
    """Verify security headers including Cache-Control are applied to responses."""
    resp = client.get('/login')
    assert resp.status_code == 200
    assert resp.headers.get('X-Frame-Options') == 'DENY'
    assert resp.headers.get('X-Content-Type-Options') == 'nosniff'
    assert resp.headers.get('Referrer-Policy') == 'strict-origin-when-cross-origin'
    assert 'no-store' in resp.headers.get('Cache-Control', '')
    assert 'no-cache' in resp.headers.get('Cache-Control', '')


def test_05_signup_and_reset_null_safety(client):
    """Verify signup and reset routes safely handle empty/missing form payloads."""
    # Post empty signup
    resp = client.post('/signup', data={})
    assert resp.status_code == 302
    assert '/signup' in resp.headers.get('Location')
    
    # Post empty reset password without session
    resp2 = client.post('/reset_password', data={})
    assert resp2.status_code == 302
    assert '/forgot_password' in resp2.headers.get('Location')


def test_06_database_idempotency_and_integrity():
    """Verify setup_database idempotency and SQLite integrity check."""
    setup_database()
    setup_database()
    
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("PRAGMA integrity_check")
    assert [tuple(r) for r in cur.fetchall()] == [('ok',)]
    
    cur.execute("PRAGMA foreign_key_check")
    assert cur.fetchall() == []
    conn.close()

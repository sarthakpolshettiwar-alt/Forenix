"""
Comprehensive test suite for Forenix Module 4:
Malware Analysis & File Threat Intelligence (Prompts 1 & 2).
Tests file identification, fingerprinting, defensive archive unrolling,
Shannon entropy analysis, security controls, and endpoint protections.
"""

import io
import os
import zipfile
import tempfile
import pytest
from flask import url_for

from app import app
from database import get_db_connection, setup_database
from module4.config import (
    MAX_ANALYSIS_FILE_SIZE,
    MAX_ARCHIVE_DEPTH,
    MAX_ARCHIVE_FILES,
    MAX_TOTAL_UNCOMPRESSED_SIZE,
    MAX_COMPRESSION_RATIO
)
from module4.utils.security import (
    sanitize_filename,
    validate_path_traversal,
    sanitize_archive_member_path,
    generate_safe_storage_id
)
from module4.services.fingerprint_service import compute_file_hashes
from module4.services.file_type_service import identify_file_type
from module4.services.entropy_service import calculate_file_entropy, calculate_byte_entropy, calculate_region_entropy
from module4.utils.cleanup import safe_remove_file, safe_remove_dir
from module4.services.archive_service import inspect_zip_archive
from module4.services.analyzer_registry import AnalyzerRegistry
from module4.services.risk_engine import evaluate_findings
from module4.models.finding import Finding
from module4.models.scan import ScanRecord
from module4.database import (
    init_malware_db,
    insert_scan,
    get_scan_by_id,
    get_scans_by_user,
    delete_scan
)
from module4.services.intake_service import process_file_intake, IntakeException


@pytest.fixture
def client():
    """Configures test client with an isolated in-memory or temporary database."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as client:
        with app.app_context():
            init_malware_db()
        yield client


@pytest.fixture
def authenticated_client(client):
    """Provides a client authenticated as user id 1."""
    with client.session_transaction() as sess:
        sess['_user_id'] = '1'
    return client


# =========================================================================
# 1. Filename Sanitization & Path Security
# =========================================================================

def test_sanitize_filename_traversal():
    """Verifies that path traversal sequences and illegal characters are stripped from filenames."""
    assert sanitize_filename("../../../evil.exe") == "evil.exe"
    assert sanitize_filename("..\\..\\malware.dll") == "malware.dll"
    assert sanitize_filename("sample\x00with_null.bin") == "samplewith_null.bin"
    assert sanitize_filename("") != ""
    assert sanitize_filename(None) != ""


def test_validate_path_traversal():
    """Verifies directory boundary enforcement."""
    with tempfile.TemporaryDirectory() as base_dir:
        safe_child = os.path.join(base_dir, "child.bin")
        outside_path = os.path.join(base_dir, "..", "outside.bin")
        assert validate_path_traversal(base_dir, safe_child) is True
        assert validate_path_traversal(base_dir, outside_path) is False


def test_sanitize_archive_member_path():
    """Tests archive entry path traversal defense."""
    assert sanitize_archive_member_path("folder/file.txt") == "folder/file.txt"
    assert sanitize_archive_member_path("folder\\sub\\file.txt") == "folder/sub/file.txt"
    assert sanitize_archive_member_path("../../etc/passwd") is None
    assert sanitize_archive_member_path("..\\..\\windows\\system32\\calc.exe") is None
    assert sanitize_archive_member_path("/absolute/path.txt") is None
    assert sanitize_archive_member_path("C:\\autoexec.bat") is None
    assert sanitize_archive_member_path("safe/../../sneaky.bin") is None


# =========================================================================
# 2. Cryptographic Fingerprinting (SHA-256, SHA-1, MD5)
# =========================================================================

def test_fingerprint_generation():
    """Verifies streaming SHA-256, SHA-1, and MD5 calculations against known hash values."""
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"Forenix Module 4 Forensic Verification Sample")
        tf_path = tf.name

    try:
        hashes = compute_file_hashes(tf_path)
        assert len(hashes["sha256"]) == 64
        assert len(hashes["sha1"]) == 40
        assert len(hashes["md5"]) == 32
        import hashlib
        assert hashes["sha256"] == hashlib.sha256(b"Forenix Module 4 Forensic Verification Sample").hexdigest()
    finally:
        if os.path.exists(tf_path):
            os.remove(tf_path)


# =========================================================================
# 3. File Type & Extension Mismatch Detection
# =========================================================================

def test_file_type_normal_matching():
    """Verifies clean identification when declared extension matches magic bytes."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(b"PK\x03\x04\x14\x00\x00\x00")
        tf_path = tf.name

    try:
        info = identify_file_type(tf_path, "legit.zip")
        assert info["detected_format"] == "ZIP Archive"
        assert info["is_archive"] is True
        assert info["is_mismatch"] is False
    finally:
        os.remove(tf_path)


def test_file_type_extension_mismatch():
    """Verifies detection of PE executable disguised with a .pdf extension."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tf:
        # Write MZ executable header into a .pdf file
        tf.write(b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00")
        tf_path = tf.name

    try:
        info = identify_file_type(tf_path, "invoice.pdf")
        assert "Executable" in info["detected_format"]
        assert info["is_mismatch"] is True
        assert "claimed '.pdf'" in info["mismatch_details"]
    finally:
        os.remove(tf_path)


def test_file_type_malformed_unknown():
    """Verifies handling of unknown binary streams without crashing."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".dat") as tf:
        tf.write(b"\x00\x01\x02\x03\x04\x05")
        tf_path = tf.name

    try:
        info = identify_file_type(tf_path, "mystery.dat")
        assert info["file_size"] == 6
    finally:
        os.remove(tf_path)


# =========================================================================
# 4. Shannon Entropy Analysis
# =========================================================================

def test_entropy_low_sample():
    """Verifies that repetitive uniform byte streams yield low entropy."""
    data = b"A" * 1000
    ent = calculate_byte_entropy(data)
    assert ent == 0.0


def test_entropy_high_sample():
    """Verifies that randomized byte streams yield high entropy near 8.0 bits/byte."""
    import secrets
    random_bytes = secrets.token_bytes(4096)
    ent = calculate_byte_entropy(random_bytes)
    assert ent >= 7.8


def test_file_entropy_streaming():
    """Verifies streaming file entropy calculation with correct interpretation."""
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"Hello world! This is a low entropy plain text file.")
        tf_path = tf.name

    try:
        res = calculate_file_entropy(tf_path)
        assert 1.0 <= res["entropy"] <= 5.0
        assert res["status"] == "CLEAN"
        assert "forensic_disclaimer" in res
    finally:
        os.remove(tf_path)


# =========================================================================
# 5. Defensive Archive Analysis & Security Limits
# =========================================================================

def test_archive_valid_zip():
    """Verifies inventory, compression ratio, and structure of a clean ZIP file."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("readme.txt", "This is documentation.")
        zf.writestr("data/sample.csv", "1,2,3\n4,5,6\n")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "clean.zip")
        assert res.is_archive is True
        assert res.entry_count == 2
        assert res.executable_count == 0
        assert res.script_count == 0
        assert len(res.file_tree) == 2
    finally:
        os.remove(tf_path)


def test_archive_empty_zip():
    """Verifies handling of an empty ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        pass

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "empty.zip")
        assert res.is_archive is True
        assert res.entry_count == 0
    finally:
        os.remove(tf_path)


def test_archive_with_executable_and_script():
    """Verifies identification of executable and script members inside an archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("payload.exe", b"MZ\x90\x00FakePE")
        zf.writestr("setup.ps1", b"Write-Host 'Test'")
        zf.writestr("document.pdf", b"%PDF-1.4\n...")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "suspicious.zip")
        assert res.executable_count == 1
        assert res.script_count == 1
        assert res.document_count == 1
        # Check that findings include executable discovery
        checks = [f.check_name for f in res.findings]
        assert "Executable Discovery" in checks
        assert "Script Discovery" in checks
    finally:
        os.remove(tf_path)


def test_archive_path_traversal_blocked():
    """Verifies that an archive member attempting path traversal is caught and flagged HIGH_RISK."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("../../windows/system32/calc.exe", b"fake binary")
        zf.writestr("safe_file.txt", b"safe content")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "traversal.zip")
        traversal_findings = [f for f in res.findings if f.check_name == "Archive Path Traversal"]
        assert len(traversal_findings) > 0
        assert traversal_findings[0].status == "HIGH_RISK"
    finally:
        os.remove(tf_path)


def test_archive_nested_zip_recursion():
    """Verifies recursive unrolling of nested archives up to MAX_ARCHIVE_DEPTH."""
    # Build inner zip
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, 'w') as inner_zf:
        inner_zf.writestr("deep_payload.bat", b"@echo off")

    # Build outer zip containing inner zip
    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, 'w') as outer_zf:
        outer_zf.writestr("inner.zip", inner_buf.getvalue())
        outer_zf.writestr("outer.txt", b"outer text")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(outer_buf.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "nested.zip")
        assert res.nested_archive_count >= 1
        assert res.script_count >= 1
        paths = [node["path"] for node in res.file_tree]
        assert any("inner.zip/deep_payload.bat" in p for p in paths)
    finally:
        os.remove(tf_path)


def test_archive_zip_bomb_compression_ratio_defense():
    """Verifies that an extreme compression ratio triggers Zip-Bomb defense."""
    buf = io.BytesIO()
    # High compression of repeating zeroes
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("large_zeroes.bin", b"\x00" * (2 * 1024 * 1024))

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "bomb.zip")
        # 2MB of zeroes compresses to under 2KB, ratio > 1000x
        assert res.compression_ratio > MAX_COMPRESSION_RATIO
        bomb_findings = [f for f in res.findings if "Zip-Bomb" in f.check_name]
        assert len(bomb_findings) > 0
        assert bomb_findings[0].status == "HIGH_RISK"
    finally:
        os.remove(tf_path)


def test_archive_deeply_nested_limit_reached():
    """Verifies that nested archives beyond MAX_ARCHIVE_DEPTH trigger a recursion limit finding."""
    # Create 4 levels of nested zips: L4 -> L3 -> L2 -> L1
    buf4 = io.BytesIO()
    with zipfile.ZipFile(buf4, 'w') as z4:
        z4.writestr("payload.txt", "deep payload")

    buf3 = io.BytesIO()
    with zipfile.ZipFile(buf3, 'w') as z3:
        z3.writestr("l4.zip", buf4.getvalue())

    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, 'w') as z2:
        z2.writestr("l3.zip", buf3.getvalue())

    buf1 = io.BytesIO()
    with zipfile.ZipFile(buf1, 'w') as z1:
        z1.writestr("l2.zip", buf2.getvalue())

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf1.getvalue())
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "deep.zip")
        checks = [f.check_name for f in res.findings]
        assert "Archive Recursion Limit" in checks
    finally:
        os.remove(tf_path)


def test_archive_excessive_entry_count(monkeypatch):
    """Verifies that an archive with more entries than MAX_ARCHIVE_FILES triggers resource defense."""
    import module4.services.archive_service as arch_svc
    monkeypatch.setattr(arch_svc, "MAX_ARCHIVE_FILES", 5)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        for i in range(10):
            zf.writestr(f"file_{i}.txt", f"content {i}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = arch_svc.inspect_zip_archive(tf_path, "huge_count.zip")
        assert res.limits_exceeded is True
        checks = [f.check_name for f in res.findings]
        assert "Resource Exhaustion Defense" in checks
    finally:
        os.remove(tf_path)


def test_archive_excessive_decompressed_size(monkeypatch):
    """Verifies that an archive exceeding MAX_TOTAL_UNCOMPRESSED_SIZE triggers decompression defense."""
    import module4.services.archive_service as arch_svc
    monkeypatch.setattr(arch_svc, "MAX_TOTAL_UNCOMPRESSED_SIZE", 500)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("large.txt", "A" * 1500)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(buf.getvalue())
        tf_path = tf.name

    try:
        res = arch_svc.inspect_zip_archive(tf_path, "oversized_decomp.zip")
        assert res.limits_exceeded is True
        checks = [f.check_name for f in res.findings]
        assert "Decompression Bomb Defense" in checks
    finally:
        os.remove(tf_path)


def test_archive_corrupted_zip():
    """Verifies that a truncated or corrupted ZIP archive yields an ERROR finding without crashing."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tf:
        tf.write(b"PK\x03\x04CORRUPTED_ZIP_STREAM_WITHOUT_CENTRAL_DIRECTORY")
        tf_path = tf.name

    try:
        res = inspect_zip_archive(tf_path, "corrupt.zip")
        checks = [f.check_name for f in res.findings]
        assert "Archive Integrity" in checks or "Archive Inspection" in checks
    finally:
        os.remove(tf_path)


def test_entropy_binary_and_region():
    """Verifies region-level entropy calculation."""
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"A" * 100 + b"B" * 100)
        tf_path = tf.name

    try:
        reg_res = calculate_region_entropy(tf_path, offset=0, length=50)
        assert reg_res["entropy"] == 0.0
        assert reg_res["length"] == 50
    finally:
        os.remove(tf_path)


def test_cleanup_safe_handling():
    """Verifies safe cleanup execution on missing paths or protected paths."""
    assert safe_remove_file(None) is False
    assert safe_remove_file("nonexistent_path_12345.bin") is False
    assert safe_remove_dir(None) is False
    assert safe_remove_dir("nonexistent_dir_12345") is False


# =========================================================================
# 6. Database Operations (malware_scans)
# =========================================================================

def test_database_scan_lifecycle():
    """Verifies inserting, querying, and deleting a ScanRecord."""
    scan = ScanRecord(
        scan_id="test_scan_" + generate_safe_storage_id()[:8],
        user_id=1,
        original_filename="sample.bin",
        safe_filename="sample_safe.bin",
        file_size=1024,
        sha256="a" * 64,
        sha1="b" * 40,
        md5="c" * 32,
        detected_mime_type="application/octet-stream",
        detected_file_type="Unknown Binary",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=15,
        severity="CLEAN",
        confidence="PROVISIONAL"
    )

    insert_scan(scan)
    retrieved = get_scan_by_id(scan.scan_id)
    assert retrieved is not None
    assert retrieved.sha256 == "a" * 64
    assert retrieved.risk_score == 15

    user_scans = get_scans_by_user(user_id=1)
    assert any(s.scan_id == scan.scan_id for s in user_scans)

    # Delete
    delete_scan(scan.scan_id, user_id=1)
    assert get_scan_by_id(scan.scan_id) is None


# =========================================================================
# 7. End-to-End Secure Intake Pipeline & Cleanup
# =========================================================================

class MockFileStorage:
    """Mock Flask FileStorage for testing process_file_intake."""
    def __init__(self, filename: str, content: bytes):
        self.filename = filename
        self._stream = io.BytesIO(content)

    def read(self, size: int = -1):
        return self._stream.read(size)


def test_process_file_intake_clean():
    """Tests complete intake lifecycle for a clean text file."""
    mock_file = MockFileStorage("notes.txt", b"Forensic case notes: No indicators of compromise.")
    record = process_file_intake(mock_file, user_id=1)

    assert record.scan_id is not None
    assert record.scan_status == "COMPLETED"
    assert record.file_size > 0
    assert len(record.sha256) == 64
    assert record.risk_score == 0
    assert record.severity == "CLEAN"


def test_process_file_intake_empty_rejected():
    """Verifies that empty file uploads are cleanly rejected."""
    mock_file = MockFileStorage("empty.bin", b"")
    with pytest.raises(IntakeException, match="empty"):
        process_file_intake(mock_file, user_id=1)


def test_process_file_intake_oversized_rejected():
    """Verifies that files exceeding MAX_ANALYSIS_FILE_SIZE are rejected."""
    # Create mock stream that reports a large read
    class OversizedMockStorage:
        filename = "huge.bin"
        def __init__(self):
            self.bytes_read = 0
        def read(self, size: int = -1):
            if self.bytes_read > MAX_ANALYSIS_FILE_SIZE + 1024:
                return b""
            chunk = b"X" * (64 * 1024)
            self.bytes_read += len(chunk)
            return chunk

    with pytest.raises(IntakeException, match="exceeds the maximum permitted limit"):
        process_file_intake(OversizedMockStorage(), user_id=1)


# =========================================================================
# 8. HTTP Routes & Access Control
# =========================================================================

def test_unauthenticated_access_redirected(client):
    """Verifies that unauthenticated requests to /malware-analysis are redirected to login."""
    resp = client.get('/malware-analysis/')
    assert resp.status_code == 302
    assert '/login' in resp.headers['Location']

    resp2 = client.get('/malware-analysis/result/nonexistent')
    assert resp2.status_code == 302
    assert '/login' in resp2.headers['Location']


def test_authenticated_landing_page(authenticated_client):
    """Verifies that an authenticated user can load the Malware Analysis landing page."""
    resp = authenticated_client.get('/malware-analysis/')
    assert resp.status_code == 200
    assert b"Malware Analysis &amp; File Threat Intelligence" in resp.data or b"Malware Analysis & File Threat Intelligence" in resp.data
    assert b"Static Analysis Environment" in resp.data


def test_authenticated_upload_and_results(authenticated_client):
    """Verifies upload form submission, analysis execution, and dossier rendering."""
    zip_bytes = io.BytesIO()
    with zipfile.ZipFile(zip_bytes, 'w') as zf:
        zf.writestr("test.txt", "Sample payload content for verification.")

    data = {
        'sample_file': (io.BytesIO(zip_bytes.getvalue()), 'case_evidence.zip')
    }

    resp = authenticated_client.post(
        '/malware-analysis/upload',
        data=data,
        content_type='multipart/form-data',
        follow_redirects=True
    )

    assert resp.status_code == 200
    assert b"Forensic Dossier" in resp.data
    assert b"case_evidence.zip" in resp.data
    assert b"SHA-256" in resp.data
    assert b"Shannon Entropy" in resp.data

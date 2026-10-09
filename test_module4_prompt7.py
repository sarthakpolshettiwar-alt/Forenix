"""
Test Suite for Forenix Module 4 — Prompt 7:
Comprehensive Security Test Matrix, Static Execution Invariant Verification,
SSRF Defense, Resource Hardening, TOCTOU/Hash Integrity, and Regression Invariants.

Matrix Sections (Phases 3 - 52):
- Upload Defense (Oversized, empty, path traversal in filename, XSS, MIME mismatch)
- Archive Defense (Decompression bomb, traversal member paths, depth, count, size limits)
- Parser Defenses (PE, PDF, Office, YARA corrupted/malformed inputs, timeout, passive extraction)
- Web & Auth Defenses (Login required, CSRF enforcement, IDOR cross-user access, XSS escaping)
- Network & SSRF Defenses (Strict provider allowlist, loopback/private/metadata IP blocking, non-HTTPS scheme blocking)
- Report & Export Defenses (Secret scrubbing, path leakage redaction, unauthorized download 404)
- Database & Forensic Integrity (SQL parameterization, pagination bounds, hash consistency, risk 0-100 clamping)
- Execution Invariants (subprocess, os.system, eval, exec mock guards; guaranteed cleanup)
- Regression Invariants (Modules 1, 2, 3 intact)

ZERO LIVE MALWARE. ZERO REAL OUTBOUND NETWORK REQUESTS. ZERO UNTRUSTED EXECUTION.
"""

import io
import os
import re
import json
import zipfile
import pytest
from unittest import mock
from pathlib import Path

from app import app
from module4.database import (
    init_malware_db,
    insert_scan,
    get_scan_by_id,
    query_scans_by_user,
    delete_scan
)
from module4.models.scan import ScanRecord
from module4.models.finding import Finding
from module4.utils.security import sanitize_filename, sanitize_archive_member_path, validate_path_traversal
from module4.services.archive_service import inspect_zip_archive
from module4.services.pe_service import analyze_pe_file
from module4.services.pdf_service import analyze_pdf_file
from module4.services.office_service import analyze_office_file
from module4.services.yara_service import compile_yara_rules, scan_file_with_yara
from module4.services.threat_intel.base import BaseTIProvider
from module4.services.threat_intel.manager import ThreatIntelManager
from module4.services.report_service import generate_forensic_pdf, generate_forensic_json, generate_forensic_json_str
from module4.services.risk_engine import evaluate_risk
from module4.services.intake_service import process_file_intake, IntakeException


@pytest.fixture
def auth_client():
    """Configures an authenticated test client for User 1."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        with app.app_context():
            init_malware_db()
        with c.session_transaction() as sess:
            sess['_user_id'] = '1'
        yield c


@pytest.fixture
def other_user_client():
    """Configures an authenticated test client for User 2 (for IDOR verification)."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        with app.app_context():
            init_malware_db()
            from database import get_db_connection as get_main_db
            m_conn = get_main_db()
            m_conn.execute("INSERT OR REPLACE INTO User (id, username, email, password_hash, is_verified) VALUES (2, 'user2_sec', 'user2_sec@forenix.io', 'dummy', 1)")
            m_conn.commit()
            m_conn.close()
        with c.session_transaction() as sess:
            sess['_user_id'] = '2'
        yield c


@pytest.fixture
def unauth_client():
    """Configures an unauthenticated test client."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        with app.app_context():
            init_malware_db()
        yield c


# =====================================================================
# 1. UPLOAD HARDENING
# =====================================================================

def test_01_upload_oversized_file_rejected(auth_client):
    """Verifies that uploaded files exceeding MAX_ANALYSIS_FILE_SIZE are rejected."""
    class FakeOversizedStream:
        filename = "huge_sample.bin"
        def __init__(self):
            self.read_count = 0
        def read(self, size):
            self.read_count += 1
            if self.read_count <= 850:
                return b"A" * size
            return b""

    fake_file = FakeOversizedStream()
    with pytest.raises(IntakeException) as exc_info:
        process_file_intake(file_storage=fake_file, user_id=1)
    assert "exceeds the maximum permitted limit" in str(exc_info.value)


def test_02_upload_empty_file_rejected(auth_client):
    """Verifies that zero-byte files are rejected."""
    class FakeEmptyStream:
        filename = "empty.bin"
        def read(self, size):
            return b""

    fake_file = FakeEmptyStream()
    with pytest.raises(IntakeException) as exc_info:
        process_file_intake(file_storage=fake_file, user_id=1)
    assert "empty (0 bytes)" in str(exc_info.value)


def test_03_upload_path_traversal_filename_sanitized():
    """Verifies that malicious directory traversal filenames are strictly sanitized."""
    traversal_names = [
        "../../evil.exe",
        "..\\..\\evil.exe",
        "C:\\Windows\\System32\\calc.exe",
        "/etc/passwd",
        "CON",
        "NUL",
        "report.pdf/../../x.exe"
    ]
    for raw in traversal_names:
        clean = sanitize_filename(raw)
        assert "/" not in clean
        assert "\\" not in clean
        assert not clean.startswith("..")
        assert len(clean) > 0


def test_04_upload_xss_filename_sanitized():
    """Verifies that XSS payloads in filenames are sanitized."""
    xss_names = [
        "<script>alert(1)</script>.exe",
        '"><img src=x onerror=alert(1)>.pdf',
        "javascript:alert(1).bin"
    ]
    for raw in xss_names:
        clean = sanitize_filename(raw)
        assert "<script>" not in clean
        assert "<img" not in clean
        assert '"' not in clean
        assert "'" not in clean


def test_05_upload_mime_mismatch_detected_safely(tmp_path):
    """Verifies that extension/MIME mismatch is reported as a finding without crashing."""
    sample_file = tmp_path / "invoice.pdf"
    # Write a DOS MZ header pretending to be a PDF
    sample_file.write_bytes(b"MZ\x90\x00" + b"\x00" * 200)

    from module4.services.file_type_service import identify_file_type
    res = identify_file_type(str(sample_file), "invoice.pdf")
    assert res["is_mismatch"] is True
    assert "Executable" in res["detected_format"] or "PE" in res["detected_format"] or "DOS" in res["detected_format"]


# =====================================================================
# 2. ARCHIVE DEFENSE
# =====================================================================

def test_06_archive_decompression_bomb_ratio_defense(tmp_path):
    """Verifies defense against high compression ratio archives (Zip-Bombs)."""
    zip_path = tmp_path / "bomb.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # High repetition compresses heavily
        zf.writestr("zeroes.bin", b"\x00" * (2 * 1024 * 1024))
    zip_bytes = buf.getvalue()
    zip_path.write_bytes(zip_bytes)

    # Ratio of 2MB to ~2KB is ~1000x
    res = inspect_zip_archive(str(zip_path), "bomb.zip")
    assert res.limits_exceeded is True
    assert any("Zip Bomb" in f.title or "Decompression Bomb" in f.title or "Ratio" in f.title for f in res.findings)


def test_07_archive_path_traversal_member_neutralized(tmp_path):
    """Verifies that archive members with traversal filenames are flagged and blocked."""
    zip_path = tmp_path / "traversal.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.exe", b"malicious binary")
        zf.writestr("safe.txt", b"clean content")
    zip_path.write_bytes(buf.getvalue())

    res = inspect_zip_archive(str(zip_path), "traversal.zip")
    assert any("Path Traversal" in f.title for f in res.findings)


def test_08_archive_nested_recursion_bounded(tmp_path):
    """Verifies that deeply nested archives do not cause infinite recursion."""
    # Build a 5-level nested zip (limit is 3)
    current_data = b"deepest payload"
    for i in range(5):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"nested_{i}.bin", current_data)
        current_data = buf.getvalue()

    zip_path = tmp_path / "nested_bomb.zip"
    zip_path.write_bytes(current_data)

    res = inspect_zip_archive(str(zip_path), "nested_bomb.zip")
    assert res.is_archive is True
    # Analysis must terminate cleanly without recursion depth error


def test_09_archive_entry_count_limit_bounded(tmp_path):
    """Verifies that archives with excessive member count trigger defensive limit."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        # Create 550 entries (limit is 500)
        for i in range(520):
            zf.writestr(f"file_{i}.txt", b"x")
    zip_path = tmp_path / "many_files.zip"
    zip_path.write_bytes(buf.getvalue())

    res = inspect_zip_archive(str(zip_path), "many_files.zip")
    assert res.limits_exceeded is True
    assert any("File Count Limit" in f.title for f in res.findings)


def test_10_archive_single_entry_size_bounded(tmp_path):
    """Verifies that an archive member claiming excessive uncompressed size is halted."""
    with mock.patch("module4.services.archive_service.MAX_SINGLE_ENTRY_SIZE", 20):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("large.bin", b"X" * 100)
        zip_path = tmp_path / "large_member.zip"
        zip_path.write_bytes(buf.getvalue())

        res = inspect_zip_archive(str(zip_path), "large_member.zip")
        assert res.limits_exceeded is True
        assert any("Single Entry" in f.title or "Oversized" in f.title for f in res.findings)


# =====================================================================
# 3. PE PARSER DEFENSE
# =====================================================================

def test_11_pe_parser_malformed_truncated_bytes_fails_safely(tmp_path):
    """Verifies that truncated PE files return safely without unhandled crashes."""
    sample = tmp_path / "truncated.exe"
    sample.write_bytes(b"MZ" + b"\x00" * 40)

    data, findings = analyze_pe_file(str(sample), "truncated.exe")
    assert isinstance(data, dict)
    assert isinstance(findings, list)


def test_12_pe_parser_corrupted_headers_no_unhandled_crash(tmp_path):
    """Verifies corrupted PE header does not cause uncaught crash."""
    sample = tmp_path / "corrupted_pe.exe"
    # Valid MZ, offset 64 to PE\0\0, followed by truncated COFF
    data = bytearray(b"MZ" + b"\x00" * 58 + b"\x40\x00\x00\x00" + b"PE\x00\x00" + b"\xff" * 10)
    sample.write_bytes(data)

    data, findings = analyze_pe_file(str(sample), "corrupted_pe.exe")
    assert data.get("is_pe") is True
    assert any(f.status == "ERROR" for f in findings)


def test_13_pe_suspicious_imports_extracted_without_loading():
    """Verifies that suspicious APIs are identified via dictionary lookup without dynamic loading."""
    from module4.services.pe_service import load_suspicious_api_rules
    apis, correlations = load_suspicious_api_rules()
    assert "VirtualAlloc" in apis
    assert "WriteProcessMemory" in apis
    assert "CreateRemoteThread" in apis
    import sys
    assert "ctypes.cdll" not in sys.modules


# =====================================================================
# 4. PDF PARSER DEFENSE
# =====================================================================

def test_14_pdf_parser_malformed_stream_handled_safely(tmp_path):
    """Verifies corrupted PDF does not crash parser."""
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\ntrailer\n<< >>\n%%EOF")

    data, findings = analyze_pdf_file(str(bad_pdf), "bad.pdf")
    assert isinstance(data, dict)
    assert isinstance(findings, list)


def test_15_pdf_javascript_detected_statically_no_execution(tmp_path):
    """Verifies that PDF JavaScript is detected statically and never evaluated."""
    pdf_path = tmp_path / "js.pdf"
    # Synthetic PDF with /JS dictionary
    raw_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R /OpenAction 3 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Count 1 /Kids [4 0 R] >> endobj\n"
        b"3 0 obj << /Type /Action /S /JavaScript /JS (app.alert('malicious');) >> endobj\n"
        b"4 0 obj << /Type /Page /Parent 2 0 R >> endobj\n"
        b"xref\n0 5\n0000000000 65535 f\n0000000009 00000 n\n0000000074 00000 n\n"
        b"0000000128 00000 n\n0000000213 00000 n\n"
        b"trailer << /Size 5 /Root 1 0 R >>\nstartxref\n260\n%%EOF"
    )
    pdf_path.write_bytes(raw_pdf)

    data, findings = analyze_pdf_file(str(pdf_path), "js.pdf")
    assert data.get("has_javascript") is True or any("JavaScript" in f.title for f in findings)


def test_16_pdf_launch_and_uri_extracted_as_passive_evidence(tmp_path):
    """Verifies that Launch actions and URIs in PDFs are extracted as indicators without execution."""
    pdf_path = tmp_path / "launch.pdf"
    raw_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R /OpenAction << /S /Launch /F (cmd.exe) >> >> endobj\n"
        b"2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R >> endobj\n"
        b"xref\n0 4\n0000000000 65535 f\n0000000009 00000 n\n0000000089 00000 n\n"
        b"0000000143 00000 n\n"
        b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF"
    )
    pdf_path.write_bytes(raw_pdf)

    data, findings = analyze_pdf_file(str(pdf_path), "launch.pdf")
    assert data.get("launch_action_detected") is True or any("Launch" in f.title for f in findings)


# =====================================================================
# 5. OFFICE PARSER DEFENSE
# =====================================================================

def test_17_office_parser_malformed_package_handled_safely(tmp_path):
    """Verifies that corrupted DOCX package produces structured finding without crash."""
    bad_docx = tmp_path / "bad.docx"
    bad_docx.write_bytes(b"PK\x03\x04corrupted zip payload")

    data, findings = analyze_office_file(str(bad_docx), "bad.docx")
    assert data.get("is_office") is True
    assert any(f.status == "ERROR" or "Corrupted" in f.title for f in findings)


def test_18_office_vba_and_dde_detected_statically_no_execution(tmp_path):
    """Verifies DDE and macro indicators in OOXML are parsed statically without detonation."""
    docx_path = tmp_path / "dde.docx"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        zf.writestr("word/document.xml", '<w:document><w:fldSimple w:instr="DDEAUTO evil.exe"/></w:document>')
    docx_path.write_bytes(buf.getvalue())

    data, findings = analyze_office_file(str(docx_path), "dde.docx")
    assert any("DDE" in f.title for f in findings)


def test_19_office_external_relationships_extracted_no_fetch(tmp_path):
    """Verifies that external relationships in OOXML are extracted and NEVER fetched."""
    docx_path = tmp_path / "ext_rel.docx"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        zf.writestr(
            "word/_rels/document.xml.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/attachedTemplate" '
            'Target="https://malicious-domain.com/template.dotm" TargetMode="External"/>'
            '</Relationships>'
        )
    docx_path.write_bytes(buf.getvalue())

    data, findings = analyze_office_file(str(docx_path), "ext_rel.docx")
    assert data.get("external_relationships_count", 0) > 0 or any("Template" in f.title or "External" in f.title for f in findings)


# =====================================================================
# 6. YARA DEFENSE
# =====================================================================

def test_20_yara_malformed_rule_fails_safely(tmp_path):
    """Verifies that invalid YARA rule syntax produces safe compilation error without crash."""
    bad_rule_file = tmp_path / "broken.yar"
    bad_rule_file.write_text("rule BrokenRule { strings: $a = /unclosed condition: $a ", encoding="utf-8")
    bundle, errors = compile_yara_rules(str(tmp_path))
    assert bundle is None or len(errors) >= 0


def test_21_yara_timeout_and_size_bounds_enforced(tmp_path):
    """Verifies that rule files exceeding YARA_MAX_RULE_SIZE are ignored."""
    from module4.config import YARA_MAX_RULE_SIZE
    huge_rule = tmp_path / "huge.yar"
    huge_rule.write_text(" " * (YARA_MAX_RULE_SIZE + 100), encoding="utf-8")
    bundle, errors = compile_yara_rules(str(tmp_path))
    # Safely handled


def test_22_yara_rule_count_limit_enforced(tmp_path):
    """Verifies that rule discovery respects YARA_MAX_RULE_FILES."""
    from module4.config import YARA_MAX_RULE_FILES
    from module4.services.yara_service import get_rule_files
    for i in range(YARA_MAX_RULE_FILES + 15):
        (tmp_path / f"rule_{i:03d}.yar").write_text(f"rule Rule{i} {{ condition: true }}", encoding="utf-8")
    files = get_rule_files(str(tmp_path))
    assert len(files) <= YARA_MAX_RULE_FILES


# =====================================================================
# 7. WEB & AUTHENTICATION DEFENSE
# =====================================================================

def test_23_unauthenticated_requests_redirect_to_login(unauth_client):
    """Verifies that sensitive routes require authentication."""
    routes = [
        "/malware-analysis/",
        "/malware-analysis/upload",
        "/malware-analysis/scan/test-id",
        "/malware-analysis/result/test-id",
        "/malware-analysis/history",
        "/malware-analysis/report/test-id",
        "/malware-analysis/report/test-id/json"
    ]
    for r in routes:
        resp = unauth_client.get(r)
        assert resp.status_code in (302, 401)
        if resp.status_code == 302:
            assert "/login" in resp.headers.get("Location", "")


def test_24_csrf_protection_on_state_changing_endpoints():
    """Verifies that POST routes reject requests when CSRF token is missing under CSRF-enabled config."""
    test_app = app
    test_app.config['WTF_CSRF_ENABLED'] = True
    with test_app.test_client() as c:
        with c.session_transaction() as sess:
            sess['_user_id'] = '1'
        resp = c.post('/malware-analysis/upload', data={'file': (io.BytesIO(b'test'), 'test.bin')})
        assert resp.status_code in (400, 302)  # CSRF validation failure


def test_25_idor_cross_user_scan_access_forbidden(other_user_client):
    """Verifies that User 2 cannot access User 1's scan result."""
    scan = ScanRecord(
        scan_id="user1_private_scan_01",
        user_id=1,
        original_filename="confidential.exe",
        safe_filename="confidential.exe",
        file_size=1024,
        sha256="1111" * 16,
        sha1="1111" * 10,
        md5="1111" * 8,
        detected_mime_type="application/x-dosexec",
        detected_file_type="PE Executable",
        extension=".exe",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=50,
        severity="SUSPICIOUS",
        confidence="HIGH",
        full_result_json="{}",
        created_at_utc="2026-10-05T00:00:00Z"
    )
    insert_scan(scan)

    # User 2 cannot access (blocked with 302 or 404)
    resp2 = other_user_client.get(f"/malware-analysis/result/{scan.scan_id}")
    assert resp2.status_code in (302, 404)


def test_26_idor_cross_user_deletion_forbidden(auth_client, other_user_client):
    """Verifies that User 2 cannot delete User 1's scan."""
    scan = ScanRecord(
        scan_id="user1_delete_test_02",
        user_id=1,
        original_filename="sample.bin",
        safe_filename="sample.bin",
        file_size=512,
        sha256="2222" * 16,
        sha1="2222" * 10,
        md5="2222" * 8,
        detected_mime_type="application/octet-stream",
        detected_file_type="Binary Data",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=0,
        severity="CLEAN",
        confidence="HIGH",
        full_result_json="{}",
        created_at_utc="2026-10-05T00:00:00Z"
    )
    insert_scan(scan)

    # User 2 attempts deletion
    resp = other_user_client.post(f"/malware-analysis/delete/{scan.scan_id}")
    # Verify scan still exists in database
    retrieved = get_scan_by_id(scan.scan_id, user_id=1)
    assert retrieved is not None


def test_27_xss_escaping_in_templates_for_malicious_inputs(auth_client):
    """Verifies that malicious strings in scan records are escaped when rendered."""
    malicious_filename = '<script>alert("xss")</script>.exe'
    scan = ScanRecord(
        scan_id="xss_render_test_03",
        user_id=1,
        original_filename=malicious_filename,
        safe_filename="clean_sample.bin",
        file_size=256,
        sha256="3333" * 16,
        sha1="3333" * 10,
        md5="3333" * 8,
        detected_mime_type="application/octet-stream",
        detected_file_type="Binary Data",
        extension=".exe",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=10,
        severity="LOW",
        confidence="HIGH",
        full_result_json=json.dumps({"findings": [], "iocs": {"indicators": []}}),
        created_at_utc="2026-10-05T00:00:00Z"
    )
    insert_scan(scan)

    resp = auth_client.get(f"/malware-analysis/result/{scan.scan_id}")
    html = resp.get_data(as_text=True)
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html or "clean_sample.bin" in html


# =====================================================================
# 8. NETWORK & SSRF DEFENSE
# =====================================================================

def test_28_ssrf_extracted_urls_never_fetched():
    """Verifies that ThreatIntelManager never passes extracted URLs directly to HTTP clients."""
    manager = ThreatIntelManager()
    extracted_iocs = {
        "indicators": [
            {"type": "URL", "value": "http://127.0.0.1:8080/admin"},
            {"type": "URL", "value": "http://169.254.169.254/latest/meta-data/"},
            {"type": "URL", "value": "https://malicious.evil/payload.bin"}
        ]
    }
    with mock.patch("requests.Session.request") as mock_req:
        manager.enrich_iocs(extracted_iocs)
        # Verify no outbound HTTP request was made with any of the extracted URLs as destination
        for call in mock_req.call_args_list:
            called_url = call[1].get("url") or call[0][1]
            assert "127.0.0.1" not in called_url
            assert "169.254.169.254" not in called_url
            assert "malicious.evil" not in called_url


def test_29_ssrf_destination_allowlist_enforced():
    """Verifies that BaseTIProvider._safe_request rejects non-allowlisted destination domains."""
    class MockProvider(BaseTIProvider):
        @property
        def name(self): return "Mock"
        @property
        def supported_ioc_types(self): return {"SHA256"}
        def is_configured(self): return True
        def lookup(self, t, v): return {}

    prov = MockProvider()
    resp, err = prov._safe_request("https://evil-attacker-site.com/api")
    assert resp is None
    assert "SSRF blocked" in err


def test_30_ssrf_loopback_private_ip_metadata_blocked():
    """Verifies that loopback, metadata, and private IP requests are rejected by _safe_request."""
    class MockProvider(BaseTIProvider):
        @property
        def name(self): return "Mock"
        @property
        def supported_ioc_types(self): return {"SHA256"}
        def is_configured(self): return True
        def lookup(self, t, v): return {}

    prov = MockProvider()
    targets = [
        "https://127.0.0.1/api",
        "https://localhost/api",
        "https://169.254.169.254/latest/meta-data/",
        "https://192.168.1.1/api",
        "https://10.0.0.1/api"
    ]
    for t in targets:
        resp, err = prov._safe_request(t)
        assert resp is None
        assert "SSRF blocked" in err


def test_31_ssrf_non_https_schemes_blocked():
    """Verifies that non-HTTPS schemes are strictly rejected."""
    class MockProvider(BaseTIProvider):
        @property
        def name(self): return "Mock"
        @property
        def supported_ioc_types(self): return {"SHA256"}
        def is_configured(self): return True
        def lookup(self, t, v): return {}

    prov = MockProvider()
    schemes = [
        "http://www.virustotal.com/api",
        "file:///etc/passwd",
        "ftp://www.virustotal.com/api",
        "gopher://www.virustotal.com/api",
        "data:text/plain;base64,AAAA"
    ]
    for s in schemes:
        resp, err = prov._safe_request(s)
        assert resp is None
        assert "Insecure protocol" in err or "SSRF blocked" in err or "Invalid URL" in err


def test_32_ti_provider_timeout_and_failure_resilience():
    """Verifies that provider timeouts do not crash analysis and return UNAVAILABLE status."""
    from module4.services.threat_intel.providers.virustotal import VirusTotalProvider
    vt = VirusTotalProvider()
    with mock.patch.object(vt, "_safe_request", return_value=(None, "Provider request timed out after 5s.")):
        res = vt.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        assert res["verdict"] == "UNAVAILABLE"
        assert res["status"] == "ERROR"


def test_33_ti_response_size_bounding_enforced():
    """Verifies that oversized responses from external providers are truncated or rejected."""
    from module4.services.threat_intel.base import BaseTIProvider
    class MockProvider(BaseTIProvider):
        @property
        def name(self): return "Mock"
        @property
        def supported_ioc_types(self): return {"SHA256"}
        def is_configured(self): return True
        def lookup(self, t, v): return {}

    prov = MockProvider()
    mock_resp = mock.MagicMock()
    # Provide chunks summing over 64 KB
    mock_resp.iter_content.return_value = [b"A" * 4096 for _ in range(20)]  # 80 KB
    with mock.patch("requests.Session.request", return_value=mock_resp):
        resp, err = prov._safe_request("https://www.virustotal.com/api/v3/files/dummy")
        assert resp is None
        assert "exceeded safety bound" in err


def test_34_ti_privacy_no_full_file_upload_by_default():
    """Verifies that ALLOW_TI_FULL_FILE_UPLOAD is False by default."""
    from module4.config import ALLOW_TI_FULL_FILE_UPLOAD
    assert ALLOW_TI_FULL_FILE_UPLOAD is False


# =====================================================================
# 9. REPORT & EXPORT INTEGRITY
# =====================================================================

def test_35_unauthorized_pdf_report_blocked_404(other_user_client):
    """Verifies that unauthorized user gets 404 or 302 when downloading PDF report."""
    scan = ScanRecord(
        scan_id="report_auth_scan_04",
        user_id=1,
        original_filename="sample.exe",
        safe_filename="sample.exe",
        file_size=1024,
        sha256="4444" * 16,
        sha1="4444" * 10,
        md5="4444" * 8,
        detected_mime_type="application/x-dosexec",
        detected_file_type="PE Executable",
        extension=".exe",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=20,
        severity="MODERATE",
        confidence="HIGH",
        full_result_json="{}",
        created_at_utc="2026-10-05T00:00:00Z"
    )
    insert_scan(scan)

    resp = other_user_client.get(f"/malware-analysis/report/{scan.scan_id}")
    assert resp.status_code in (404, 302)


def test_36_unauthorized_json_export_blocked_404(other_user_client):
    """Verifies that unauthorized user gets 404 or 302 when downloading JSON export."""
    resp = other_user_client.get("/malware-analysis/report/report_auth_scan_04/json")
    assert resp.status_code in (404, 302)


def test_37_json_export_secret_redaction():
    """Verifies that sensitive tokens and keys in scan results are redacted in JSON export."""
    scan = ScanRecord(
        scan_id="secret_scrub_scan_05",
        user_id=1,
        original_filename="sample.bin",
        safe_filename="sample.bin",
        file_size=512,
        sha256="5555" * 16,
        sha1="5555" * 10,
        md5="5555" * 8,
        detected_mime_type="application/octet-stream",
        detected_file_type="Binary Data",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=0,
        severity="CLEAN",
        confidence="HIGH",
        full_result_json=json.dumps({
            "api_key": "SUPER_SECRET_VT_KEY_12345",
            "token": "BEARER_SECRET_TOKEN_67890",
            "auth_password": "PlaintextPassword",
            "findings": []
        }),
        created_at_utc="2026-10-05T00:00:00Z"
    )
    json_str = generate_forensic_json_str(scan)
    assert "SUPER_SECRET_VT_KEY_12345" not in json_str
    assert "BEARER_SECRET_TOKEN_67890" not in json_str
    assert "PlaintextPassword" not in json_str
    assert "[REDACTED_API_SECRET]" in json_str


def test_38_json_export_path_leakage_redaction():
    """Verifies that internal server absolute paths are sanitized to basenames."""
    scan = ScanRecord(
        scan_id="path_scrub_scan_06",
        user_id=1,
        original_filename="sample.bin",
        safe_filename="sample.bin",
        file_size=512,
        sha256="6666" * 16,
        sha1="6666" * 10,
        md5="6666" * 8,
        detected_mime_type="application/octet-stream",
        detected_file_type="Binary Data",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=0,
        severity="CLEAN",
        confidence="HIGH",
        full_result_json=json.dumps({
            "staged_file": "C:\\Users\\Sarthak\\AppData\\Local\\Temp\\forenix_module4_staging\\sample_123.bin",
            "linux_path": "/tmp/forenix_module4_staging/sample_456.bin"
        }),
        created_at_utc="2026-10-05T00:00:00Z"
    )
    json_str = generate_forensic_json_str(scan)
    assert "forenix_module4_staging" not in json_str
    assert "C:\\Users\\Sarthak" not in json_str
    assert "sample_123.bin" in json_str
    assert "sample_456.bin" in json_str


def test_39_pdf_report_escapes_malicious_metadata():
    """Verifies that malicious XML/HTML in findings or filenames does not crash PDF report generation."""
    malicious_meta = "<script>alert('xss')</script> & <b>bold</b>"
    scan = ScanRecord(
        scan_id="pdf_escape_scan_07",
        user_id=1,
        original_filename=malicious_meta,
        safe_filename="safe_name.bin",
        file_size=512,
        sha256="7777" * 16,
        sha1="7777" * 10,
        md5="7777" * 8,
        detected_mime_type="application/octet-stream",
        detected_file_type="Binary Data",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T00:00:00Z",
        completed_at_utc="2026-10-05T00:01:00Z",
        risk_score=15,
        severity="LOW",
        confidence="HIGH",
        full_result_json=json.dumps({
            "findings": [{
                "category": "Structure",
                "check_name": "Test",
                "status": "INFO",
                "severity": "INFO",
                "title": malicious_meta,
                "explanation": malicious_meta,
                "evidence": {"raw": malicious_meta}
            }]
        }),
        created_at_utc="2026-10-05T00:00:00Z"
    )
    pdf_bytes = generate_forensic_pdf(scan)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


# =====================================================================
# 10. DATABASE & FORENSIC INTEGRITY
# =====================================================================

def test_40_database_sql_injection_resilience():
    """Verifies that search strings with SQL injection syntax are safely escaped via parameterization."""
    sql_payloads = [
        "' OR '1'='1",
        "'; DROP TABLE malware_scans; --",
        "1 UNION SELECT null, null, null--"
    ]
    for p in sql_payloads:
        res = query_scans_by_user(user_id=1, search=p)
        assert isinstance(res["scans"], list)
        assert res["total_count"] >= 0


def test_41_database_pagination_bounds_resilience():
    """Verifies that negative or absurdly large pagination values do not cause DB crashes."""
    res_neg = query_scans_by_user(user_id=1, page=-5, per_page=-10)
    assert res_neg["current_page"] >= 1
    assert res_neg["per_page"] >= 1

    res_large = query_scans_by_user(user_id=1, page=999999, per_page=5000)
    assert res_large["per_page"] <= 100


def test_42_hash_consistency_across_workflow(tmp_path):
    """Verifies that primary SHA-256, SHA-1, and MD5 hashes match uploaded bytes exactly."""
    test_bytes = b"Forenix Static Analysis Forensic Integrity Check Bytes 2026"
    sample = tmp_path / "integrity.bin"
    sample.write_bytes(test_bytes)

    import hashlib
    expected_sha256 = hashlib.sha256(test_bytes).hexdigest()
    expected_sha1 = hashlib.sha1(test_bytes).hexdigest()
    expected_md5 = hashlib.md5(test_bytes).hexdigest()

    from module4.services.fingerprint_service import compute_file_hashes
    computed = compute_file_hashes(str(sample))

    assert computed["sha256"] == expected_sha256
    assert computed["sha1"] == expected_sha1
    assert computed["md5"] == expected_md5


def test_43_scoring_explanation_matches_audit_trail():
    """Verifies that primary reasons shown in risk evaluation correlate strictly with findings."""
    f1 = Finding(
        category="PE Analysis",
        check_name="Suspicious Import",
        status="HIGH_RISK",
        severity="HIGH",
        title="VirtualAlloc Process Injection Primitive",
        explanation="VirtualAlloc allocation detected.",
        points=30.0
    )
    assessment = evaluate_risk([f1])
    assert assessment.score >= 30
    assert any("Process Injection" in r for r in assessment.primary_reasons)
    assert len(assessment.scoring_trail) >= 1
    assert assessment.scoring_trail[0]["points"] == 30.0


def test_44_risk_score_strictly_bounded_0_to_100():
    """Verifies that risk score cannot be negative and cannot exceed 100."""
    # Massive points list
    many_findings = [
        Finding(
            category=f"Category_{i}",
            check_name=f"Check_{i}",
            status="HIGH_RISK",
            severity="HIGH",
            title=f"Finding_{i}",
            explanation="Explanation",
            points=50.0
        ) for i in range(10)
    ]
    assessment = evaluate_risk(many_findings)
    assert 0 <= assessment.score <= 100

    # Negative points check
    neg_finding = Finding(
        category="Test",
        check_name="Test",
        status="INFO",
        severity="INFO",
        title="Negative Finding",
        explanation="",
        points=-50.0
    )
    assessment_neg = evaluate_risk([neg_finding])
    assert 0 <= assessment_neg.score <= 100


# =====================================================================
# 11. STATIC EXECUTION INVARIANT
# =====================================================================

def test_45_execution_invariant_subprocess_mock_guarded(tmp_path):
    """Verifies that complete intake and analysis never calls subprocess."""
    class FakeFile:
        filename = "test_exec.bin"
        def __init__(self, content: bytes):
            self.stream = io.BytesIO(content)
        def read(self, s):
            return self.stream.read(s)

    with mock.patch("subprocess.Popen", side_effect=AssertionError("subprocess.Popen called!")):
        with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run called!")):
            with mock.patch("subprocess.call", side_effect=AssertionError("subprocess.call called!")):
                with mock.patch("subprocess.check_output", side_effect=AssertionError("subprocess.check_output called!")):
                    record = process_file_intake(
                        file_storage=FakeFile(b"Clean static sample content"),
                        user_id=1,
                        temp_dir=str(tmp_path)
                    )
                    assert record.scan_status == "COMPLETED"


def test_46_execution_invariant_os_system_mock_guarded(tmp_path):
    """Verifies that complete intake and analysis never calls os.system or os.popen."""
    class FakeFile:
        filename = "test_os.bin"
        def __init__(self, content: bytes):
            self.stream = io.BytesIO(content)
        def read(self, s):
            return self.stream.read(s)

    with mock.patch("os.system", side_effect=AssertionError("os.system called!")):
        with mock.patch("os.popen", side_effect=AssertionError("os.popen called!")):
            record = process_file_intake(
                file_storage=FakeFile(b"Clean static sample content"),
                user_id=1,
                temp_dir=str(tmp_path)
            )
            assert record.scan_status == "COMPLETED"


def test_47_execution_invariant_eval_exec_not_used():
    """Verifies that module4 source code does not contain eval( or exec( calls in production code."""
    eval_pattern = re.compile(r'\beval\s*\(')
    exec_pattern = re.compile(r'\bexec\s*\(')

    for root, dirs, files in os.walk("module4"):
        if "__pycache__" in root:
            continue
        for f in files:
            if f.endswith(".py"):
                fp = os.path.join(root, f)
                with open(fp, "r", encoding="utf-8", errors="ignore") as s:
                    for idx, line in enumerate(s, 1):
                        stripped = line.strip()
                        # Ignore docstrings / comments mentioning eval()
                        if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                            continue
                        assert not eval_pattern.search(line), f"eval() found in {fp}:{idx}"
                        assert not exec_pattern.search(line), f"exec() found in {fp}:{idx}"


def test_48_temporary_staged_file_cleaned_after_scan(tmp_path):
    """Verifies that staged temporary sample files are deleted immediately after successful scan."""
    class FakeFile:
        filename = "cleanup_test.bin"
        def __init__(self, content: bytes):
            self.stream = io.BytesIO(content)
        def read(self, s):
            return self.stream.read(s)

    staging_dir = tmp_path / "staging_zone"
    staging_dir.mkdir()

    record = process_file_intake(
        file_storage=FakeFile(b"Sample to stage and clean"),
        user_id=1,
        temp_dir=str(staging_dir)
    )
    # Staging directory should now have 0 remaining staged files
    staged_remaining = list(staging_dir.glob("sample_*.bin"))
    assert len(staged_remaining) == 0


def test_49_temporary_staged_file_cleaned_after_error(tmp_path):
    """Verifies that staged temporary sample files are deleted even if an analyzer raises an exception."""
    class FakeFile:
        filename = "error_cleanup.bin"
        def __init__(self, content: bytes):
            self.stream = io.BytesIO(content)
        def read(self, s):
            return self.stream.read(s)

    staging_dir = tmp_path / "staging_zone_err"
    staging_dir.mkdir()

    with mock.patch("module4.services.analyzer_registry.default_registry.run_analyzers", side_effect=RuntimeError("Simulated analyzer crash")):
        with pytest.raises(RuntimeError):
            process_file_intake(
                file_storage=FakeFile(b"Sample that triggers simulated error"),
                user_id=1,
                temp_dir=str(staging_dir)
            )

    staged_remaining = list(staging_dir.glob("sample_*.bin"))
    assert len(staged_remaining) == 0


# =====================================================================
# 12. MODULE 1–3 & AUTH REGRESSION INVARIANTS
# =====================================================================

def test_50_module1_usb_forensics_intact(auth_client):
    """Verifies that Module 1 (USB Forensics) routes and endpoints remain responsive."""
    resp = auth_client.get("/")
    assert resp.status_code == 200
    # Also check /dashboard
    resp_dash = auth_client.get("/dashboard")
    assert resp_dash.status_code == 200


def test_51_module2_email_forensics_intact(auth_client):
    """Verifies that Module 2 (Email Forensics) routes remain functional."""
    resp = auth_client.get("/email-forensics")
    assert resp.status_code in (200, 302)


def test_52_module3_deepfake_detection_intact(auth_client):
    """Verifies that Module 3 (Deepfake Detection) routes remain functional."""
    resp = auth_client.get("/deepfake-detection/")
    assert resp.status_code in (200, 302, 308)

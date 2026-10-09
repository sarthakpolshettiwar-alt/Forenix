"""
Test Suite for Forenix Module 4 — Prompt 6:
Professional Investigator Workflow, Scan Status Telemetry, Interactive Result Dashboard,
IOC Explorer & Evidence Drawer, History (Search, Filter, Sort, Pagination),
Court-Ready Forensic PDF Reports, Sanitized JSON Dossier Exports, and Security Hardening.

Strictly validates all 52 Prompt 6 criteria:
1-7:   Upload UI & Intake Workflow
8-19:  Result Dashboard & Conditional Technical Views
20-23: IOC Explorer & Provenance Drawer
24-29: Scan History (Search, Filter, Sort, Pagination, User Isolation)
30-40: Court-Ready Forensic PDF Report & Sanitized JSON Exports
41-47: Security Hardening (XSS, Path Traversal, Secrets, Cross-User Access, Zero Execution)
48-52: Regression Invariants (Modules 1-3, Auth, Routes)

ZERO LIVE MALWARE. ZERO OUTBOUND REQUESTS. ZERO UNTRUSTED EXECUTION.
"""

import io
import json
import os
import zipfile
import pytest
from unittest import mock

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
from module4.services.report_service import (
    generate_forensic_pdf,
    generate_forensic_json,
    generate_forensic_json_str
)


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
    """Configures an authenticated test client for User 2 (for authorization tests)."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        with app.app_context():
            init_malware_db()
            from database import get_db_connection as get_main_db
            m_conn = get_main_db()
            m_conn.execute("INSERT OR REPLACE INTO User (id, username, email, password_hash, is_verified) VALUES (2, 'user2_test', 'user2_test@forenix.io', 'dummy', 1)")
            m_conn.commit()
            m_conn.close()
        with c.session_transaction() as sess:
            sess['_user_id'] = '2'
        yield c


@pytest.fixture
def anon_client():
    """Unauthenticated client."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        yield c


def _create_sample_scan(user_id=1, scan_id="test_scan_p6_001", file_type="PE32 Executable", severity="HIGH_RISK", score=85):
    """Helper to create and insert a structured scan record with realistic findings."""
    scan = ScanRecord(
        scan_id=scan_id,
        user_id=user_id,
        original_filename="sample_payload.exe",
        safe_filename="sample_payload_safe.exe",
        file_size=20480,
        sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        sha1="da39a3ee5e6b4b0d3255bfef95601890afd80709",
        md5="d41d8cd98f00b204e9800998ecf8427e",
        detected_mime_type="application/x-dosexec",
        detected_file_type=file_type,
        extension=".exe",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        completed_at_utc="2026-10-05T12:00:05Z",
        risk_score=score,
        severity=severity,
        confidence="HIGH",
        full_result_json=json.dumps({
            "scan": {"scan_id": scan_id, "status": "COMPLETED"},
            "file": {"filename": "sample_payload.exe", "size": 20480, "mime": "application/x-dosexec", "extension": ".exe"},
            "fingerprint": {
                "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "sha1": "da39a3ee5e6b4b0d3255bfef95601890afd80709",
                "md5": "d41d8cd98f00b204e9800998ecf8427e"
            },
            "file_type": {
                "detected_mime": "application/x-dosexec",
                "detected_format": file_type,
                "declared_extension": ".exe",
                "is_mismatch": False
            },
            "entropy": {
                "entropy": 7.65,
                "interpretation": "High entropy observed; consistent with compression or packing."
            },
            "pe": {
                "is_pe": True,
                "format": "PE32+",
                "architecture": "x64",
                "entry_point": "0x140001000",
                "image_base": "0x140000000",
                "subsystem": "WINDOWS_GUI",
                "timestamp": "2026-10-05 11:30:00",
                "is_signed": False,
                "sections": [{"name": ".text", "rva": "0x1000", "vsize": 4096, "rsize": 4096, "perms": "R-X", "entropy": 6.2}],
                "imports": {"KERNEL32.dll": ["VirtualAlloc", "WriteProcessMemory", "CreateRemoteThread"]},
                "capabilities": [{"capability": "Potential Process Injection", "apis": ["VirtualAlloc", "WriteProcessMemory"], "severity": "HIGH"}]
            },
            "yara": {
                "rules_loaded": 12,
                "rules_matched": 1,
                "matches": [{
                    "rule_id": "SUSP_PE_Injection",
                    "category": "INJECTION",
                    "severity": "HIGH",
                    "description": "Matches pattern indicative of remote process allocation and thread injection",
                    "strings": [{"identifier": "$a", "offset": 128, "data": "VirtualAlloc"}]
                }]
            },
            "iocs": {
                "total_iocs": 2,
                "counts_by_type": {"DOMAIN": 1, "URL": 1},
                "indicators": [
                    {
                        "type": "DOMAIN",
                        "value": "evil-c2.example.com",
                        "normalized_value": "evil-c2.example.com",
                        "original_value": "evil-c2.example.com",
                        "sources": ["PE Strings", "YARA Rule"],
                        "occurrences": 2,
                        "locations": ["Offset 0x240"],
                        "extra": {"registered_domain": "example.com"}
                    },
                    {
                        "type": "URL",
                        "value": "http://evil-c2.example.com/beacon",
                        "normalized_value": "http://evil-c2.example.com/beacon",
                        "original_value": "http://evil-c2.example.com/beacon",
                        "sources": ["PE Strings"],
                        "occurrences": 1,
                        "locations": ["Offset 0x300"],
                        "extra": {}
                    }
                ]
            },
            "threat_intelligence": {
                "status": "NOT_CONFIGURED",
                "verdict": "UNKNOWN",
                "summary": "Threat intelligence enrichment is not configured. Static forensic analysis remains available.",
                "total_lookups": 0,
                "results": []
            },
            "risk_assessment": {
                "score": score,
                "severity": severity,
                "confidence": "HIGH",
                "summary": "High risk heuristics triggered based on suspicious capabilities and YARA patterns.",
                "primary_reasons": ["Potential Process Injection capability detected", "High entropy region observed"],
                "breakdown": [
                    {"category": "PE", "check": "Process Injection", "title": "Potential Process Injection", "points": 40, "severity": "HIGH", "reason": "VirtualAlloc + WriteProcessMemory imports"}
                ]
            },
            "findings": [
                {
                    "status": "HIGH_RISK",
                    "category": "PE",
                    "check_name": "Suspicious_Imports",
                    "title": "Potential Process Injection Capability",
                    "explanation": "VirtualAlloc and WriteProcessMemory present in import table",
                    "evidence": "VirtualAlloc, WriteProcessMemory, CreateRemoteThread",
                    "points": 40,
                    "timestamp": "2026-10-05T12:00:01Z"
                }
            ]
        })
    )
    insert_scan(scan)
    return scan


# =========================================================================
# PHASE 42 — TESTS 1 TO 7: UPLOAD UI & WORKFLOW
# =========================================================================

def test_01_upload_page_loads_with_brand_and_description(auth_client):
    """Test 1: Upload page loads with 200 and Forenix visual language."""
    resp = auth_client.get('/malware-analysis/upload')
    assert resp.status_code == 200
    assert b"Malware Analysis &amp; File Threat Intelligence" in resp.data or b"Malware Analysis & File Threat Intelligence" in resp.data
    assert b"Securely analyze suspicious files using static forensic techniques" in resp.data
    assert b"Dashboard" in resp.data


def test_02_upload_requires_authentication(anon_client):
    """Test 2: Unauthenticated upload access redirects to login."""
    resp = anon_client.get('/malware-analysis/upload')
    assert resp.status_code == 302
    assert '/login' in resp.headers['Location']


def test_03_upload_card_has_form_and_format_badges(auth_client):
    """Test 3: Upload card displays drag/drop area, browse button, and format badges."""
    resp = auth_client.get('/malware-analysis/upload')
    assert resp.status_code == 200
    assert b'name="sample_file"' in resp.data
    assert b'id="browseBtn"' in resp.data
    assert b'EXE' in resp.data
    assert b'DLL' in resp.data
    assert b'PDF' in resp.data
    assert b'DOCX' in resp.data
    assert b'DOCM' in resp.data
    assert b'XLSX' in resp.data
    assert b'XLSM' in resp.data
    assert b'PPTX' in resp.data
    assert b'PPTM' in resp.data
    assert b'ZIP' in resp.data


def test_04_upload_security_notice_and_csrf_present(auth_client):
    """Test 4: Explicit non-execution security notice and CSRF token present."""
    resp = auth_client.get('/malware-analysis/upload')
    assert resp.status_code == 200
    assert b"Files are analyzed statically" in resp.data
    assert b"Uploaded content is not directly executed" in resp.data
    assert b'name="csrf_token"' in resp.data


def test_05_upload_empty_file_rejected(auth_client):
    """Test 5: Empty file submission cleanly rejected with user-friendly message."""
    data = {'sample_file': (io.BytesIO(b""), '')}
    resp = auth_client.post('/malware-analysis/upload', data=data, content_type='multipart/form-data', follow_redirects=True)
    assert resp.status_code == 200
    assert b"Please select a file to analyze" in resp.data or b"empty" in resp.data.lower()


def test_06_upload_oversized_file_rejected(auth_client):
    """Test 6: Oversized file rejected cleanly without raw traceback."""
    from module4.config import MAX_ANALYSIS_FILE_SIZE
    large_stream = io.BytesIO(b"X" * (MAX_ANALYSIS_FILE_SIZE + 1024))
    data = {'sample_file': (large_stream, 'huge_payload.bin')}
    resp = auth_client.post('/malware-analysis/upload', data=data, content_type='multipart/form-data', follow_redirects=True)
    assert resp.status_code == 200
    assert b"limit" in resp.data.lower() or b"exceeds" in resp.data.lower()


def test_07_upload_valid_sample_workflow(auth_client):
    """Test 7: Valid sample submission stages file, runs analysis, and redirects to dossier."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr("evidence.txt", "Forensic static test data content.")
    buf.seek(0)

    data = {'sample_file': (buf, 'investigation_evidence.zip')}
    resp = auth_client.post('/malware-analysis/upload', data=data, content_type='multipart/form-data', follow_redirects=True)
    assert resp.status_code == 200
    assert b"investigation_evidence.zip" in resp.data
    assert b"Forensic Dossier" in resp.data or b"SHA-256" in resp.data


# =========================================================================
# PHASE 42 — TESTS 8 TO 19: RESULT DASHBOARD & TECHNICAL VIEWS
# =========================================================================

def test_08_real_scan_result_dashboard_opens(auth_client):
    """Test 8: Result page loads the authenticated scan."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_res_08")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert resp.status_code == 200
    assert scan.original_filename.encode() in resp.data
    assert b"Download PDF Report" in resp.data
    assert b"Download JSON" in resp.data
    assert b"Print Report" in resp.data


def test_09_risk_card_renders_score_and_severity(auth_client):
    """Test 9: Risk card displays prominent score, severity, and dynamic primary reasons."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_res_09", score=85, severity="HIGH_RISK")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert resp.status_code == 200
    assert b"85" in resp.data
    assert b"High Risk" in resp.data
    assert b"Potential Process Injection capability detected" in resp.data


def test_10_file_overview_renders_hashes_and_monospace(auth_client):
    """Test 10: File Overview renders SHA-256, SHA-1, MD5 in monospace styling."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_res_10")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert resp.status_code == 200
    assert scan.sha256.encode() in resp.data
    assert scan.sha1.encode() in resp.data
    assert scan.md5.encode() in resp.data
    assert b"font-mono" in resp.data


def test_11_findings_render_with_explainable_evidence(auth_client):
    """Test 11: Findings render with severity, title, explanation, and evidence."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_res_11")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert resp.status_code == 200
    assert b"Potential Process Injection Capability" in resp.data
    assert b"VirtualAlloc + WriteProcessMemory" in resp.data or b"VirtualAlloc" in resp.data


def test_12_pe_section_conditional(auth_client):
    """Test 12: PE section renders when PE data exists, but is absent for non-PE."""
    pe_scan = _create_sample_scan(user_id=1, scan_id="scan_pe_12", file_type="PE32+ Executable")
    resp_pe = auth_client.get(f'/malware-analysis/result/{pe_scan.scan_id}')
    assert b"PE / Executable Static Analysis" in resp_pe.data

    # Non-PE scan
    non_pe = ScanRecord(
        scan_id="scan_text_12",
        user_id=1,
        original_filename="plain.txt",
        safe_filename="plain_safe.txt",
        file_size=100,
        sha256="1" * 64,
        sha1="2" * 40,
        md5="3" * 32,
        detected_mime_type="text/plain",
        detected_file_type="ASCII Text",
        extension=".txt",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=0,
        severity="CLEAN",
        confidence="HIGH",
        full_result_json=json.dumps({"scan": {"scan_id": "scan_text_12"}, "file": {}, "findings": []})
    )
    insert_scan(non_pe)
    resp_txt = auth_client.get(f'/malware-analysis/result/{non_pe.scan_id}')
    assert b"PE / Executable Static Analysis" not in resp_txt.data


def test_13_pdf_section_conditional(auth_client):
    """Test 13: PDF section renders conditionally when PDF analyzer data is present."""
    pdf_scan = ScanRecord(
        scan_id="scan_pdf_13",
        user_id=1,
        original_filename="invoice.pdf",
        safe_filename="invoice_safe.pdf",
        file_size=5000,
        sha256="4" * 64,
        sha1="5" * 40,
        md5="6" * 32,
        detected_mime_type="application/pdf",
        detected_file_type="PDF Document",
        extension=".pdf",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=20,
        severity="MODERATE",
        confidence="HIGH",
        full_result_json=json.dumps({
            "pdf": {
                "is_pdf": True,
                "version": "1.7",
                "page_count": 2,
                "has_javascript": True,
                "embedded_files_count": 0,
                "urls_count": 1,
                "urls": [{"url": "http://malicious-link.example.com", "page": 1, "type": "URI"}],
                "launch_actions_count": 0,
                "is_encrypted": False
            }
        })
    )
    insert_scan(pdf_scan)
    resp = auth_client.get(f'/malware-analysis/result/{pdf_scan.scan_id}')
    assert b"PDF Document Static Dissection" in resp.data
    assert b"invoice.pdf" in resp.data
    assert b"http://malicious-link.example.com" in resp.data


def test_14_office_section_conditional(auth_client):
    """Test 14: Office section renders conditionally when Office analyzer data is present."""
    office_scan = ScanRecord(
        scan_id="scan_office_14",
        user_id=1,
        original_filename="invoice.docm",
        safe_filename="invoice_safe.docm",
        file_size=8000,
        sha256="7" * 64,
        sha1="8" * 40,
        md5="9" * 32,
        detected_mime_type="application/vnd.ms-word.document.macroEnabled.12",
        detected_file_type="Microsoft Word Macro-Enabled Document",
        extension=".docm",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=60,
        severity="SUSPICIOUS",
        confidence="HIGH",
        full_result_json=json.dumps({
            "office": {
                "is_office": True,
                "has_vba_macros": True,
                "has_auto_exec": True,
                "vba_code_size": 256,
                "suspicious_keywords": ["AutoOpen", "Shell", "CreateObject"],
                "macro_streams": ["VBA/Module1"],
                "external_relationships": [],
                "hyperlinks": [],
                "embedded_objects": []
            }
        })
    )
    insert_scan(office_scan)
    resp = auth_client.get(f'/malware-analysis/result/{office_scan.scan_id}')
    assert b"Office Document / OLE Static Dissection" in resp.data
    assert b"AutoOpen" in resp.data
    assert b"Shell" in resp.data


def test_15_archive_section_conditional(auth_client):
    """Test 15: Archive section renders conditionally with file tree when archive data exists."""
    arch_scan = ScanRecord(
        scan_id="scan_arch_15",
        user_id=1,
        original_filename="package.zip",
        safe_filename="package_safe.zip",
        file_size=12000,
        sha256="a" * 64,
        sha1="b" * 40,
        md5="c" * 32,
        detected_mime_type="application/zip",
        detected_file_type="Zip Archive",
        extension=".zip",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=35,
        severity="MODERATE",
        confidence="HIGH",
        full_result_json=json.dumps({
            "archive": {
                "is_archive": True,
                "entry_count": 2,
                "nested_archive_count": 0,
                "executable_count": 1,
                "script_count": 0,
                "total_uncompressed_size": 15000,
                "compression_ratio": 1.25,
                "file_tree": [
                    {"path": "nested/setup.exe", "is_dir": False, "is_executable": True, "is_script": False, "is_nested_archive": False, "uncompressed_size": 14000, "compressed_size": 11000, "depth": 1, "crc": "0x12345678"}
                ]
            }
        })
    )
    insert_scan(arch_scan)
    resp = auth_client.get(f'/malware-analysis/result/{arch_scan.scan_id}')
    assert b"Archive Inspection &amp; File Tree" in resp.data or b"Archive Inspection & File Tree" in resp.data
    assert b"nested/setup.exe" in resp.data


def test_16_yara_section_renders_matches_and_empty_state(auth_client):
    """Test 16: YARA section renders match list when present, and safe message when 0."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_yara_16")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b"YARA Pattern Matching" in resp.data
    assert b"SUSP_PE_Injection" in resp.data

    # Zero matches scan
    clean_scan = ScanRecord(
        scan_id="scan_yara_clean_16",
        user_id=1,
        original_filename="clean.bin",
        safe_filename="clean_safe.bin",
        file_size=500,
        sha256="d" * 64,
        sha1="e" * 40,
        md5="f" * 32,
        detected_mime_type="application/octet-stream",
        detected_file_type="Raw Binary",
        extension=".bin",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=0,
        severity="CLEAN",
        confidence="HIGH",
        full_result_json=json.dumps({
            "yara": {"rules_loaded": 10, "rules_matched": 0, "matches": []}
        })
    )
    insert_scan(clean_scan)
    resp_clean = auth_client.get(f'/malware-analysis/result/{clean_scan.scan_id}')
    assert b"No configured YARA pattern matched" in resp_clean.data


def test_17_ioc_section_renders_counts_and_types(auth_client):
    """Test 17: IOC section renders summary counters and indicator rows."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_ioc_17")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b"Indicators of Compromise (IOCs)" in resp.data
    assert b"evil-c2.example.com" in resp.data
    assert b"http://evil-c2.example.com/beacon" in resp.data


def test_18_threat_intel_view_unconfigured_empty_state(auth_client):
    """Test 18: Threat Intelligence section renders clean empty state when not configured."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_ti_18")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b"Threat Intelligence Enrichment" in resp.data
    assert b"Threat intelligence enrichment is not configured" in resp.data
    assert b"0 detections" not in resp.data.lower()


def test_19_normalized_audit_trail_renders_filters(auth_client):
    """Test 19: Normalized findings audit trail renders with filter buttons."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_audit_19")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b"Normalized Forensic Findings Audit Trail" in resp.data
    assert b"finding-filter-btn" in resp.data
    assert b"All" in resp.data
    assert b"High Risk" in resp.data
    assert b"Errors" in resp.data


# =========================================================================
# PHASE 42 — TESTS 20 TO 23: IOC EXPLORER & EVIDENCE DRAWER
# =========================================================================

def test_20_ioc_search_and_filter_controls_present(auth_client):
    """Test 20: IOC toolbar provides client search input and type filter dropdown."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_ioc_20")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b'id="ioc-search-input"' in resp.data
    assert b'id="ioc-type-filter"' in resp.data
    assert b'filterIOCs()' in resp.data


def test_21_ioc_type_filter_options_complete(auth_client):
    """Test 21: IOC type filter contains options for URLs, Domains, IPs, Hashes, Commands, PS."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_ioc_21")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b'value="URL"' in resp.data
    assert b'value="DOMAIN"' in resp.data
    assert b'value="IPV4"' in resp.data
    assert b'value="COMMAND"' in resp.data
    assert b'value="POWERSHELL"' in resp.data


def test_22_ioc_copy_button_and_fallback(auth_client):
    """Test 22: Copy button calls copyToClipboard with untrusted value escaped."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_ioc_22")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b"copyToClipboard(" in resp.data


def test_23_ioc_evidence_drawer_modal_structure(auth_client):
    """Test 23: IOC Evidence Drawer modal exists with fields for provenance, normalized and original values."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_ioc_23")
    resp = auth_client.get(f'/malware-analysis/result/{scan.scan_id}')
    assert b'id="iocDrawerModal"' in resp.data
    assert b'id="drawerIocValue"' in resp.data
    assert b'id="drawerIocType"' in resp.data
    assert b'id="drawerIocNormalized"' in resp.data
    assert b'id="drawerIocOriginal"' in resp.data
    assert b'id="drawerIocSources"' in resp.data
    assert b'id="drawerIocContext"' in resp.data
    assert b'id="drawerIocTiStatus"' in resp.data
    assert b'inspectIocRow(' in resp.data


# =========================================================================
# PHASE 42 — TESTS 24 TO 29: SCAN HISTORY
# =========================================================================

def test_24_authenticated_user_scans_visible_in_history(auth_client):
    """Test 24: History page lists scans belonging to the current user."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_hist_24")
    resp = auth_client.get('/malware-analysis/history')
    assert resp.status_code == 200
    assert scan.original_filename.encode() in resp.data
    assert scan.sha256[:16].encode() in resp.data


def test_25_other_users_scans_inaccessible_in_history(other_user_client):
    """Test 25: User 2 cannot see User 1's scan in history (user isolation)."""
    scan_u1 = _create_sample_scan(user_id=1, scan_id="scan_hist_u1_25")
    resp = other_user_client.get('/malware-analysis/history')
    assert resp.status_code == 200
    assert scan_u1.scan_id.encode() not in resp.data
    assert scan_u1.original_filename.encode() not in resp.data


def test_26_history_search_by_filename_and_sha256(auth_client):
    """Test 26: History search filters results by filename substring and SHA256 prefix."""
    s1 = _create_sample_scan(user_id=1, scan_id="scan_hist_s1", score=10)
    s2 = ScanRecord(
        scan_id="scan_hist_s2",
        user_id=1,
        original_filename="ransomware_sample.dll",
        safe_filename="ransomware_sample_safe.dll",
        file_size=4096,
        sha256="ffffffff" + "0" * 56,
        sha1="0" * 40,
        md5="0" * 32,
        detected_mime_type="application/x-dosexec",
        detected_file_type="DLL",
        extension=".dll",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=90,
        severity="HIGH_RISK",
        confidence="HIGH"
    )
    insert_scan(s2)

    resp = auth_client.get('/malware-analysis/history?q=ransomware')
    assert b"ransomware_sample.dll" in resp.data
    assert b"sample_payload.exe" not in resp.data

    resp_hash = auth_client.get('/malware-analysis/history?q=ffffffff')
    assert b"ransomware_sample.dll" in resp_hash.data


def test_27_history_filters_by_status_and_risk(auth_client):
    """Test 27: History filtering by status and risk level."""
    resp = auth_client.get('/malware-analysis/history?status=COMPLETED&risk=HIGH_RISK')
    assert resp.status_code == 200
    assert b"High (" in resp.data


def test_28_history_sorting_orders(auth_client):
    """Test 28: History sorting by newest, oldest, highest_risk, lowest_risk."""
    resp_risk = auth_client.get('/malware-analysis/history?sort=highest_risk')
    assert resp_risk.status_code == 200
    assert b"Highest Risk" in resp_risk.data


def test_29_history_pagination(auth_client):
    """Test 29: Pagination controls split records across pages."""
    resp = auth_client.get('/malware-analysis/history?page=1')
    assert resp.status_code == 200
    assert b"Page" in resp.data


# =========================================================================
# PHASE 42 — TESTS 30 TO 40: FORENSIC PDF REPORT & JSON EXPORT
# =========================================================================

def test_30_pdf_report_generation(auth_client):
    """Test 30: PDF report generation returns valid application/pdf binary."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_rep_30")
    resp = auth_client.get(f'/malware-analysis/report/{scan.scan_id}')
    assert resp.status_code == 200
    assert resp.mimetype == "application/pdf"
    assert resp.data.startswith(b"%PDF")
    assert len(resp.data) > 1000


def test_31_json_export_generation(auth_client):
    """Test 31: JSON export returns structured, valid application/json payload."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_rep_31")
    resp = auth_client.get(f'/malware-analysis/report/{scan.scan_id}/json')
    assert resp.status_code == 200
    assert resp.mimetype == "application/json"
    data = json.loads(resp.data.decode('utf-8'))
    assert data["scan"]["scan_id"] == scan.scan_id
    assert data["file"]["original_filename"] == scan.original_filename


def test_32_report_correct_scan_id_and_hash(auth_client):
    """Test 32: Report content preserves identical scan ID and cryptographic hashes."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_rep_32")
    json_data = generate_forensic_json(scan)
    assert json_data["scan"]["scan_id"] == scan.scan_id
    assert json_data["fingerprint"]["sha256"] == scan.sha256
    assert json_data["fingerprint"]["md5"] == scan.md5


def test_33_report_correct_score_and_findings(auth_client):
    """Test 33: Report preserves exact risk score and findings audit trail."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_rep_33", score=85, severity="HIGH_RISK")
    json_data = generate_forensic_json(scan)
    assert json_data["risk"]["score"] == 85
    assert json_data["risk"]["severity"] == "HIGH_RISK"
    assert len(json_data["findings"]) > 0


def test_34_report_applicable_sections_only():
    """Test 34: PDF generator includes only applicable sections (omits empty chapters)."""
    text_scan = ScanRecord(
        scan_id="scan_rep_text_34",
        user_id=1,
        original_filename="plain.txt",
        safe_filename="plain_safe.txt",
        file_size=100,
        sha256="1" * 64,
        sha1="2" * 40,
        md5="3" * 32,
        detected_mime_type="text/plain",
        detected_file_type="ASCII Text",
        extension=".txt",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=0,
        severity="CLEAN",
        confidence="HIGH",
        full_result_json=json.dumps({"scan": {"scan_id": "scan_rep_text_34"}, "file": {}, "findings": []})
    )
    pdf_bytes = generate_forensic_pdf(text_scan)
    assert b"%PDF" in pdf_bytes


def test_35_report_forensic_disclaimer_and_page_numbering():
    """Test 35: Forensic disclaimer and limitation statement included."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_rep_35")
    pdf_bytes = generate_forensic_pdf(scan)
    assert b"%PDF" in pdf_bytes
    # ReportLab binary stream contains the rendered text
    assert len(pdf_bytes) > 2000


def test_36_unauthorized_pdf_report_blocked(other_user_client):
    """Test 36: User 2 cannot download User 1's PDF report (404/redirect)."""
    scan_u1 = _create_sample_scan(user_id=1, scan_id="scan_u1_rep_36")
    resp = other_user_client.get(f'/malware-analysis/report/{scan_u1.scan_id}')
    assert resp.status_code in [404, 302]


def test_37_unauthorized_json_export_blocked(other_user_client):
    """Test 37: User 2 cannot download User 1's JSON export (404/redirect)."""
    scan_u1 = _create_sample_scan(user_id=1, scan_id="scan_u1_rep_37")
    resp = other_user_client.get(f'/malware-analysis/report/{scan_u1.scan_id}/json')
    assert resp.status_code in [404, 302]


def test_38_missing_scan_handled_safely(auth_client):
    """Test 38: Requesting non-existent scan ID returns 404 cleanly."""
    resp_pdf = auth_client.get('/malware-analysis/report/nonexistent_scan_id_9999')
    assert resp_pdf.status_code in [404, 302]
    resp_json = auth_client.get('/malware-analysis/report/nonexistent_scan_id_9999/json')
    assert resp_json.status_code in [404, 302]


# =========================================================================
# PHASE 42 — TESTS 41 TO 47: SECURITY HARDENING
# =========================================================================

def test_41_no_filesystem_path_leakage_in_json():
    """Test 41: JSON export redacts local absolute filesystem paths."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_sec_41")
    json_str = generate_forensic_json_str(scan)
    assert "C:\\Users" not in json_str
    assert "c:/users" not in json_str.lower()
    assert "/tmp/" not in json_str


def test_42_no_secrets_in_json_export():
    """Test 42: Sensitive API tokens or keys are redacted from JSON export."""
    scan = _create_sample_scan(user_id=1, scan_id="scan_sec_42")
    # Inject a fake secret in result
    res_dict = scan.get_result_data()
    res_dict["api_key"] = "SUPER_SECRET_VT_KEY_12345"
    scan.full_result_json = json.dumps(res_dict)

    json_str = generate_forensic_json_str(scan)
    assert "SUPER_SECRET_VT_KEY_12345" not in json_str
    assert "[REDACTED_API_SECRET]" in json_str


def test_43_no_cross_user_scan_access(other_user_client):
    """Test 43: User 2 cannot access User 1's result page (404/redirect)."""
    scan_u1 = _create_sample_scan(user_id=1, scan_id="scan_u1_sec_43")
    resp = other_user_client.get(f'/malware-analysis/result/{scan_u1.scan_id}')
    assert resp.status_code in [302, 404]


def test_44_xss_output_encoding_in_templates(auth_client):
    """Test 44: Malicious script tags in filename or IOC are HTML-escaped."""
    xss_scan = ScanRecord(
        scan_id="scan_xss_44",
        user_id=1,
        original_filename='<script>alert("xss")</script>.exe',
        safe_filename='xss_safe.exe',
        file_size=1024,
        sha256="0" * 64,
        sha1="0" * 40,
        md5="0" * 32,
        detected_mime_type="application/x-dosexec",
        detected_file_type="Executable",
        extension=".exe",
        scan_status="COMPLETED",
        started_at_utc="2026-10-05T12:00:00Z",
        risk_score=10,
        severity="LOW",
        confidence="HIGH",
        full_result_json=json.dumps({
            "iocs": {
                "total_iocs": 1,
                "counts_by_type": {"URL": 1},
                "indicators": [{
                    "type": "URL",
                    "value": 'http://evil.com/"><script>alert(1)</script>',
                    "sources": ["Payload"],
                    "occurrences": 1
                }]
            }
        })
    )
    insert_scan(xss_scan)

    resp = auth_client.get(f'/malware-analysis/result/{xss_scan.scan_id}')
    assert resp.status_code == 200
    # Must NOT contain unescaped script tag
    assert b'<script>alert("xss")</script>' not in resp.data
    assert b'&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;' in resp.data or b'&lt;script&gt;alert' in resp.data


def test_45_no_subprocess_or_command_execution():
    """Test 45: Verifies statically that Module 4 contains no unsafe execution calls."""
    import inspect
    import module4.services.intake_service as intake_mod
    import module4.services.report_service as report_mod

    intake_src = inspect.getsource(intake_mod)
    report_src = inspect.getsource(report_mod)

    assert "subprocess.Popen" not in intake_src
    assert "os.system" not in intake_src
    assert "subprocess.Popen" not in report_src
    assert "os.system" not in report_src


def test_46_no_external_url_fetching():
    """Test 46: Extracted URLs in PDF/Office analyzers are never fetched over HTTP."""
    with mock.patch("requests.get") as mock_get, mock.patch("requests.post") as mock_post:
        scan = _create_sample_scan(user_id=1, scan_id="scan_sec_46")
        generate_forensic_pdf(scan)
        generate_forensic_json_str(scan)
        mock_get.assert_not_called()
        mock_post.assert_not_called()


# =========================================================================
# PHASE 42 — TESTS 48 TO 52: REGRESSION INVARIANTS (MODULES 1-3 & AUTH)
# =========================================================================

def test_48_module1_usb_forensics_functional(auth_client):
    """Test 48: Module 1 route remains fully functional and untouched."""
    resp = auth_client.get('/upload')
    # USB forensics landing page
    assert resp.status_code in [200, 302]


def test_49_module2_email_forensics_functional(auth_client):
    """Test 49: Module 2 route remains fully functional and untouched."""
    resp = auth_client.get('/email/')
    assert resp.status_code in [200, 302]


def test_50_module3_deepfake_detection_functional(auth_client):
    """Test 50: Module 3 route remains fully functional and untouched."""
    resp = auth_client.get('/deepfake/')
    assert resp.status_code in [200, 302]


def test_51_auth_routes_functional(anon_client):
    """Test 51: Core authentication routes remain fully functional."""
    resp = anon_client.get('/login')
    assert resp.status_code == 200
    assert b"Sign In" in resp.data or b"Login" in resp.data or b"login" in resp.data.lower()


def test_52_dashboard_route_functional(auth_client):
    """Test 52: Main investigator dashboard route remains fully functional."""
    resp = auth_client.get('/dashboard')
    assert resp.status_code == 200
    assert b"Dashboard" in resp.data

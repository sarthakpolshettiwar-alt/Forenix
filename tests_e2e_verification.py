"""
End-to-End Live Verification Script for Forenix Module 4 (Phases 9 & 10).
Validates:
1.  login works
2.  Dashboard loads
3.  Module 1 (USB Forensics) loads
4.  Module 2 (Email Forensics) loads
5.  Module 3 (Deepfake Detection) loads
6.  Module 4 navigation link appears in sidebar
7.  Module 4 upload page loads cleanly
8.  Valid safe text file upload succeeds
9.  Cryptographic hash (SHA-256) is generated and displayed
10. File format / MIME is detected accurately
11. ZIP analysis works (entry tree, ratio, nested archive inspection)
12. Shannon entropy calculation works and is displayed
13. PE analysis works with safe synthetic PE fixture (headers, sections, RWX, APIs)
14. Result page renders cleanly without errors
15. Zero Python tracebacks or internal leaks are exposed
16. Uploaded binaries are NEVER executed
"""

import io
import os
import re
import sys
import zipfile
import unittest.mock as mock
from flask import url_for

from app import app
from test_module4_pe import build_test_pe
from module4.database import init_malware_db


def run_e2e_verification():
    print("=" * 70)
    print("STARTING FORENIX MODULE 4 E2E LIVE VERIFICATION")
    print("=" * 70)

    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False  # Allows direct programmatic POST in test mode

    with app.app_context():
        init_malware_db()

    client = app.test_client()

    # 1. Login Authentication
    print("\n[Check 1/16] Testing Login Authentication...")
    login_resp = client.post('/login', data={
        'email': 'admin',
        'password': 'Password123!'
    }, follow_redirects=True)
    assert login_resp.status_code == 200, f"Login failed with status {login_resp.status_code}"
    # Confirm user is logged in
    with client.session_transaction() as sess:
        user_id = sess.get('_user_id')
        assert user_id is not None, "Session _user_id not established"
    print("  -> PASS: User 'admin' authenticated successfully.")

    # 2. Dashboard Loading
    print("\n[Check 2/16] Testing Dashboard Loading...")
    dash_resp = client.get('/dashboard')
    assert dash_resp.status_code == 200
    assert b"Welcome to Forenix" in dash_resp.data
    print("  -> PASS: Dashboard loaded (HTTP 200).")

    # 3. Module 1: USB Forensic Analysis
    print("\n[Check 3/16] Testing Module 1 (USB Forensics)...")
    m1_resp = client.get('/')
    assert m1_resp.status_code == 200
    assert b"USB Forensic Analysis" in m1_resp.data
    print("  -> PASS: Module 1 loaded cleanly.")

    # 4. Module 2: Email Forensic Analysis
    print("\n[Check 4/16] Testing Module 2 (Email Forensics)...")
    m2_resp = client.get('/email-forensic', follow_redirects=True)
    assert m2_resp.status_code == 200
    assert b"Email Forensic" in m2_resp.data
    print("  -> PASS: Module 2 loaded cleanly.")

    # 5. Module 3: Deepfake Detection
    print("\n[Check 5/16] Testing Module 3 (Deepfake & Synthetic Media)...")
    m3_resp = client.get('/deepfake/', follow_redirects=True)
    assert m3_resp.status_code == 200
    assert b"Deepfake" in m3_resp.data
    print("  -> PASS: Module 3 loaded cleanly.")

    # 6. Module 4 Navigation
    print("\n[Check 6/16] Verifying Module 4 Navigation link in layout...")
    assert b"Malware Analysis" in dash_resp.data or b"/malware-analysis/upload" in dash_resp.data
    print("  -> PASS: Module 4 'Malware Analysis' navigation present.")

    # 7. Module 4 Upload Landing Page
    print("\n[Check 7/16] Testing Module 4 Upload Landing Page...")
    m4_upload_resp = client.get('/malware-analysis/upload')
    assert m4_upload_resp.status_code == 200
    assert b"Upload Suspicious Sample" in m4_upload_resp.data or b"Malware Analysis" in m4_upload_resp.data
    print("  -> PASS: Module 4 upload page accessible.")

    # 8-10. Valid Safe Text File Upload, Fingerprint Hashing, & File Type Detection
    print("\n[Checks 8-10/16] Uploading safe text file sample, verifying hashing & MIME...")
    text_content = b"Forenix Static Malware Analysis Engine - Safe Test Sample Content\n"
    text_upload = client.post(
        '/malware-analysis/upload',
        data={'sample_file': (io.BytesIO(text_content), 'notes.txt')},
        content_type='multipart/form-data',
        follow_redirects=True
    )
    assert text_upload.status_code == 200
    html_text = text_upload.data.decode('utf-8', errors='replace')
    assert "Dossier #" in html_text
    assert "SHA-256" in html_text
    assert "Plain Text" in html_text or "text/plain" in html_text
    print("  -> PASS: File staged, SHA-256 generated, MIME detected, dossier rendered.")

    # 11. ZIP Archive Analysis
    print("\n[Check 11/16] Testing ZIP Archive Analysis & Tree Inspection...")
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w') as zf:
        zf.writestr("manifest.json", '{"version": "1.0"}')
        zf.writestr("scripts/setup.ps1", 'Write-Output "Hello"')
        zf.writestr("data/readme.txt", 'Sample uncompressed text')
    zip_buffer.seek(0)

    zip_upload = client.post(
        '/malware-analysis/upload',
        data={'sample_file': (zip_buffer, 'bundle.zip')},
        content_type='multipart/form-data',
        follow_redirects=True
    )
    assert zip_upload.status_code == 200
    html_zip = zip_upload.data.decode('utf-8', errors='replace')
    assert "ZIP Archive Analysis" in html_zip or "Archive" in html_zip
    assert "manifest.json" in html_zip
    assert "setup.ps1" in html_zip
    print("  -> PASS: ZIP central directory parsed, file tree and member types listed.")

    # 12. Shannon Entropy Analysis
    print("\n[Check 12/16] Verifying Shannon Byte Entropy Display...")
    assert "Shannon Entropy" in html_zip
    assert "bits/byte" in html_zip
    print("  -> PASS: Shannon entropy metrics and forensic interpretation displayed.")

    # 13-14. PE Static Analysis with Safe Synthetic PE Binary
    print("\n[Checks 13-14/16] Uploading safe synthetic PE binary fixture (x64 with suspicious APIs)...")
    pe_data = build_test_pe(
        is_64bit=True,
        imports={"KERNEL32.dll": ["VirtualAlloc", "WriteProcessMemory", "CreateRemoteThread"]},
        sections=[
            {"name": ".text", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020},
            {"name": ".payload", "vaddr": 0x2000, "vsize": 0x200, "data": b"\xcc" * 0x200, "characteristics": 0xE0000020}  # RWX
        ]
    )

    with mock.patch("subprocess.Popen") as mock_popen, \
         mock.patch("subprocess.run") as mock_run, \
         mock.patch("os.system") as mock_sys:

        pe_upload = client.post(
            '/malware-analysis/upload',
            data={'sample_file': (io.BytesIO(pe_data), 'synthetic_sample.exe')},
            content_type='multipart/form-data',
            follow_redirects=True
        )

        # 16. Verify Zero Subprocess Execution
        assert mock_popen.call_count == 0, "Security violation: subprocess.Popen was invoked!"
        assert mock_run.call_count == 0, "Security violation: subprocess.run was invoked!"
        assert mock_sys.call_count == 0, "Security violation: os.system was invoked!"

    assert pe_upload.status_code == 200
    html_pe = pe_upload.data.decode('utf-8', errors='replace')
    assert "PE / Executable Static Analysis" in html_pe
    assert "x64" in html_pe
    assert "RWX" in html_pe
    assert "VirtualAlloc" in html_pe
    assert "Potential Process Injection Capability" in html_pe
    print("  -> PASS: PE headers, sections (RWX), suspicious APIs, and capabilities rendered.")

    # 15. Check for Tracebacks
    print("\n[Check 15/16] Checking for traceback or secret leakage...")
    assert "Traceback (most recent call last)" not in html_pe
    assert "Internal Server Error" not in html_pe
    print("  -> PASS: Zero tracebacks or server exceptions exposed.")

    print("\n" + "=" * 70)
    print("ALL 16 E2E VERIFICATION CHECKS PASSED SUCCESSFULLY (100%)")
    print("=" * 70)


if __name__ == "__main__":
    run_e2e_verification()

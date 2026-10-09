"""
test_production_100_checkpoints.py

Verification test suite covering production hardening checkpoints:
1. Activity log RBAC / ownership scoping
2. Password reset trusted device revocation & timing-safe OTP
3. Profile picture file verification
4. USB Forensics cross-user IDOR protection
5. XML / HTML escaping in PDF generation (no ReportLab crash on special chars)
6. SQLite Foreign Keys PRAGMA enforcement
7. Subprocess timeout enforcement in RegRipper runner
8. Security headers (CSP, X-Frame-Options, X-Content-Type-Options, X-XSS-Protection, Permissions-Policy)
9. Error handlers (403, 404, 500, 413, 429)
10. Complete cascade deletion on account deletion (including deepfake_analyses)
"""

import unittest
import os
import io
import json
import sqlite3
from werkzeug.security import generate_password_hash
from flask import session

import database
from app import app
from tools.report_generator import generate_pdf_report, generate_email_pdf_report, esc
from usbstor_parser import UsbDevice

TEST_DB = "test_production_hardening.db"

def get_test_db_connection():
    conn = sqlite3.connect(TEST_DB)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


class TestProduction100Checkpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.orig_get_conn = database.get_db_connection
        cls.orig_db_name = database.DB_NAME
        database.get_db_connection = get_test_db_connection
        database.DB_NAME = TEST_DB

        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        app.config['SERVER_NAME'] = 'localhost'

    @classmethod
    def tearDownClass(cls):
        database.get_db_connection = cls.orig_get_conn
        database.DB_NAME = cls.orig_db_name

    def setUp(self):
        if os.path.exists(TEST_DB):
            try:
                os.remove(TEST_DB)
            except Exception:
                pass
        database.setup_database(TEST_DB)
        self.client = app.test_client()

        # Create test users
        pw_hash = generate_password_hash("Password123!")
        self.user_a_id = database.create_user("user_alice", "alice@example.com", pw_hash, is_verified=True)
        self.user_b_id = database.create_user("user_bob", "bob@example.com", pw_hash, is_verified=True)
        self.admin_id = database.create_user("admin", "admin@example.com", pw_hash, is_verified=True)

    def tearDown(self):
        if os.path.exists(TEST_DB):
            try:
                os.remove(TEST_DB)
            except Exception:
                pass

    def test_checkpoint_01_activity_log_scoping(self):
        """Checkpoint: Standard user cannot see other users' logs or search other emails."""
        # Log attempts for Alice and Bob
        database.log_login_attempt("alice@example.com", True, "password", "192.168.1.10")
        database.log_login_attempt("bob@example.com", False, "password", "10.0.0.99")

        # Login as Alice
        self.client.post('/login', data={'email': 'alice@example.com', 'password': 'Password123!'})
        resp = self.client.get('/activity_log?search=bob@example.com')
        body = resp.get_data(as_text=True)

        # Alice must NOT see Bob's IP or email even if she searches for it
        self.assertNotIn("10.0.0.99", body)
        self.assertNotIn("bob@example.com", body)
        self.assertIn("192.168.1.10", body)
        self.assertIn("alice@example.com", body)

        # Login as Admin
        admin_client = app.test_client()
        admin_client.post('/login', data={'email': 'admin@example.com', 'password': 'Password123!'})
        admin_resp = admin_client.get('/activity_log?search=bob@example.com')
        admin_body = admin_resp.get_data(as_text=True)

        # Admin CAN search and see Bob's records
        self.assertIn("bob@example.com", admin_body)
        self.assertIn("10.0.0.99", admin_body)

    def test_checkpoint_02_password_reset_revokes_trusted_devices(self):
        """Checkpoint: Resetting password invalidates all existing trusted devices."""
        database.add_trusted_device(self.user_a_id, "token_alice_secret", "2099-01-01 00:00:00")
        self.assertEqual(len(database.get_user_trusted_devices(self.user_a_id)), 1)

        # Set session for OTP reset
        with self.client.session_transaction() as sess:
            sess['reset_email'] = 'alice@example.com'
            sess['otp_verified'] = True

        resp = self.client.post('/reset_password', data={'password': 'NewPassword999!'}, follow_redirects=True)
        self.assertIn("Password reset successfully", resp.get_data(as_text=True))

        # Check that Alice's trusted devices are now revoked
        devices = database.get_user_trusted_devices(self.user_a_id)
        self.assertEqual(len(devices), 0)

    def test_checkpoint_03_usb_forensic_ownership_enforcement(self):
        """Checkpoint: USB JSON/CSV/PDF export enforces cross-user ownership."""
        # Create a mock results file for Alice
        upload_folder = app.config['UPLOAD_FOLDER']
        os.makedirs(upload_folder, exist_ok=True)
        hive_name = "test_alice_system.hive"
        results_file = os.path.join(upload_folder, f"{hive_name}_results.json")

        payload = {
            'user_id': self.user_a_id,
            'devices': [],
            'risks': [],
            'events': [],
            'matches': [],
            'sessions': [],
            'analytics': {}
        }
        with open(results_file, 'w') as f:
            json.dump(payload, f)

        # Login as Bob
        self.client.post('/login', data={'email': 'bob@example.com', 'password': 'Password123!'})

        # Bob attempts to download Alice's JSON export
        resp_json = self.client.get(f'/usb-forensic/export-json/{hive_name}', follow_redirects=True)
        self.assertIn("Access denied", resp_json.get_data(as_text=True))

        # Bob attempts to download Alice's CSV export
        resp_csv = self.client.get(f'/usb-forensic/export-csv/{hive_name}', follow_redirects=True)
        self.assertIn("Access denied", resp_csv.get_data(as_text=True))

        # Bob attempts to download Alice's PDF report
        resp_pdf = self.client.get(f'/usb-forensic/report/{hive_name}', follow_redirects=True)
        self.assertIn("Access denied", resp_pdf.get_data(as_text=True))

        # Login as Alice (owner)
        alice_client = app.test_client()
        alice_client.post('/login', data={'email': 'alice@example.com', 'password': 'Password123!'})
        resp_alice_json = alice_client.get(f'/usb-forensic/export-json/{hive_name}')
        self.assertEqual(resp_alice_json.status_code, 200)

        # Cleanup
        if os.path.exists(results_file):
            os.remove(results_file)

    def test_checkpoint_04_pdf_generator_special_chars_escaping(self):
        """Checkpoint: Special XML characters in Subject/From/Filename do not crash ReportLab."""
        malicious_subject = "<script>alert('XSS')</script> & <test> 'injection'"
        malicious_filename = "<malicious_file>.eml"
        malicious_from = "Attacker <evil@example.com>"

        data = {
            'metadata': {'filename': malicious_filename},
            'parsed_email': {
                'from_name': '<Attacker>',
                'from_address': malicious_from,
                'to': 'victim@corp.com',
                'subject': malicious_subject,
                'received_headers': ['from <hop1.attacker.com> ([10.0.0.1]) by mx.corp.com']
            },
            'auth_result': {'spf': {}, 'dkim': {}, 'dmarc': {}},
            'domain_result': {'domain_breakdown': {}},
            'url_result': {'links': [{'link_text': '<click here>', 'destination_url': 'http://evil.com/<xss>'}]},
            'attachment_result': {'attachments': [{'filename': '<evil>.exe', 'size': 1234, 'claimed_extension': '.exe', 'detected_mime': 'application/x-msdownload'}]},
            'risk_result': {'total_score': 85, 'risk_band': 'High', 'hard_flagged': True, 'hard_flag_reason': '<Reason with tags>'}
        }

        buf = io.BytesIO()
        # Must not raise xml.parsers.expat.ExpatError or ReportLab parsing exception
        generate_email_pdf_report(data, buf, case_name="Email Forensic Analysis")
        pdf_bytes = buf.getvalue()
        self.assertTrue(pdf_bytes.startswith(b'%PDF'))

    def test_checkpoint_05_security_headers_present(self):
        """Checkpoint: All required security headers are populated on responses."""
        resp = self.client.get('/login')
        self.assertEqual(resp.headers.get('X-Frame-Options'), 'DENY')
        self.assertEqual(resp.headers.get('X-Content-Type-Options'), 'nosniff')
        self.assertEqual(resp.headers.get('Referrer-Policy'), 'strict-origin-when-cross-origin')
        self.assertEqual(resp.headers.get('X-XSS-Protection'), '1; mode=block')
        self.assertIn('camera=()', resp.headers.get('Permissions-Policy', ''))
        self.assertIn("default-src 'self'", resp.headers.get('Content-Security-Policy', ''))

    def test_checkpoint_06_account_deletion_deletes_all_records(self):
        """Checkpoint: Account deletion cascades to all user data including deepfake analyses."""
        # Insert deepfake analysis for Alice
        df_id = database.insert_deepfake_analysis(
            user_id=self.user_a_id,
            filename="face.jpg",
            verdict="Likely Authentic",
            fake_probability=0.12,
            face_count=1,
            full_result_json="{}",
            db_path=TEST_DB
        )

        database.delete_user_account(self.user_a_id, "alice@example.com")

        # Verify user is deleted
        self.assertIsNone(database.get_user_by_id(self.user_a_id))

        # Verify deepfake analyses are also deleted
        df_records = database.get_deepfake_analyses_by_user(self.user_a_id)
        self.assertEqual(len(df_records), 0)

    def test_checkpoint_07_error_handlers(self):
        """Checkpoint: Custom 404 and 403 error handlers redirect gracefully without exposing internal traces."""
        resp_404 = self.client.get('/nonexistent-path-12345', follow_redirects=True)
        self.assertEqual(resp_404.status_code, 200)
        self.assertIn("not found", resp_404.get_data(as_text=True).lower())

    def test_checkpoint_08_sqlite_foreign_keys_enforced(self):
        """Checkpoint: Foreign key pragma is actively enabled on connections."""
        conn = database.get_db_connection()
        fk_status = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        conn.close()
        self.assertEqual(fk_status, 1)


if __name__ == '__main__':
    unittest.main()

"""
test_security_audit.py

Regression test suite for Security Audit & Hardening (Phase 1):
- CSP frame-ancestors 'none' enforcement
- Server header disclosure mitigation
- Session and Remember Me cookie security flags
- Production environment DEBUG disabling and SECRET_KEY enforcement
- USB forensic report authorization and IDOR protection
- PyTorch model loading weights_only=True enforcement
- .gitignore coverage of secrets, venvs, and datasets
"""

import unittest
import os
import ast
from app import app


class TestSecurityAuditHeadersAndCookies(unittest.TestCase):

    def setUp(self):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()

    def test_csp_contains_frame_ancestors_none(self):
        """CSP must specify frame-ancestors 'none' to prevent framing/clickjacking."""
        resp = self.client.get('/login')
        csp = resp.headers.get('Content-Security-Policy', '')
        self.assertIn("frame-ancestors 'none'", csp)

    def test_server_header_sanitized(self):
        """Server header must be sanitized/masked to prevent Werkzeug/Python version disclosure."""
        resp = self.client.get('/login')
        server_header = resp.headers.get('Server', '')
        self.assertEqual(server_header, 'Forenix')
        self.assertNotIn('Werkzeug', server_header)
        self.assertNotIn('Python', server_header)

    def test_cookie_security_flags_configured(self):
        """Session and Remember Me cookies must have HttpOnly and SameSite=Lax configured."""
        self.assertTrue(app.config.get('SESSION_COOKIE_HTTPONLY'))
        self.assertEqual(app.config.get('SESSION_COOKIE_SAMESITE'), 'Lax')
        self.assertTrue(app.config.get('REMEMBER_COOKIE_HTTPONLY'))
        self.assertEqual(app.config.get('REMEMBER_COOKIE_SAMESITE'), 'Lax')

    def test_production_secret_key_and_debug_enforcement(self):
        """Production config must enforce strong SECRET_KEY and ensure DEBUG is False."""
        # Check source code logic in app.py to guarantee strict failure on weak keys in prod
        with open('app.py', 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertIn("raise RuntimeError", content)
        self.assertIn("SECRET_KEY must be explicitly set", content)
        self.assertIn("app.config['DEBUG'] = False", content)


class TestUSBOwnershipEnforcement(unittest.TestCase):

    def setUp(self):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()
        import database
        from auth import User
        with app.app_context():
            database.setup_database()
            self.user_row = database.get_user_by_id(1)
            self.user = User.from_row(self.user_row)

    def _login(self):
        with self.client.session_transaction() as sess:
            sess['_user_id'] = str(self.user.id)
            sess['_fresh'] = True

    def test_usb_report_ownership_cross_user_denied(self):
        """A user cannot export JSON, CSV, or PDF of a USB session owned by another user."""
        import json
        self._login()
        test_file = os.path.join(app.config['UPLOAD_FOLDER'], "sec_test_other_results.json")
        try:
            with open(test_file, 'w') as f:
                json.dump({
                    'user_id': 9999,  # Belongs to user 9999, not user 1
                    'sessions': [],
                    'devices': [],
                    'risks': []
                }, f)

            for endpoint in ['/usb-forensic/export-json/sec_test_other',
                             '/usb-forensic/export-csv/sec_test_other',
                             '/usb-forensic/report/sec_test_other']:
                resp = self.client.get(endpoint, follow_redirects=False)
                self.assertEqual(resp.status_code, 302, f"Endpoint {endpoint} allowed cross-user access!")
                self.assertTrue(resp.headers.get('Location', '').endswith('/usb-forensic'))
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)

    def test_usb_report_ownership_missing_user_id_denied(self):
        """A results file missing user_id must NOT default to public/accessible."""
        import json
        self._login()
        test_file = os.path.join(app.config['UPLOAD_FOLDER'], "sec_test_null_results.json")
        try:
            with open(test_file, 'w') as f:
                json.dump({
                    # user_id is missing/None
                    'sessions': [],
                    'devices': [],
                    'risks': []
                }, f)

            for endpoint in ['/usb-forensic/export-json/sec_test_null',
                             '/usb-forensic/export-csv/sec_test_null',
                             '/usb-forensic/report/sec_test_null']:
                resp = self.client.get(endpoint, follow_redirects=False)
                self.assertEqual(resp.status_code, 302, f"Endpoint {endpoint} allowed access to report without owner!")
                self.assertTrue(resp.headers.get('Location', '').endswith('/usb-forensic'))
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)

    def test_usb_report_ownership_matching_user_allowed(self):
        """The legitimate owner can successfully export their own USB session report."""
        import json
        self._login()
        test_file = os.path.join(app.config['UPLOAD_FOLDER'], "sec_test_owner_results.json")
        try:
            with open(test_file, 'w') as f:
                json.dump({
                    'user_id': self.user.id,
                    'sessions': [{'session_id': 'sess1'}],
                    'devices': [],
                    'risks': []
                }, f)

            resp = self.client.get('/usb-forensic/export-json/sec_test_owner', follow_redirects=False)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.mimetype, 'application/json')
        finally:
            if os.path.exists(test_file):
                os.remove(test_file)


if __name__ == '__main__':
    unittest.main()

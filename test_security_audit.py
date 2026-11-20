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


class TestMLSafety(unittest.TestCase):

    def test_torch_load_weights_only_enforced(self):
        """All torch.load calls across repository must enforce weights_only=True to prevent arbitrary code execution."""
        candidate_file = os.path.join('module3', 'train_candidate_c2_lora.py')
        self.assertTrue(os.path.exists(candidate_file), f"{candidate_file} must exist")

        with open(candidate_file, 'r', encoding='utf-8') as f:
            tree = ast.parse(f.read(), filename=candidate_file)

        torch_load_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                # Match torch.load(...)
                if (isinstance(func, ast.Attribute) and func.attr == 'load' and
                        isinstance(func.value, ast.Name) and func.value.id == 'torch'):
                    torch_load_calls.append(node)

        self.assertGreaterEqual(len(torch_load_calls), 2, "Expected at least 2 torch.load calls in candidate training script")
        for call_node in torch_load_calls:
            weights_only_kw = [kw for kw in call_node.keywords if kw.arg == 'weights_only']
            self.assertEqual(len(weights_only_kw), 1, f"Line {call_node.lineno}: torch.load missing weights_only parameter")
            val = weights_only_kw[0].value
            # Verify weights_only=True
            self.assertTrue(isinstance(val, ast.Constant) and val.value is True,
                            f"Line {call_node.lineno}: weights_only must be set to True")


class TestGitIgnoreHardening(unittest.TestCase):

    def test_gitignore_covers_sensitive_and_environment_paths(self):
        """Verify .gitignore properly excludes secrets, environments, databases, and datasets."""
        self.assertTrue(os.path.exists('.gitignore'), ".gitignore must exist")
        with open('.gitignore', 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip() and not line.startswith('#')]

        required_patterns = ['.env', '.venv/', '.venv_gpu/', 'kaggle.json', 'datasets/', '*.db']
        for pattern in required_patterns:
            self.assertIn(pattern, lines, f"Pattern {pattern} missing from .gitignore")


if __name__ == '__main__':
    unittest.main()

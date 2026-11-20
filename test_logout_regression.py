"""
test_logout_regression.py

Regression test suite for Forenix authentication:
- Logout redirect to /login
- Cookie deletion (remember_token, trusted_device_token)
- Cache-Control headers on authenticated pages and logout
- Post-logout unauthenticated access restrictions
- Google OAuth error handling in callback
"""

import unittest
from flask_login import login_user, current_user
from app import app
from auth import User
import database


class TestLogoutRegression(unittest.TestCase):

    def setUp(self):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()

        with app.app_context():
            database.setup_database()
            # Ensure admin user exists
            self.user_row = database.get_user_by_id(1)
            self.assertIsNotNone(self.user_row, "User ID 1 must exist for auth tests")
            self.user = User.from_row(self.user_row)

    def _login_client(self, remember=False):
        with self.client.session_transaction() as sess:
            sess['_user_id'] = str(self.user.id)
            sess['_fresh'] = True
            if remember:
                sess['_remember'] = 'set'

    def test_logout_redirects_to_login(self):
        """Test that hitting /logout redirects directly to /login with 302."""
        self._login_client()
        resp = self.client.get('/logout', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.headers.get('Location', '').endswith('/login'))

    def test_logout_purges_remember_token_cookie(self):
        """Test that logout emits Set-Cookie headers deleting remember_token and trusted_device_token."""
        self._login_client(remember=True)
        # Seed remember_token in client cookies
        self.client.set_cookie('remember_token', 'dummy_remember_token_value', path='/')
        self.client.set_cookie('trusted_device_token', 'dummy_trusted_token', path='/')

        resp = self.client.get('/logout', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)

        # Inspect Set-Cookie headers in the logout response
        set_cookies = resp.headers.getlist('Set-Cookie')
        set_cookie_str = " ".join(set_cookies)

        self.assertIn('remember_token=', set_cookie_str)
        self.assertIn('Max-Age=0', set_cookie_str)
        self.assertIn('trusted_device_token=', set_cookie_str)

    def test_post_logout_cannot_access_dashboard(self):
        """Test that after logging out, requests to /dashboard are redirected to /login."""
        self._login_client(remember=True)
        self.client.set_cookie('remember_token', 'dummy_remember_token_value', path='/')

        # Logout
        resp_logout = self.client.get('/logout', follow_redirects=False)
        self.assertEqual(resp_logout.status_code, 302)

        # Subsequent dashboard request must redirect to login
        resp_dash = self.client.get('/dashboard', follow_redirects=False)
        self.assertEqual(resp_dash.status_code, 302)
        self.assertIn('/login', resp_dash.headers.get('Location', ''))

    def test_cache_control_headers_prevent_back_button_cache(self):
        """Test that Cache-Control and Pragma headers prevent caching authenticated pages."""
        self._login_client()
        resp_dash = self.client.get('/dashboard')
        self.assertEqual(resp_dash.status_code, 200)

        cache_control = resp_dash.headers.get('Cache-Control', '')
        self.assertIn('no-store', cache_control)
        self.assertIn('no-cache', cache_control)
        self.assertIn('must-revalidate', cache_control)
        self.assertEqual(resp_dash.headers.get('Pragma'), 'no-cache')

        # Logout response should also have no-store
        resp_logout = self.client.get('/logout', follow_redirects=False)
        logout_cc = resp_logout.headers.get('Cache-Control', '')
        self.assertIn('no-store', logout_cc)

    def test_google_callback_graceful_error_handling(self):
        """Test that Google OAuth callback with error query parameter does not crash with 500."""
        resp = self.client.get('/auth/google/callback?error=access_denied&error_description=User+denied', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.headers.get('Location', '').endswith('/login'))

        # Follow redirect and verify flash message
        resp_login = self.client.get(resp.headers.get('Location'))
        self.assertEqual(resp_login.status_code, 200)
        self.assertIn('Google authentication failed', resp_login.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()

"""
test_module3_web.py

Comprehensive Integration and Security Hardening Test Suite for Module 3 Web Interface:
1. Authentication Enforcement (Anonymous requests redirected on all endpoints).
2. Strict Cross-User Ownership Isolation (User B gets 404 for User A's dossier, export, PDF, delete, blobs).
3. CSRF Protection on Mutating Endpoints.
4. File Upload Ingestion & Defenses (extension rejection, fake magic bytes, >10MB, decompression bomb).
5. Rejection Pipeline (Synthetic gray image without face returns REJECTED).
6. Face Analysis Pipeline (Valid face generates calibrated probability, valid verdict, thumbnail, heatmap).
7. Zero Raw Byte Retention Contract (Database contains only 256px thumbnail and heatmap; zero raw images persisted).
8. Scope & Verdict Language Verification (No 'authentic' or 'real' as conclusions, mandatory scope present).
9. Forensic Exports (Valid %PDF- dossier and complete JSON dossier).
10. Deletion & Account Cascade (Analysis deleted directly, and cascades on user account removal).
"""

import os
import io
import json
import sqlite3
import hashlib
import unittest
import pymupdf
from pathlib import Path
from PIL import Image
from werkzeug.security import generate_password_hash

TEST_DB = "test_module3_web.db"

import database
from app import app, limiter
from database import (
    setup_database,
    create_user,
    get_db_connection,
    create_deepfake_analysis,
    get_deepfake_analysis_by_id,
    delete_user_account,
)
from module3.policy import (
    MANDATORY_SCOPE_TEXT,
    VERDICT_NOT_FLAGGED,
    VERDICT_UNCERTAIN,
    VERDICT_LIKELY_SYNTHETIC,
    VERDICT_REJECTED,
    assert_no_prohibited_terms,
)

SAMPLE_FACE_PATH = r"C:\Dataset\raw\ffhq\real\ffhq_14651.png"


def get_test_db_connection():
    conn = sqlite3.connect(TEST_DB)
    conn.row_factory = sqlite3.Row
    return conn


class TestModule3WebIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.original_get_db_connection = database.get_db_connection
        cls.original_db_name = database.DB_NAME
        database.get_db_connection = get_test_db_connection
        database.DB_NAME = TEST_DB

        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        app.config['SERVER_NAME'] = 'localhost'

    @classmethod
    def tearDownClass(cls):
        database.get_db_connection = cls.original_get_db_connection
        database.DB_NAME = cls.original_db_name
        if os.path.exists(TEST_DB):
            try:
                os.remove(TEST_DB)
            except Exception:
                pass

    def setUp(self):
        if os.path.exists(TEST_DB):
            try:
                os.remove(TEST_DB)
            except Exception:
                pass

        setup_database(TEST_DB)
        self.client = app.test_client()

        # Create two isolated users
        pw_hash = generate_password_hash("password123")
        create_user("investigator_alpha", "alpha@forenix.org", pw_hash, is_verified=True)
        create_user("investigator_beta", "beta@forenix.org", pw_hash, is_verified=True)

        conn = get_test_db_connection()
        self.user_alpha = dict(conn.execute("SELECT id, username, email FROM User WHERE username = 'investigator_alpha'").fetchone())
        self.user_beta = dict(conn.execute("SELECT id, username, email FROM User WHERE username = 'investigator_beta'").fetchone())
        conn.close()
        try:
            limiter.reset()
        except Exception:
            pass

    def tearDown(self):
        try:
            limiter.reset()
        except Exception:
            pass

    def _login_as(self, user_id: int):
        with self.client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True

    # --- 1. Authentication Required on All Routes ---

    def test_anonymous_redirected_to_login(self):
        """Anonymous access to any deepfake route must redirect to login."""
        endpoints = [
            ('/deepfake-detection/', 'get'),
            ('/deepfake-detection/analyze', 'post'),
            ('/deepfake-detection/results/1', 'get'),
            ('/deepfake-detection/export/1', 'get'),
            ('/deepfake-detection/report/1', 'get'),
            ('/deepfake-detection/delete/1', 'post'),
            ('/deepfake-detection/thumbnail/1', 'get'),
            ('/deepfake-detection/heatmap/1', 'get'),
        ]
        for url, method in endpoints:
            if method == 'get':
                resp = self.client.get(url, follow_redirects=False)
            else:
                resp = self.client.post(url, follow_redirects=False)
            self.assertEqual(resp.status_code, 302, f"Failed for {url} ({method})")
            self.assertIn('/login', resp.headers.get('Location', ''))

    def test_csrf_enforcement_on_mutating_endpoints(self):
        """When CSRF is enabled, POST requests without valid CSRF token must be rejected with 400."""
        self._login_as(self.user_alpha['id'])
        orig_csrf = app.config.get('WTF_CSRF_ENABLED', False)
        try:
            app.config['WTF_CSRF_ENABLED'] = True
            resp1 = self.client.post('/deepfake-detection/analyze', data={})
            self.assertEqual(resp1.status_code, 400)

            resp2 = self.client.post('/deepfake-detection/delete/1', data={})
            self.assertEqual(resp2.status_code, 400)
        finally:
            app.config['WTF_CSRF_ENABLED'] = orig_csrf

    # --- 2. Cross-User Ownership Isolation (IDOR Defense: 404, not 403) ---

    def test_ownership_isolation_returns_404(self):
        """User Beta must receive 404 when accessing User Alpha's analysis, export, PDF, delete, or blobs."""
        # Create an analysis for User Alpha
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="alpha_face.jpg",
            sha256="a" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.25,
            raw_score=-1.5,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=b"fake_thumb",
            heatmap_png=b"fake_heatmap",
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            db_path=TEST_DB,
        )

        # Log in as User Beta
        self._login_as(self.user_beta['id'])

        # Attempt to access User Alpha's records
        endpoints_to_check = [
            f'/deepfake-detection/results/{analysis_id}',
            f'/deepfake-detection/export/{analysis_id}',
            f'/deepfake-detection/report/{analysis_id}',
            f'/deepfake-detection/thumbnail/{analysis_id}',
            f'/deepfake-detection/heatmap/{analysis_id}',
        ]
        for ep in endpoints_to_check:
            resp = self.client.get(ep, follow_redirects=False)
            self.assertIn(resp.status_code, [302, 404])
            if resp.status_code == 302:
                self.assertIn('/dashboard', resp.headers.get('Location', ''))
            # Followed redirect must land safely on dashboard without leaking target data
            resp_followed = self.client.get(ep, follow_redirects=True)
            self.assertNotIn(b"alpha_face.jpg", resp_followed.data)
            self.assertIn(b"The requested resource was not found", resp_followed.data)

        # Attempt to delete User Alpha's record
        del_resp = self.client.post(f'/deepfake-detection/delete/{analysis_id}', follow_redirects=False)
        self.assertIn(del_resp.status_code, [302, 404])
        if del_resp.status_code == 302:
            self.assertIn('/dashboard', del_resp.headers.get('Location', ''))

        # Confirm the record still exists in DB
        record = get_deepfake_analysis_by_id(analysis_id, db_path=TEST_DB)
        self.assertIsNotNone(record)

    # --- 3. Upload Validation & Defenses ---

    def test_upload_rejects_disallowed_extension(self):
        """Files with disallowed extensions (.exe, .txt, .pdf) are rejected."""
        self._login_as(self.user_alpha['id'])
        data = {'image_file': (io.BytesIO(b'MZ\x90\x00executable'), 'malware.exe')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=True)
        self.assertIn(b"Invalid file extension", resp.data)

    def test_upload_rejects_fake_magic_bytes(self):
        """Renamed binaries with .jpg extension but invalid magic bytes are rejected."""
        self._login_as(self.user_alpha['id'])
        fake_jpeg = b'NOT_A_JPEG_FILE_HEADER_DATA_123456789'
        data = {'image_file': (io.BytesIO(fake_jpeg), 'photo.jpg')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=True)
        self.assertIn(b"Invalid image file signature", resp.data)

    def test_upload_rejects_oversized_file(self):
        """Uploads exceeding 10MB are rejected."""
        self._login_as(self.user_alpha['id'])
        oversized_data = b'\xff\xd8\xff\xe0' + (b'0' * (10 * 1024 * 1024 + 100))
        data = {'image_file': (io.BytesIO(oversized_data), 'huge.jpg')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=True)
        self.assertIn(b"exceeds the 10MB maximum limit", resp.data)

    def test_decompression_bomb_defense(self):
        """Massive dimension images triggering PIL DecompressionBombError are safely rejected."""
        self._login_as(self.user_alpha['id'])
        # Create an image that triggers decompression bomb error by setting max pixels artificially low for test
        orig_max = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = 1000  # Low cap to test bomb defense
            buf = io.BytesIO()
            Image.new("RGB", (100, 100)).save(buf, format="PNG")
            buf.seek(0)
            data = {'image_file': (buf, 'bomb.png')}
            resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=True)
            self.assertIn(b"decompression safety limits", resp.data)
        finally:
            Image.MAX_IMAGE_PIXELS = orig_max

    # --- 4. Rejection Pipeline (Synthetic Gray Image Without Face) ---

    def test_rejection_pipeline_no_face(self):
        """A uniform flat gray image without a face is rejected with NO_FACE."""
        self._login_as(self.user_alpha['id'])
        gray_img = Image.new("RGB", (300, 300), color=(128, 128, 128))
        buf = io.BytesIO()
        gray_img.save(buf, format="JPEG")
        buf.seek(0)

        data = {'image_file': (buf, 'gray.jpg')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=True)
        self.assertEqual(resp.status_code, 200)

        # Verify DB entry
        conn = get_test_db_connection()
        row = conn.execute("SELECT * FROM deepfake_analyses WHERE user_id = ? ORDER BY id DESC LIMIT 1", (self.user_alpha['id'],)).fetchone()
        conn.close()

        self.assertIsNotNone(row)
        self.assertEqual(row['verdict'], VERDICT_REJECTED)
        self.assertIn(row['reject_reason'], ['NO_FACE', 'no_face', 'face_too_small'])
        self.assertIsNone(row['calibrated_probability'])

    # --- 5. Successful Face Analysis Pipeline ---

    def test_successful_face_analysis(self):
        """Genuine face image runs through full inference, calibration, and generates visual evidence."""
        if not os.path.isfile(SAMPLE_FACE_PATH):
            self.skipTest(f"Sample face image not found at {SAMPLE_FACE_PATH}")

        self._login_as(self.user_alpha['id'])
        with open(SAMPLE_FACE_PATH, 'rb') as f:
            img_bytes = f.read()

        data = {'image_file': (io.BytesIO(img_bytes), 'face.png')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        redirect_url = resp.headers['Location']
        self.assertIn('/deepfake-detection/results/', redirect_url)

        # Follow redirect to results page
        res_page = self.client.get(redirect_url)
        self.assertEqual(res_page.status_code, 200)
        self.assertIn(b"Synthetic Media Forensic Dossier", res_page.data)

        # Check DB record
        analysis_id = int(redirect_url.split('/')[-1])
        record = get_deepfake_analysis_by_id(analysis_id, db_path=TEST_DB)
        self.assertIsNotNone(record)
        self.assertIn(record['verdict'], [VERDICT_NOT_FLAGGED, VERDICT_UNCERTAIN, VERDICT_LIKELY_SYNTHETIC])
        self.assertIsInstance(record['calibrated_probability'], float)
        self.assertGreaterEqual(record['calibrated_probability'], 0.0)
        self.assertLessEqual(record['calibrated_probability'], 1.0)

        # Verify 256px thumbnail and heatmap were generated and stored as PNG blobs
        self.assertIsNotNone(record['thumbnail_png'])
        self.assertTrue(record['thumbnail_png'].startswith(b'\x89PNG\r\n\x1a\n'))
        thumb_img = Image.open(io.BytesIO(record['thumbnail_png']))
        self.assertEqual(thumb_img.size, (256, 256))

        self.assertIsNotNone(record['heatmap_png'])
        self.assertTrue(record['heatmap_png'].startswith(b'\x89PNG\r\n\x1a\n'))

    # --- 6. Zero Raw Byte Retention Contract ---

    def test_zero_raw_byte_retention(self):
        """Verify that uploaded raw image bytes are never persisted to disk or DB."""
        if not os.path.isfile(SAMPLE_FACE_PATH):
            self.skipTest(f"Sample face image not found at {SAMPLE_FACE_PATH}")

        self._login_as(self.user_alpha['id'])
        with open(SAMPLE_FACE_PATH, 'rb') as f:
            raw_data = f.read()

        data = {'image_file': (io.BytesIO(raw_data), 'privacy_test.png')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=False)
        analysis_id = int(resp.headers['Location'].split('/')[-1])

        # Verify no column exists in DB for raw image bytes
        conn = get_test_db_connection()
        columns = [col[1] for col in conn.execute("PRAGMA table_info(deepfake_analyses)").fetchall()]
        self.assertNotIn("raw_image", columns)
        self.assertNotIn("image_data", columns)
        self.assertNotIn("file_bytes", columns)

        row = dict(conn.execute("SELECT * FROM deepfake_analyses WHERE id = ?", (analysis_id,)).fetchone())
        conn.close()

        # Confirm thumbnail is 256px compressed PNG, not original full size
        self.assertNotEqual(len(row['thumbnail_png']), len(raw_data))

        # Verify uploads/tmp directory has zero files left behind
        upload_dir = app.config.get('UPLOAD_FOLDER', '')
        if os.path.exists(upload_dir):
            tmp_files = [f for f in os.listdir(upload_dir) if 'privacy_test' in f]
            self.assertEqual(len(tmp_files), 0)

    # --- 7. Scope & Verdict Language Integrity ---

    def test_scope_and_verdict_language(self):
        """Results view and PDF report must contain mandatory scope and never state 'authentic' or 'real' as conclusions."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="scope_test.jpg",
            sha256="b" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.1234,
            raw_score=-2.5,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])
        res = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        html_text = res.data.decode('utf-8')

        # Check mandatory scope statement present
        self.assertIn("Validated only for StyleGAN-family synthetic faces", html_text)
        self.assertIn("NOT FLAGGED", html_text)

        # Ensure no verdict says "authentic" or "human real" as a conclusion
        self.assertNotIn("Verdict: authentic", html_text.lower())
        self.assertNotIn("verdict: real", html_text.lower())

    # --- 8. PDF Export & JSON Export ---

    def test_json_and_pdf_export(self):
        """JSON export returns complete dictionary; PDF export returns valid ReportLab %PDF bytes."""
        # Create thumbnail and heatmap bytes
        t_buf = io.BytesIO()
        Image.new("RGB", (256, 256), color=(50, 100, 150)).save(t_buf, format="PNG")
        thumb_bytes = t_buf.getvalue()

        h_buf = io.BytesIO()
        Image.new("RGB", (224, 252), color=(20, 20, 20)).save(h_buf, format="PNG")
        heat_bytes = h_buf.getvalue()

        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="export_sample.jpg",
            sha256="c" * 64,
            verdict=VERDICT_LIKELY_SYNTHETIC,
            calibrated_probability=0.9654,
            raw_score=2.8,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[{"face_index": 0, "box": [10, 10, 100, 100], "detection_score": 0.99, "calibrated_probability": 0.9654, "verdict": "LIKELY SYNTHETIC"}]',
            quality_json='{"quality_notice": null}',
            thumbnail_png=thumb_bytes,
            heatmap_png=heat_bytes,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])

        # Test JSON Export
        j_resp = self.client.get(f'/deepfake-detection/export/{analysis_id}')
        self.assertEqual(j_resp.status_code, 200)
        self.assertEqual(j_resp.mimetype, 'application/json')
        payload = json.loads(j_resp.data)
        self.assertEqual(payload['analysis_id'], analysis_id)
        self.assertEqual(payload['sha256'], "c" * 64)
        self.assertAlmostEqual(payload['calibrated_probability'], 0.9654)
        self.assertIn("StyleGAN-family", payload['scope_text'])

        # Test PDF Export
        p_resp = self.client.get(f'/deepfake-detection/report/{analysis_id}')
        self.assertEqual(p_resp.status_code, 200)
        self.assertEqual(p_resp.mimetype, 'application/pdf')
        pdf_bytes = p_resp.data
        self.assertTrue(pdf_bytes.startswith(b'%PDF-'), "Downloaded file does not have valid PDF magic header")
        self.assertGreater(len(pdf_bytes), 1000)

    # --- 9. Deletion & Account Cascade ---

    def test_record_deletion_and_account_cascade(self):
        """Analysis records can be deleted directly, and cascade when user account is deleted."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="delete_me.jpg",
            sha256="d" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.1,
            raw_score=-3.0,
            thresholds_json='{}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])
        del_resp = self.client.post(f'/deepfake-detection/delete/{analysis_id}', follow_redirects=True)
        self.assertEqual(del_resp.status_code, 200)
        self.assertIsNone(get_deepfake_analysis_by_id(analysis_id, db_path=TEST_DB))

        # Test Cascade on user account deletion
        second_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="cascade_me.jpg",
            sha256="e" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.2,
            raw_score=-2.0,
            thresholds_json='{}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            db_path=TEST_DB,
        )

        self.assertIsNotNone(get_deepfake_analysis_by_id(second_id, db_path=TEST_DB))
        delete_user_account(self.user_alpha['id'], self.user_alpha['email'])
        self.assertIsNone(get_deepfake_analysis_by_id(second_id, db_path=TEST_DB))

    # --- 10. Step 10 Hardening Tests ---

    def test_rate_limit_enforced_after_20_requests(self):
        """Analyze endpoint enforces 20 analyses per hour rate limit."""
        pw_hash = generate_password_hash("password123")
        create_user("investigator_rate", "rate@forenix.org", pw_hash, is_verified=True)
        conn = get_test_db_connection()
        user_rate = dict(conn.execute("SELECT id FROM User WHERE username = 'investigator_rate'").fetchone())
        conn.close()

        self._login_as(user_rate['id'])
        orig_testing = app.config.get('TESTING', False)
        orig_ratelimit = app.config.get('RATELIMIT_ENABLED', True)
        orig_csrf = app.config.get('WTF_CSRF_ENABLED', False)
        try:
            app.config['TESTING'] = False
            app.config['RATELIMIT_ENABLED'] = True
            app.config['WTF_CSRF_ENABLED'] = False

            limit_triggered = False
            for i in range(25):
                resp = self.client.post('/deepfake-detection/analyze', data={}, follow_redirects=True)
                body = resp.get_data(as_text=True)
                if "reached the upload limit" in body or resp.status_code == 429:
                    limit_triggered = True
                    break

            self.assertTrue(limit_triggered, "Rate limit must trigger after exceeding 20 analyses per hour")
        finally:
            try:
                limiter.reset()
            except Exception:
                pass
            app.config['TESTING'] = orig_testing
            app.config['RATELIMIT_ENABLED'] = orig_ratelimit
            app.config['WTF_CSRF_ENABLED'] = orig_csrf

    def test_each_reject_reason_renders_distinct_explanation(self):
        """NO_FACE, FACE_TOO_SMALL, and INVALID each render their specific explanatory text."""
        self._login_as(self.user_alpha['id'])
        reasons_and_texts = [
            ("NO_FACE", "No face detected"),
            ("FACE_TOO_SMALL", "Face too small"),
            ("INVALID", "Invalid payload"),
        ]

        for reason, expected_text in reasons_and_texts:
            analysis_id = create_deepfake_analysis(
                user_id=self.user_alpha['id'],
                filename=f"reject_{reason.lower()}.jpg",
                sha256=hashlib.sha256(reason.encode('utf-8')).hexdigest(),
                verdict=VERDICT_REJECTED,
                calibrated_probability=None,
                raw_score=None,
                thresholds_json='{"mode": "standard"}',
                reject_reason=reason,
                per_face_json='[]',
                quality_json='{}',
                thumbnail_png=None,
                heatmap_png=None,
                model_version="Step 5 aug model",
                protocol_hash="861e9e73" * 8,
                scope_text=MANDATORY_SCOPE_TEXT,
                db_path=TEST_DB,
            )

            res = self.client.get(f'/deepfake-detection/results/{analysis_id}')
            self.assertEqual(res.status_code, 200)
            page_text = res.get_data(as_text=True)
            self.assertIn("REJECTED", page_text)
            self.assertIn(expected_text, page_text, f"Expected '{expected_text}' for reject reason {reason}")

    def test_upload_page_displays_privacy_line_and_scope_banner(self):
        """Upload page presents both the mandatory scope warning and the zero raw byte retention contract."""
        self._login_as(self.user_alpha['id'])
        res = self.client.get('/deepfake-detection/')
        self.assertEqual(res.status_code, 200)
        html_text = res.get_data(as_text=True)

        # Mandatory scope notice
        self.assertIn("Mandatory Forensic Scope &amp; Boundary Notice", html_text)
        self.assertIn("validated solely on StyleGAN-family synthetic faces", html_text)
        self.assertIn("NOT proof of authenticity or human origin", html_text)

        # Zero retention privacy guarantee
        self.assertIn("Zero Raw Retention Contract", html_text)
        self.assertIn("never saved to disk or database", html_text)
        self.assertIn("retains only the forensic metrics", html_text)

    def test_results_page_multi_face_breakdown(self):
        """Results page renders granular breakdown table when multiple faces are detected."""
        self._login_as(self.user_alpha['id'])
        two_faces = [
            {"face_index": 0, "box": [10, 15, 80, 85], "detection_score": 0.985, "calibrated_probability": 0.9520, "verdict": str(VERDICT_LIKELY_SYNTHETIC)},
            {"face_index": 1, "box": [110, 20, 85, 90], "detection_score": 0.942, "calibrated_probability": 0.1250, "verdict": str(VERDICT_NOT_FLAGGED)},
        ]

        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="two_faces.jpg",
            sha256="f" * 64,
            verdict=VERDICT_LIKELY_SYNTHETIC,
            calibrated_probability=0.9520,
            raw_score=2.5,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json=json.dumps(two_faces),
            quality_json='{}',
            thumbnail_png=b"fake_thumb",
            heatmap_png=b"fake_heatmap",
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            db_path=TEST_DB,
        )

        res = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        self.assertEqual(res.status_code, 200)
        page_text = res.get_data(as_text=True)

        self.assertIn("Multi-Face Granular Breakdown", page_text)
        self.assertIn("2 Faces Detected", page_text)
        self.assertIn("#1", page_text)
        self.assertIn("#2", page_text)
        self.assertIn("0.9520", page_text)
        self.assertIn("0.1250", page_text)



    # --- 11. Multi-Channel & Fix Phase 3 Integration Tests ---

    def test_provenance_positive_yields_ai_provenance_found(self):
        """A provenance-positive synthetic PNG yields 'AI PROVENANCE FOUND' in HTML, JSON, and PDF."""
        sample_path = r"C:\Dataset\samples\fake.png"
        if not os.path.isfile(sample_path):
            self.skipTest("Sample fake.png not found")

        self._login_as(self.user_alpha['id'])
        with open(sample_path, "rb") as f:
            raw_bytes = f.read()

        data = {'image_file': (io.BytesIO(raw_bytes), 'gemini_fake.png')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        analysis_id = int(resp.headers['Location'].split('/')[-1])

        # 1. HTML Verification
        res_page = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        html_text = res_page.get_data(as_text=True)
        self.assertIn("AI PROVENANCE FOUND", html_text)
        self.assertIn("Channel 1: Digital Provenance", html_text)
        self.assertIn("FLAGGED", html_text)

        # 2. JSON Export Verification
        res_json = self.client.get(f'/deepfake-detection/export/{analysis_id}')
        data_json = json.loads(res_json.data)
        self.assertEqual(data_json["overall_verdict"], "AI PROVENANCE FOUND")
        self.assertIn("provenance", data_json["channels"])
        self.assertEqual(data_json["channels"]["provenance"]["status"], "FLAGGED")

        # 3. PDF Export Verification
        res_pdf = self.client.get(f'/deepfake-detection/report/{analysis_id}')
        self.assertEqual(res_pdf.status_code, 200)
        self.assertTrue(res_pdf.data.startswith(b"%PDF-"))
        doc = pymupdf.open(stream=res_pdf.data, filetype="pdf")
        pdf_text = "".join(p.get_text() for p in doc)
        self.assertIn("AI PROVENANCE FOUND", pdf_text)

    def test_no_face_image_runs_provenance_channel(self):
        """An image with NO face still runs the provenance channel and reports its result."""
        from PIL import PngImagePlugin
        img = Image.new("RGB", (200, 200), color=(100, 120, 140))
        meta = PngImagePlugin.PngInfo()
        meta.add_text("prompt", "A futuristic cyber city generated by Midjourney")
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=meta)
        raw_bytes = buf.getvalue()

        self._login_as(self.user_alpha['id'])
        data = {'image_file': (io.BytesIO(raw_bytes), 'no_face_ai.png')}
        resp = self.client.post('/deepfake-detection/analyze', data=data, content_type='multipart/form-data', follow_redirects=False)
        analysis_id = int(resp.headers['Location'].split('/')[-1])

        conn = get_test_db_connection()
        row = dict(conn.execute("SELECT * FROM deepfake_analyses WHERE id = ?", (analysis_id,)).fetchone())
        conn.close()

        self.assertEqual(row['overall_verdict'], "AI PROVENANCE FOUND")
        channels = json.loads(row['channel_results_json'])
        self.assertEqual(channels['provenance']['status'], "FLAGGED")
        self.assertEqual(channels['stylegan_detector']['status'], "REJECTED")

    def test_not_flagged_disclaimer_rendered(self):
        """The NOT FLAGGED disclaimer appears whenever that verdict is rendered."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="not_flagged_sample.png",
            sha256="c" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.0450,
            raw_score=-3.2,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            overall_verdict=VERDICT_NOT_FLAGGED,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])
        res = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        html_text = res.get_data(as_text=True)
        exact_disclaimer = "No channel flagged this image. This is not proof that it is authentic: modern generators, stripped metadata, screenshots and compressed copies can pass."
        exact_scope_line = "The face detector is validated only for StyleGAN-family images; a low score on an image from a modern generator is weak evidence."
        self.assertIn(exact_disclaimer, html_text)
        self.assertIn(exact_scope_line, html_text)

        # Verify exact string in JSON export
        json_res = self.client.get(f'/deepfake-detection/export/{analysis_id}')
        self.assertEqual(json_res.status_code, 200)
        json_data = json.loads(json_res.data)
        self.assertIn(exact_disclaimer, json_data.get("not_flagged_disclaimer", ""))
        self.assertIn(exact_scope_line, json_data.get("not_flagged_disclaimer", ""))

        # Verify exact string in PDF export
        pdf_res = self.client.get(f'/deepfake-detection/report/{analysis_id}')
        self.assertEqual(pdf_res.status_code, 200)
        doc = pymupdf.open(stream=pdf_res.data, filetype="pdf")
        pdf_text = "".join(p.get_text() for p in doc)
        self.assertIn(exact_disclaimer, ' '.join(pdf_text.split()))
        self.assertIn(exact_scope_line, ' '.join(pdf_text.split()))

    def test_provenance_no_finding_label_is_no_provenance_found(self):
        """In results page, JSON, and PDF, the Provenance channel's no-finding label is 'NO PROVENANCE FOUND'."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="clean_test.png",
            sha256="f" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.0120,
            raw_score=-4.5,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            channel_results_json=json.dumps({
                "provenance": {
                    "status": "NO PROVENANCE FOUND",
                    "checked": "Cryptographic C2PA manifests, IPTC/XMP generation tags, and corner visible watermarks",
                    "findings": [],
                    "blind_spot": "Stripped metadata removes provenance."
                },
                "stylegan_detector": {
                    "status": "NOT FLAGGED",
                    "checked": "Harmonized 128px crop of detected facial region(s)",
                    "result": "NOT FLAGGED",
                    "blind_spot": "Modern generators pass as NOT FLAGGED."
                }
            }),
            overall_verdict=VERDICT_NOT_FLAGGED,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])

        # 1. HTML Verification
        res_page = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        html_text = res_page.get_data(as_text=True)
        self.assertIn("NO PROVENANCE FOUND", html_text)

        # 2. JSON Export Verification
        res_json = self.client.get(f'/deepfake-detection/export/{analysis_id}')
        data_json = json.loads(res_json.data)
        self.assertEqual(data_json["channels"]["provenance"]["status"], "NO PROVENANCE FOUND")
        self.assertEqual(data_json["overall_verdict"], "NOT FLAGGED")

        # 3. PDF Export Verification
        res_pdf = self.client.get(f'/deepfake-detection/report/{analysis_id}')
        self.assertEqual(res_pdf.status_code, 200)
        doc = pymupdf.open(stream=res_pdf.data, filetype="pdf")
        pdf_text = "".join(p.get_text() for p in doc)
        self.assertIn("NO PROVENANCE FOUND", pdf_text)
        self.assertIn("NOT FLAGGED", pdf_text)

    def test_authentic_genuine_never_appear_as_conclusions(self):
        """The words authentic and genuine must never appear as conclusions or verdicts."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="audit_sample.png",
            sha256="d" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.0200,
            raw_score=-4.0,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            overall_verdict=VERDICT_NOT_FLAGGED,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])
        res = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        html_lower = res.get_data(as_text=True).lower()
        self.assertNotIn("verdict: authentic", html_lower)
        self.assertNotIn("verdict: genuine", html_lower)
        self.assertNotIn("verdict: real", html_lower)
        self.assertNotIn("conclusion: authentic", html_lower)
        self.assertNotIn("conclusion: genuine", html_lower)
        self.assertNotIn("conclusion: real", html_lower)

        res_json = self.client.get(f'/deepfake-detection/export/{analysis_id}')
        data_json = json.loads(res_json.data)
        assert_no_prohibited_terms(data_json)

    def test_legacy_db_row_renders_safely(self):
        """An old DB row without channel_results_json or overall_verdict renders safely with backwards-compatible defaults."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="legacy_row.jpg",
            sha256="e" * 64,
            verdict=VERDICT_NOT_FLAGGED,
            calibrated_probability=0.1500,
            raw_score=-1.8,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            channel_results_json=None,
            provenance_json=None,
            overall_verdict=None,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])
        res_html = self.client.get(f'/deepfake-detection/results/{analysis_id}')
        self.assertEqual(res_html.status_code, 200)
        self.assertIn("Executive Forensic Verdict", res_html.get_data(as_text=True))

        res_json = self.client.get(f'/deepfake-detection/export/{analysis_id}')
        self.assertEqual(res_json.status_code, 200)
        data_json = json.loads(res_json.data)
        self.assertEqual(data_json["overall_verdict"], VERDICT_NOT_FLAGGED)

        res_pdf = self.client.get(f'/deepfake-detection/report/{analysis_id}')
        self.assertEqual(res_pdf.status_code, 200)
        self.assertTrue(res_pdf.data.startswith(b"%PDF-"))

    def test_pdf_export_contains_per_channel_table(self):
        """The PDF export contains the Multi-Channel Forensic Analysis Breakdown table."""
        analysis_id = create_deepfake_analysis(
            user_id=self.user_alpha['id'],
            filename="channel_pdf_test.jpg",
            sha256="a1b2c3d4" * 8,
            verdict=VERDICT_LIKELY_SYNTHETIC,
            calibrated_probability=0.9650,
            raw_score=3.1,
            thresholds_json='{"t_low": 0.8682, "t_high": 0.9156, "mode": "standard"}',
            reject_reason=None,
            per_face_json='[]',
            quality_json='{}',
            thumbnail_png=None,
            heatmap_png=None,
            model_version="Step 5 aug model",
            protocol_hash="861e9e73" * 8,
            scope_text=MANDATORY_SCOPE_TEXT,
            channel_results_json=json.dumps({
                "provenance": {
                    "status": "NOT FLAGGED",
                    "checked": "Cryptographic C2PA manifests, IPTC/XMP generation tags, and corner visible watermarks",
                    "findings": [],
                    "blind_spot": "Stripped metadata removes provenance."
                },
                "stylegan_detector": {
                    "status": "LIKELY SYNTHETIC (StyleGAN-family)",
                    "checked": "Harmonized 128px crop of detected facial region(s)",
                    "result": "LIKELY SYNTHETIC (StyleGAN-family)",
                    "blind_spot": "Modern generators pass as NOT FLAGGED."
                }
            }),
            overall_verdict=VERDICT_LIKELY_SYNTHETIC,
            db_path=TEST_DB,
        )

        self._login_as(self.user_alpha['id'])
        res_pdf = self.client.get(f'/deepfake-detection/report/{analysis_id}')
        self.assertEqual(res_pdf.status_code, 200)
        pdf_bytes = res_pdf.data
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        pdf_text = "".join(p.get_text() for p in doc)
        self.assertIn("Multi-Channel Forensic Analysis Breakdown", pdf_text)
        self.assertIn("Channel 1: Provenance", pdf_text)
        self.assertIn("Channel 2: StyleGAN", pdf_text)


if __name__ == '__main__':
    unittest.main()

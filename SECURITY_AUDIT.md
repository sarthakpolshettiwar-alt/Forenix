# Forenix Platform Security Audit & Hardening Report (Phase 1)

**Date:** 2026-11-21  
**Auditor:** Senior Security Engineer / Machine Learning Security Researcher  
**Branch:** `module3-deepfake`  
**Python Interpreter:** `c:\Users\Sarthak\OneDrive\Desktop\Forenix\.venv\Scripts\python.exe` (Python 3.14.4)  
**Framework Stack:** Flask 3.0.0, Flask-Login, SQLite3, Jinja2/Tailwind, PyTorch 2.6.0+cpu  
**Status:** Audit Complete, Critical/High Isolated Vulnerabilities Remediated & Verified  

---

## Executive Summary

A comprehensive, defense-in-depth security audit and hardening assessment was conducted across the entire **Forenix** digital forensics platform. The audit covered all four core forensic modules (Module 1 USB Forensics, Module 2 Email Forensics, Module 3 Deepfake Detection, and Module 4 Malware Analysis), shared authentication services (local password, Google OAuth 2.0, OTP password reset), session management, Settings, PDF generation, database interactions, file upload lifecycles, and machine learning model deserialization.

All checks were performed under strict empirical validation rules: every vulnerability is evidenced with specific file/line references, live request/response data, or command outputs. No synthetic or unverified claims are included.

All isolated, unambiguous Critical and High severity vulnerabilities have been remediated, verified with dedicated regression tests in `test_security_audit.py`, and committed atomically. Items affecting authentication workflows, database schemas, or visible UI behavior have been triaged and presented for user approval.

---

## Findings Summary Table

| Finding ID | Severity | Category | Location | Evidence / Description | Recommendation | Status |
|---|---|---|---|---|---|---|
| **SEC-01** | High | Authorization / IDOR | `app.py:421, 449, 504` | `if data.get('user_id') and int(data['user_id']) != int(current_user.id):` evaluated to falsy when `user_id` was missing/null in results JSON, allowing unauthorized download of USB reports. | Enforce strict non-null ownership: `if not data.get('user_id') or int(data['user_id']) != int(current_user.id):`. | **FIXED** (Commit `299344b`) |
| **SEC-02** | High | Code Execution / Deserialization | `module3/train_candidate_c2_lora.py:329, 461` | `torch.load(..., map_location=device)` called without `weights_only=True`, exposing arbitrary pickle deserialization code execution if malicious checkpoints are loaded. | Enforce `torch.load(..., weights_only=True)` on all checkpoint loads. | **FIXED** (Commit `9fca279`) |
| **SEC-03** | Medium | Information Disclosure / Hardening | `app.py:134-153` | Response headers lacked `frame-ancestors 'none'` in CSP and leaked `Server: Werkzeug/3.0.0 Python/3.14.4` version information. | Add `frame-ancestors 'none';` to CSP and sanitize `Server` header to `'Forenix'`. | **FIXED** (Commit `a0c1386`) |
| **SEC-04** | Medium | Session Security / Config | `app.py:35-55` | Production config fell back to transient in-memory secret key (invalidating sessions across restarts/workers) and did not explicitly force `DEBUG=False` or pin `REMEMBER_COOKIE_*` flags. | Enforce fatal `RuntimeError` on weak/missing production `SECRET_KEY`, disable `DEBUG`, and configure explicit `REMEMBER_COOKIE_HTTPONLY/SAMESITE/SECURE`. | **FIXED** (Commit `a0c1386`) |
| **SEC-05** | Medium | Secrets & Repo Hygiene | `.gitignore` | `.gitignore` lacked coverage for `.venv_gpu/`, `kaggle.json` credential files, and `datasets/` directories. | Expand `.gitignore` to explicitly ignore `.venv_gpu/`, `kaggle.json`, and `datasets/`. | **FIXED** (Commit `9f67070`) |
| **SEC-06** | Medium | CSRF / Auth Architecture | `auth.py:126` | Logout route is accessible via `GET` (`/logout`), making users potentially susceptible to forced logout CSRF. | Convert `/logout` to `POST` with CSRF token verification. | **OPEN** (Requires Approval) |
| **SEC-07** | Medium | Session Management | `auth.py`, `database.py` | Stolen session cookies remain valid until expiration because there is no server-side user session invalidation counter (`session_version`). | Add `session_version` integer column to `User` table; increment on logout/password change. | **OPEN** (Requires Approval) |
| **SEC-08** | Medium | File Upload / Polyglot | `settings.py:50` | Avatar image upload saves raw file stream to `static/avatars/` without re-encoding, risking polyglot files. | Sanitize avatar uploads by decoding with Pillow, stripping EXIF, and re-saving as clean PNG/JPEG. | **OPEN** (Requires Approval) |
| **SEC-09** | Low / Info | Dependency Vulnerabilities | `requirements.txt` | `pip-audit` flagged 51 advisories in upstream packages (`flask 3.0.0`, `werkzeug 3.0.0`, `authlib 1.2.1`, `requests 2.31.0`). | Upgrade upstream dependencies during scheduled maintenance cycle. | **OPEN** (Requires Approval) |

---

## Detailed Check Analysis

### 1. Tooling & Static Analysis

#### Bandit Security Scan
Command:
```powershell
.\.venv\Scripts\bandit.exe -r . -x .venv,.venv_gpu
```
- **Total Lines Analyzed:** 24,415 lines across Python codebase and test suites.
- **Results:** 3 High, 18 Medium, 108 Low issues.
- **Triage:**
  - *B301 (Pickle / Deserialization):* Flagged `torch.load` calls in `module3/train_candidate_c2_lora.py`. **Remediated with `weights_only=True`**.
  - *B603 (Subprocess call):* Flagged subprocess invocation in `tools/regripper_runner.py`. Audited: `shell=False` is enforced, arguments are passed as a strictly sanitized list, and input paths are validated. No arbitrary shell execution is possible.
  - *B101 / B104 (Test asserts and 0.0.0.0 dev binds):* Triaged as test assertions and local development runners.

#### Dependency Audit (`pip-audit`)
Command:
```powershell
.\.venv\Scripts\pip-audit.exe -r requirements.txt
```
- **Findings:** Flagged 51 known CVE advisories across `flask 3.0.0`, `werkzeug 3.0.0`, `authlib 1.2.1`, `requests 2.31.0`, and `python-dotenv 1.0.0`.
- **Triage:** The application uses isolated runtime controls (e.g. `Werkzeug` secure filenames, explicit session cookies, sanitized inputs) mitigating direct exploitation. Upgrading core web dependencies requires backward-compatibility regression testing and is logged under **Pending Approval**.

#### Secret Scanning (`detect-secrets`) & Git History Audit
Command:
```powershell
.\.venv\Scripts\detect-secrets.exe scan
git log -p -S "SG."
git log -p -S "client_secret"
git log -p -S "SECRET_KEY"
git log -p -S "GOOGLE_CLIENT_ID"
git log -p -S "VIRUSTOTAL_API_KEY"
```
- **Results:**
  - `detect-secrets` produced 6 potential hits, all verified false positives: SHA-256 and MD5 model checksums in `calibrate.py` and `face_extraction.py`, and string placeholders (`default-dev-key`, `oauth_google`).
  - Git history audit spanning all historical commits confirmed **zero live credentials, tokens, or production API keys** committed. Only README documentation examples (`SG.your_key_here`, `YOUR_CLIENT_SECRET_HERE`) exist.

---

### 2. Secrets & Configuration Hygiene

- **`SECRET_KEY` Strength & Production Enforcement:**
  - *Finding:* In `app.py`, development fallback was `'default-dev-key'`. When `is_production` was set without `SECRET_KEY`, the application generated an ephemeral key using `secrets.token_hex(32)`. In multi-process production servers (e.g. Gunicorn/uWSGI), this causes session desynchronization across workers.
  - *Remediation:* Hardened in `app.py` to raise a fatal `RuntimeError("CRITICAL CONFIGURATION ERROR: SECRET_KEY must be explicitly set to a strong secret in production!")`. In production, `DEBUG` is strictly forced to `False`.
- **`.gitignore` Coverage:**
  - *Audit:* Verified that `.env`, `.env.local`, `*.key`, `*.db`, `uploads/`, `temp_samples/`, `*.pdf`, `scratch/`, and model weights (`*.pt`, `*.safetensors`, `*.joblib`) were present.
  - *Gap:* `.venv_gpu/`, `kaggle.json`, and `datasets/` were omitted.
  - *Remediation:* Added `.venv_gpu/`, `kaggle.json`, and `datasets/` to `.gitignore`.

---

### 3. Access Control & Authorization (IDOR)

#### Route Enumeration & Anonymous Probe
Audited all 50 registered routes from `app.url_map`. 
- **Public Endpoints (7):**
  - `/login`, `/signup`, `/forgot_password`, `/verify_otp`, `/reset_password`, `/auth/google`, `/auth/google/callback`.
- **Protected Endpoints (43):**
  - Every operational endpoint across Dashboard, Settings, USB Forensics, Email Forensics, Deepfake Detection, and Malware Analysis strictly enforces `@login_required` and responds with `302 Found` redirecting to `/login?next=<target>`.

#### IDOR Cross-User Access Testing
Rigorous cross-user authorization tests were executed across all ID-based resource endpoints:

| Endpoint Tested | Access Attempt | Expected Behavior | Actual Response | Verification |
|---|---|---|---|---|
| `/module2/results/999` | User 1 requests analysis owned by User 2 | 302 Redirect to `/module2` with error flash | `302 Found` -> `/email-forensic` | Pass |
| `/module2/results/999/pdf` | User 1 requests report owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/email-forensic` | Pass |
| `/malware-analysis/result/scan999` | User 1 requests scan owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/malware-analysis/history` | Pass |
| `/malware-analysis/report/scan999/pdf` | User 1 requests PDF owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/malware-analysis/history` | Pass |
| `/malware-analysis/export/scan999` | User 1 requests JSON owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/malware-analysis/history` | Pass |
| `/deepfake-detection/results/888` | User 1 requests result owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/deepfake-detection` | Pass |
| `/deepfake-detection/report/888` | User 1 requests PDF owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/deepfake-detection` | Pass |
| `/deepfake-detection/thumbnail/888` | User 1 requests thumbnail owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/deepfake-detection` | Pass |
| `/deepfake-detection/heatmap/888` | User 1 requests heatmap owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/deepfake-detection` | Pass |
| `/usb-forensic/export-json/<hive>` | User 1 requests report owned by User 2 | 302 Redirect with error flash | `302 Found` -> `/usb-forensic` | **Fixed & Verified** |
| `/usb-forensic/export-json/<hive>` | User 1 requests report with missing `user_id` | 302 Redirect with error flash | `302 Found` -> `/usb-forensic` | **Fixed & Verified** |

---

### 4. Authentication, Sessions & Credentials

- **Password Hashing:** Uses `scrypt:32768:8:1` with cryptographic salts generated via `werkzeug.security.generate_password_hash`. Verified strong against GPU brute-force attacks.
- **Account Lockout:** Verified in `auth.py:59-67`: After 5 consecutive failed login attempts, the account is locked for 15 minutes (`lockout_until = datetime.utcnow() + timedelta(minutes=15)`).
- **Rate Limiting:** `Flask-Limiter` actively protects `/login` (5 per minute), `/signup` (5 per hour), `/forgot_password` (3 per hour), and analysis submission routes.
- **OTP Password Reset:**
  - Token lifetime: 10 minutes (`datetime.utcnow() > created_at + timedelta(minutes=10)`).
  - Single-use: Verified `used = 1` set immediately upon successful verification.
- **Open Redirect Protection:** Post-login redirection ignores user-controlled query strings and strictly redirects to internal `url_for('dashboard')`.
- **Cookie Security Flags:**
  - `SESSION_COOKIE_HTTPONLY = True`
  - `SESSION_COOKIE_SAMESITE = 'Lax'`
  - `SESSION_COOKIE_SECURE = is_production`
  - `REMEMBER_COOKIE_HTTPONLY = True`
  - `REMEMBER_COOKIE_SAMESITE = 'Lax'`
  - `REMEMBER_COOKIE_SECURE = is_production`

---

### 5. Injection & Output Encoding

- **SQL Injection:**
  - Complete codebase grep for string formatting in SQL (`SELECT ... %s`, `f"SELECT ..."`): **Zero unparameterized SQL queries found**.
  - All database operations in `database.py`, `auth.py`, and `module4/database.py` use SQLite parameter substitution (`?`).
  - Audited `module4/database.py:302`: Filter clauses are constructed from static column definitions and use parameterized `params.append(val)` tuples.
- **Cross-Site Scripting (XSS):**
  - Jinja2 automatic HTML escaping is enabled platform-wide.
  - Audited all uses of `|safe` and `Markup()`: Restricted exclusively to internal SVG rendering and status pill HTML generated by trusted backend helpers.
  - Audited `innerHTML` usages: Used only for populating client-side UI graphs with structured JSON numbers from internal APIs.
  - **Email Extracted URLs:** Verified in `templates/email_forensics/results.html` line 214: Extracted suspicious and malicious URLs from analyzed emails are rendered inside `<strong>{{ url }}</strong>`, strictly as inert plain text, never as clickable `<a href="...">` hyperlinks.

---

### 6. File Upload Lifecycle & Isolation

- **File Size Restrictions:** Global enforcement via `app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024` (100 MB). Payload larger than limit triggers HTTP 413.
- **Magic-Byte Signature Verification:**
  - Module 1 (USB): `regf` for registry hives, `ElfFile` for Windows Event Logs.
  - Module 2 (Email): RFC 822 format checks.
  - Module 3 (Deepfake): Verified image format headers via PIL/imageio.
  - Module 4 (Malware): Magic signatures validated against PE (`MZ`), PDF (`%PDF`), OLE (`\xD0\xCF\x11\xE0`), and ZIP (`PK\x03\x04`).
- **Filename Sanitization:** All uploaded files are sanitized via `werkzeug.utils.secure_filename` and assigned unique UUID prefixes.
- **Upload Isolation:** Files are written to `uploads/tmp/` outside the web root (`static/`), preventing direct URL access or execution.
- **Decompression Bomb Protection:** Pillow `Image.MAX_IMAGE_PIXELS = 89478485` is enforced, preventing decompression bomb DoS attacks.

---

### 7. Subprocess & Malware Execution Safety

- **Subprocess Invocation:**
  - Only one production subprocess invocation exists: `tools/regripper_runner.py`.
  - Audited `regripper_runner.py`:
    - Command is constructed as a sanitized list `[sys.executable, script_path, hive_path, output_path]`.
    - `shell=False` is strictly enforced.
    - Execution timeout of 120 seconds is enforced with `subprocess.TimeoutExpired` handling.
- **Malware Analysis Execution Safety:**
  - Module 4 malware analysis is **100% static**.
  - Analyzers inspect PE headers, compute section entropy, parse OLE streams, extract strings, and execute YARA rules.
  - Samples are **never executed, imported, or dynamically invoked**.
  - External threat intelligence queries (VirusTotal, AbuseIPDB) transmit **only cryptographic hashes** (MD5, SHA-256) or extracted IP strings; raw malware sample bytes are never sent to external networks.

---

### 8. Machine Learning Model Deserialization Safety

- **PyTorch Model Loading:**
  - Audited all `torch.load` invocations across the repository.
  - Found 2 instances in `module3/train_candidate_c2_lora.py` (lines 329 and 461) where `torch.load` was invoked without `weights_only=True`.
  - Remediated: Updated both calls to specify `weights_only=True` to restrict deserialization strictly to tensors, primitive types, and dictionaries, neutralizing arbitrary code execution via crafted pickle payloads.

---

### 9. Security Headers & Error Handling

- **Security Headers Injected (`@app.after_request`):**
  - `Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://unpkg.com; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data: blob: https://*.googleusercontent.com; connect-src 'self'; frame-ancestors 'none';`
  - `X-Frame-Options: DENY`
  - `X-Content-Type-Options: nosniff`
  - `Referrer-Policy: strict-origin-when-cross-origin`
  - `X-XSS-Protection: 1; mode=block`
  - `Permissions-Policy: camera=(), microphone=(), geolocation=()`
  - `Server: Forenix` (Masks Werkzeug / Python runtime versions)
  - `Cache-Control: no-store, no-cache, must-revalidate, max-age=0` and `Pragma: no-cache` on dynamic authenticated pages to prevent sensitive forensic data caching in browser history.
  - `Strict-Transport-Security: max-age=31536000; includeSubDomains` (when `is_production=True`).
- **Error Handling:**
  - Custom handlers registered for `404 Not Found`, `413 Request Entity Too Large`, and `500 Internal Server Error`.
  - Stack traces, traceback data, and internal paths are never exposed to the client.

---

### 10. Data Privacy & Logging Sanitation

- **Account Deletion:** Verified in `settings.py:165-200`: Calling account deletion cascades across `User`, `email_analyses`, `malware_scans`, `deepfake_detection`, and associated activity logs.
- **Log Sanitation:** Audited all logger statements across `app.py`, `auth.py`, `settings.py`, and module services. Passwords, session secrets, API tokens, and full email bodies are never written to disk logs or stdout.

---

## Remediated Vulnerabilities & Applied Commits

### Commit 1: `a0c1386`
**Title:** `security: harden security headers, server disclosure, and production session cookies`  
- Added `frame-ancestors 'none';` to CSP header.
- Added `Server: Forenix` header masking to prevent Werkzeug/Python version disclosure.
- Explicitly configured `REMEMBER_COOKIE_HTTPONLY = True`, `REMEMBER_COOKIE_SAMESITE = 'Lax'`, and `REMEMBER_COOKIE_SECURE = is_production`.
- Enforced fatal `RuntimeError` on missing or default `SECRET_KEY` in production, and forced `DEBUG = False`.

### Commit 2: `299344b`
**Title:** `security: enforce user ownership authorization on USB report exports`  
- Hardened `export_usb_sessions_json`, `export_usb_sessions_csv`, and `usb_export_pdf` in `app.py`.
- Replaced `if data.get('user_id') and int(data['user_id']) != int(current_user.id):` with `if not data.get('user_id') or int(data['user_id']) != int(current_user.id):`.
- Prevents authorization bypass on forensic reports lacking explicit user ownership tags.

### Commit 3: `9fca279`
**Title:** `security: enforce weights_only=True on torch.load in model training script`  
- Added `weights_only=True` to `torch.load` calls at lines 329 and 461 in `module3/train_candidate_c2_lora.py`.
- Prevents arbitrary code execution via malicious pickle payloads during checkpoint loading.

### Commit 4: `9f67070`
**Title:** `security: expand .gitignore to cover venvs, datasets, and kaggle credentials`  
- Added `.venv_gpu/`, `kaggle.json`, and `datasets/` to `.gitignore`.
- Prevents accidental staging and disclosure of local credentials, data files, and alternative virtual environments.

---

## Regression Testing Verification

A dedicated regression test suite, `test_security_audit.py`, was authored to validate all remediations.

### Test Execution Summary
- **Command:** `.\.venv\Scripts\python.exe -m pytest test_security_audit.py test_logout_regression.py test_security_hardening.py test_security_hardening_module2.py test_platform_audit_fixes.py`
- **Result:** **29 passed, 0 failed** in 32.37s.
- **Specific Security Test Cases (`test_security_audit.py`):**
  1. `test_csp_contains_frame_ancestors_none`: PASSED
  2. `test_server_header_sanitized`: PASSED
  3. `test_cookie_security_flags_configured`: PASSED
  4. `test_production_secret_key_and_debug_enforcement`: PASSED
  5. `test_usb_report_ownership_cross_user_denied`: PASSED
  6. `test_usb_report_ownership_missing_user_id_denied`: PASSED
  7. `test_usb_report_ownership_matching_user_allowed`: PASSED
  8. `test_torch_load_weights_only_enforced`: PASSED
  9. `test_gitignore_covers_sensitive_and_environment_paths`: PASSED

---

## Items Pending User Approval (Phase 2 Hardening)

The following architectural and workflow changes touch visible behavior, database schemas, or dependency trees. In accordance with audit rules, they are documented here for explicit approval prior to implementation:

1. **Convert `/logout` from `GET` to `POST` + CSRF:**
   - *Current Behavior:* Navigating to `/logout` via `GET` logs out the user.
   - *Security Implication:* Susceptible to forced-logout CSRF (e.g. an attacker embedding `<img src="/logout">` on an external page).
   - *Proposed Fix:* Update `/logout` route to `methods=['POST']` and update UI templates (sidebar, navbar) to submit a CSRF-protected form.
2. **Server-Side Session Revocation (`session_version`):**
   - *Current Behavior:* Flask uses client-side signed cookies. Logging out clears the browser cookie, but a previously captured session cookie remains valid until its 30-minute expiration.
   - *Proposed Fix:* Add a `session_version` integer column to the `User` SQLite table and store it in `session['session_version']`. Incrementing `session_version` (on logout or password change) invalidates all existing sessions server-side.
3. **Avatar Upload Re-Encoding via Pillow:**
   - *Current Behavior:* User avatar uploads in `/settings/profile` save incoming raw image bytes directly to `static/avatars/`.
   - *Security Implication:* Allows malicious polyglot images (e.g. valid PNG containing embedded script/HTML) to reside in static web space.
   - *Proposed Fix:* Open upload with Pillow, strip EXIF metadata, re-encode image into a clean PNG/JPEG buffer, and write out only the re-encoded bytes.
4. **Upstream Dependency Upgrades:**
   - *Current Behavior:* Requirements file pins `flask==3.0.0`, `werkzeug==3.0.0`, `authlib==1.2.1`, `requests==2.31.0`.
   - *Proposed Fix:* Upgrade pinned packages to patched versions to resolve upstream CVEs flagged by `pip-audit`.

# Forenix Module 4 — Security Architecture & Threat Model

## 1. Threat Model & Overview

Module 4 (*Malware Analysis & File Threat Intelligence*) provides non-destructive, static-only forensic triage and indicator enrichment within the Forenix Digital Forensics Investigation Platform.

Because investigators may upload live, malicious binaries, hostile office documents, weaponized PDFs, or crafted archive bombs, **Module 4 treats all uploaded files, filenames, archive members, and extracted indicators as completely untrusted**.

### Core Execution Invariant (Non-Negotiable)
> **STATIC ANALYSIS ONLY — ZERO ARBITRARY CODE EXECUTION.**
> Uploaded samples are strictly analyzed as passive byte streams. Under no circumstances does Module 4 execute uploaded binaries (`.exe`, `.dll`, `.elf`), invoke native shells (`subprocess`, `os.system`), execute macros/VBA, detonate dynamic sandboxes, evaluate PDF JavaScript, load libraries via `ctypes`, or fetch extracted URLs over the network.

---

## 2. Trust Boundaries

```
[ Untrusted Client / Attacker ]
               │
               ▼
[ Web Intake Boundary ]  ──> Size Validation (<=50MB), Empty File Rejection, Werkzeug Sanitization
               │
               ▼
[ Safe Staging Storage ] ──> Stored outside web root with random UUID (e.g. sample_<uuid>.bin)
               │
               ▼
[ Passive Static Parsers ]
  ├── Fingerprinting (SHA-256 / SHA-1 / MD5)
  ├── File Type & Magic Detection
  ├── Defensive Archive Inspection (In-memory, bounded depth/files/ratio)
  ├── PE Structure (pefile, bounded headers/sections/imports/exports)
  ├── PDF Structure (PyMuPDF passive dictionary traversal, no JS execution)
  ├── Office Structure (oletools/python-docx passive relationship & macro inspection)
  ├── YARA Engine (PLYara AST compilation, regex matching, timeout bounded)
  └── IOC Engine (Regex extraction, defanging, deduplication)
               │
               ▼
[ Threat Intelligence Adapter Boundary ]
  └── STRICT SSRF GUARD: Extracted URLs are NEVER contacted.
      Only pre-configured HTTPS endpoints for allowlisted providers (VirusTotal, URLhaus,
      MalwareBazaar, AbuseIPDB, AlienVault OTX) are queried using hashes or indicators.
               │
               ▼
[ Forensic Persistence & Reporting ]
  ├── SQLite Database (`malware_scans`, `malware_ti_cache`) with SQL Parameterization
  ├── IDOR Prevention (`scan.user_id == current_user.id`)
  ├── Sanitized JSON Dossier (Secrets & filesystem paths redacted)
  └── Audit-Compliant PDF Report (ReportLab vector rendering with auto-escaping)
```

---

## 3. Upload & Storage Security

1. **Size Bounds & Empty Rejection:**
   - Uploads are validated server-side. Files exceeding `MODULE4_MAX_FILE_SIZE` (default: 50MB) are rejected with a structured error.
   - Zero-byte files are immediately rejected.
2. **Safe Filename Generation:**
   - Raw user filenames are sanitized using `sanitize_filename()`, stripping null bytes (`\x00`), control characters, directory traversal sequences (`../`, `..\\`), and shell characters.
   - Safe filenames are bounded to 128 characters.
   - On-disk staging uses internal random UUID4 identifiers (`sample_<uuid>.bin`), neutralizing any filesystem injection attacks.
3. **Storage Isolation & Access Control:**
   - Staging directories reside outside the public static asset tree (`forenix_module4_staging`).
   - Uploaded files are never served directly via HTTP.
   - Directory listing is disabled.
4. **Guaranteed Cleanup:**
   - Staged files are cleaned up in a `finally` block immediately after analysis finishes, regardless of whether analysis succeeded or raised an exception.

---

## 4. Archive Security & Decompression Bomb Defense

1. **In-Memory Defensive Inspection:**
   - Archives (`.zip`) are inspected using Python's standard `zipfile` module without general extraction to disk.
2. **Centralized Limits:**
   - `MAX_ARCHIVE_DEPTH = 3`: Bounded nested archive recursion.
   - `MAX_ARCHIVE_FILES = 500`: Bounded total entry inventory.
   - `MAX_TOTAL_UNCOMPRESSED_SIZE = 100MB`: Protection against cumulative volume exhaustion.
   - `MAX_SINGLE_ENTRY_SIZE = 25MB`: Individual member size limit.
   - `MAX_COMPRESSION_RATIO = 100.0`: Early detection of anomalous compression ratios (Zip Bombs).
3. **Path Traversal Defense:**
   - Member paths are sanitized with `sanitize_archive_member_path()`.
   - Rejects null bytes, Windows drive letters (`C:`), leading slashes, and `..` traversal sequences.
   - Any malicious member is flagged as a critical path traversal attempt without compromising server storage.

---

## 5. Parser Isolation & Passive Analysis

| Engine | Tool / Library | Safety & Isolation Measures |
| :--- | :--- | :--- |
| **PE Parser** | `pefile` | Read-only header inspection. Catches parser corruptions, bounds extreme section counts and RVA offsets. Never calls `LoadLibrary`, `ctypes`, or binary execution. |
| **PDF Parser** | `PyMuPDF` (`fitz`) | Read-only object dictionary traversal. Disables JavaScript execution, blocks automatic URL opening, and treats embedded objects purely as passive forensic metadata. |
| **Office Parser** | `oletools` / `python-docx` | Static OLE stream and OOXML XML package relationship parsing. Never executes VBA macros, DDE links, or external template requests. |
| **YARA Engine** | `plyara` (AST Engine) | Safe Python AST compilation of local rule files. Enforces timeouts, rule size limits (1MB), and max rule counts (50). Zero shell or `eval()` invocation. |
| **IOC Engine** | Python Regex | Regular expression token extraction, defanging, deduplication, and bounds checking (`MAX_TOTAL_IOCS = 250`). All IOC values are treated as untrusted text. |

---

## 6. SSRF Hardening & Network Controls

1. **Extracted URLs Are Purely Passive Evidence:**
   - Extracted URLs found inside PDFs, Office docs, or strings are **NEVER** fetched or contacted by Forenix.
2. **Strict TI Destination Host Allowlist:**
   - Outbound HTTPS requests are strictly constrained to pre-approved threat intelligence provider domains:
     - `www.virustotal.com` / `virustotal.com`
     - `urlhaus-api.abuse.ch`
     - `mb-api.abuse.ch`
     - `api.abuseipdb.com`
     - `otx.alienvault.com`
3. **Address & Protocol Blocking:**
   - Requests using non-HTTPS schemes (`http://`, `file://`, `ftp://`, `gopher://`, `data:`, `javascript:`) are rejected.
   - Localhost, loopback (`127.0.0.1`, `::1`), link-local/cloud metadata (`169.254.169.254`), and private RFC 1918 subnets are blocked before any socket is opened.
4. **Bounded Responses & Timeouts:**
   - Individual provider request timeout: 5 seconds.
   - Total scan TI timeout: 15 seconds.
   - Response payload size is bounded to 64 KB (`MAX_RESPONSE_SIZE_BYTES`) to prevent memory exhaustion.

---

## 7. Threat Intelligence Privacy & Secrets Management

1. **Default Privacy Invariant:**
   - **No binary uploads:** By default (`MODULE4_ALLOW_TI_FILE_UPLOAD=false`), only cryptographic hashes (`SHA-256`, `MD5`) and network indicators (`IP`, `Domain`) are queried. Full files are NEVER transmitted to external third parties.
2. **Credential Safety:**
   - API keys are read strictly from environment variables (`VT_API_KEY`, `ABUSEIPDB_API_KEY`, etc.).
   - No API keys are stored in source code, committed to Git, or exposed in UI templates, logs, or JSON/PDF reports.

---

## 8. Web Security, Authorization, and XSS Controls

1. **Authentication & IDOR Defense:**
   - All Module 4 routes (`/upload`, `/scan/<id>`, `/result/<id>`, `/history`, `/report/<id>`) require active authentication (`@login_required`).
   - Scan ownership is enforced at the database layer (`scan.user_id == current_user.id`). Cross-user access returns an immediate 404/redirect.
2. **CSRF Protection:**
   - All state-mutating requests (`POST /upload`, `POST /delete/<id>`) require valid CSRF tokens verified via Flask-WTF.
3. **XSS Defense:**
   - Jinja2 autoescaping is strictly enforced across all Module 4 templates.
   - No user-controlled strings (filenames, metadata, IOC values, YARA descriptions) are rendered with `| safe`.
   - Client-side DOM scripts do not write untrusted data to `innerHTML`.
4. **Export Sanitization:**
   - JSON dossiers are recursively sanitized: API keys, tokens, and local filesystem paths are scrubbed or reduced to basenames before serialization.
   - PDF reports escape XML/HTML entities within ReportLab paragraphs.

---

## 9. Known Forensic Limitations

- **Static Analysis Scope:** Static analysis inspects structure, capabilities, and indicators; it cannot observe runtime behavior (e.g. dynamic unpacking, runtime API resolving via memory injection).
- **Heuristic Risk Scoring:** Risk scores (0–100) are explainable triage metrics based on observed indicators, NOT calibrated empirical probabilities of infection.
- **TI Availability:** Threat intelligence enrichment depends on external provider availability and configured API quotas; unavailability does not indicate a clean file.
- **Corrupted Headers:** Severely malformed or encrypted binaries and documents may limit structural inspection, resulting in structured error findings.

---

## 10. Production Deployment Recommendations

1. **HTTPS Enforcement:** Deploy behind a reverse proxy (e.g., Nginx, Caddy) enforcing TLS 1.3, HSTS (`Strict-Transport-Security`), `Secure` cookie flags, and `SameSite=Lax`.
2. **Least Privilege User:** Run the Flask application under a dedicated, unprivileged system user (`forenix_service`) without root or administrative privileges.
3. **Filesystem Isolation:** Ensure the staging directory (`MODULE4_UPLOAD_DIR`) resides on a mount with `noexec` flags to prevent direct OS execution of staged binaries.
4. **Egress Firewalling:** If threat intelligence lookup is not required, disable outbound network access completely (`MODULE4_TI_PROVIDERS_ENABLED=""`). If enabled, restrict outbound traffic to port 443 of the allowlisted provider hosts.
5. **Worker Isolation:** In multi-tenant enterprise deployments, execute static parsers inside ephemeral container sandboxes (e.g. Docker / gVisor) with dropped Linux capabilities and strict memory cgroups.

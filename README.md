# Forenix — Digital Forensics Investigation Platform

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Tests](https://img.shields.io/badge/tests-427%20passed%20%2F%200%20failed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-Proprietary%20%2F%20Educational-orange.svg)]()

**Forenix** is an enterprise-grade modular digital forensics and incident response (DFIR) platform engineered to assist forensic investigators, SOC analysts, and security researchers in parsing, correlating, and evaluating digital evidence across endpoints, network artifacts, synthetic media, and suspicious binaries.

Built around independent, domain-specific forensic engines, Forenix establishes a unified, auditable investigation platform powered by four strict non-negotiable engineering principles:

- **Zero Fabricated Data**: Forenix never outputs synthetic confidence metrics, mock risk scores, or speculative AI assertions. All displayed metrics originate directly from raw, verifiable forensic artifacts.
- **Honest Disclosure of Limitations**: Forensic boundary limits—such as Windows Registry `Last Write Time` mechanics, camera metadata stripping in transit, or threat intel API rate limits—are surfaced transparently directly in the user interface rather than obfuscated.
- **Deterministic & Explainable Evidence Tiers**: Auditable, rule-based evidence tiers (STRONG, MEDIUM, WEAK / INFORMATIONAL) and transparent mathematical models (Platt calibration, adaptive uncertainty bands) are prioritized over opaque black-box models to maintain courtroom and legal defensibility.
- **Consistent Platform-Wide Security**: Enterprise-grade security standards (RBAC, CSRF defense, scrypt password hashing, rate limiting, magic-byte validation, secure temporary memory cleanup, security headers) apply uniformly across every module.

---

## Forensic Modules Overview

| Module | Domain | Primary Capabilities | Status | Test Coverage |
| :--- | :--- | :--- | :--- | :--- |
| **Module 1** | **USB Device Forensics** | Registry hive parsing, EVTX event log correlation, timeline reconstruction, SHA-256 session integrity, ReportLab PDF reports. | **Complete & Operational** | 16 / 16 Passed |
| **Module 2** | **Email Forensics** | RFC 822 / MSG parsing, live SPF/DKIM/DMARC validation, display-name spoofing, typosquatting & homograph detection, attachment risk triage. | **Complete & Operational** | 39 / 39 Passed |
| **Module 3** | **Deepfake Detection** | BlazeFace detection, CLIP ViT-B/16 feature extraction, Platt-calibrated StyleGAN probe, adaptive uncertainty bands, multi-channel C2PA/IPTC provenance, sensitivity heatmaps. | **Complete & Operational** | 60 / 60 Passed |
| **Module 4** | **Static Malware Triage** | Multi-format binary inspection (PE, hardened PDF object-graph walk, Office/OLE, Archives), tiered evidence scoring, YARA rules, threat-intel caching. | **Complete & Operational** | 273 / 273 Passed |
| **Platform** | **Security & Auth** | Werkzeug scrypt hashing, Google OAuth 2.0, OTP email verification, Flask-Limiter abuse prevention, 100-point production audit. | **Complete & Operational** | 39 / 39 Passed |

**Total Verification Suite**: **427 tests passed, 0 failures, 100% pass rate.**

---

## Module 1: USB Device Forensic Analysis

### Problem Addressed
USB storage devices represent a ubiquitous vector for unauthorized data exfiltration, air-gap bridging, and physical malware delivery. Because standard USB connections leave no network traces, investigators must reconstruct historical device interactions from Windows Registry artifacts and Windows Event Log files (`.evtx`).

### Architecture & Implementation Details
- **Registry Extraction**: Automates the extraction of USB artifact keys from Windows `SYSTEM` registry hives using **RegRipper** invoked via controlled, sanitized Python subprocess execution.
- **Regex & Structured Artifact Parsing**: Parses raw RegRipper output using strict regular expressions to extract vendor names, product IDs, serial numbers, friendly names, and registry `Last Write Time` timestamps.
- **Windows Event Log Correlation**: Leverages `python-evtx` to parse native Windows Event Logs across both **Device Configuration** (`Microsoft-Windows-Kernel-PnP/Configuration`, Event IDs 20001/20003) and **Device Management** (`Microsoft-Windows-UserPnp/DeviceInstall`, Event ID 20001) channels.
- **Session Reconstruction & Cryptographic Integrity**: Correlates connect/disconnect event pairs into discrete device sessions. Every reconstructed session generates a unique **SHA-256 integrity hash** derived from device serial number, connect timestamp, and disconnect timestamp for tamper-evident auditability.
- **Rule-Based Anomaly Scoring**: Evaluates USB connection timelines for operational anomalies, including after-hours connections (11:00 PM – 5:00 AM) and rapid reconnection bursts indicative of automated exfiltration scripts.
- **Forensic PDF Dossier**: Generates client-ready, multi-page forensic reports utilizing **ReportLab**, featuring executive summaries, device inventories, chronological session timelines, and anomaly flags.
- **Database Persistence**: Stores analysis sessions in SQLite with built-in hash deduplication to prevent redundant re-parsing of historical evidence.

---

## Module 2: Email Forensic & Phishing Analysis

### Problem Addressed
Phishing, Business Email Compromise (BEC), and credential harvesting campaigns exploit trust by manipulating email headers, spoofing legitimate sender domains, and deploying malicious attachments. Forensic analysts require deterministic, auditable inspection of raw email files (`.eml` and `.msg`) to establish message authenticity and origin.

### Architecture & Implementation Details
- **Multi-Format Ingestion**: Ingests standard RFC 822 (`.eml`) messages via Python's native `email` library and Microsoft Outlook Compound File Binary (`.msg`) messages via `extract-msg`, normalizing headers, body variants, and attachments into a unified internal model.
- **Cryptographic Authentication**: Performs live DNS queries to validate:
  - **SPF (Sender Policy Framework)** via `pyspf` against the client envelope IP.
  - **DKIM (DomainKeys Identified Mail)** via `dkimpy` verifying cryptographic signatures against public keys published in DNS.
  - **DMARC (Domain-based Message Authentication, Reporting, and Conformance)** via `checkdmarc` and `dnspython` validating alignment between `From` header domains and SPF/DKIM authentication domains.
- **Spoofing & Impersonation Engine**:
  - Detects envelope sender vs. `From` address mismatches.
  - Flags display-name spoofing mimicking known high-value executive entities or corporate services.
  - Inspects `Return-Path` and `Reply-To` routing deviations, with specific false-positive exemptions for authorized Email Service Providers (ESPs) like SendGrid, Mailchimp, and Google Workspace.
- **URL & Domain Intelligence**:
  - Extracts all HTML hyperlinks and plaintext URLs, resolving visible anchor text against actual target href destinations using `tldextract`.
  - Computes Levenshtein distance against known high-value brand domains using `rapidfuzz` to detect typosquatting (e.g., `paypa1.com`, `micros0ft.com`).
  - Flags Internationalized Domain Name (IDN) homograph attacks and punycode obfuscation via `idna`.
  - Detects direct IP-literal destinations (`http://192.168.1.50/...`) and newly registered domain thresholds via WHOIS lookup.
- **Attachment Triage**: Evaluates attachment danger using magic-byte file inspection, flagging executable headers (MZ, ELF), macro-enabled formats, double extensions (`invoice.pdf.exe`), and script types.

---

## Module 3: Deepfake Detection & AI Provenance Analysis

### Problem Addressed
The rapid proliferation of synthetic media and generative AI tools creates severe risks of identity fabrication, synthetic biometric spoofing, and manipulated digital evidence. Forenix Module 3 implements an explainable, multi-channel forensic pipeline combining deep neural feature representations, rigorous uncertainty modeling, and digital provenance verification.

```
                           ┌──────────────────────────────────────────────┐
                           │          Uploaded Face Image (In-Memory)     │
                           └──────────────────────┬───────────────────────┘
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 │                                                                 │
                 ▼                                                                 ▼
     ┌───────────────────────┐                                         ┌───────────────────────┐
     │ Multi-Channel Digital │                                         │ Facial Detection &    │
     │      Provenance       │                                         │ Feature Extraction    │
     ├───────────────────────┤                                         ├───────────────────────┤
     │ • C2PA Manifests      │                                         │ • BlazeFace Detector  │
     │ • IPTC/XMP Metadata   │                                         │ • Quality & Blur Filter│
     │ • Generative AI Tags  │                                         │ • Frozen CLIP ViT-B/16│
     │ • Corner Watermarks   │                                         │ • Platt-Calibrated SVM│
     └───────────┬───────────┘                                         └───────────┬───────────┘
                 │                                                                 │
                 │ [PROVENANCE FOUND]                                              │ Calibrated Prob p
                 ▼                                                                 ▼
    ┌─────────────────────────┐                                        ┌───────────────────────┐
    │  AI PROVENANCE FOUND    │                                        │  Adaptive Uncertainty │
    │ (C2PA/Metadata Matched) │                                        │         Bands         │
    └─────────────────────────┘                                        └───────────┬───────────┘
                                                                                   │
                                                   ┌───────────────────────────────┴───────────────────────────────┐
                                                   ▼                               ▼                               ▼
                                            p ≤ p_low                       p_low < p < p_high               p ≥ p_high
                                       ┌─────────────────┐                 ┌─────────────────┐            ┌─────────────────┐
                                       │   NOT FLAGGED   │                 │ UNCERTAIN BAND  │            │ LIKELY SYNTHETIC│
                                       └─────────────────┘                 └─────────────────┘            └─────────────────┘
```

### Forensic Pipeline & Components
1. **Face Detection & Alignment**: Employs Google MediaPipe / BlazeFace to locate and extract facial regions with high precision, standardizing crops to $256 \times 256$ pixels.
2. **Quality & Degradation Assessment**: Calculates input resolution, JPEG quality factor, and Gaussian blur variance. Degraded, low-resolution, or heavily compressed inputs automatically widen decision boundaries to avoid false positives.
3. **Feature Representation**: Uses a frozen **CLIP ViT-B/16** visual backbone (`openai/clip-vit-base-patch16`) to generate robust 512-dimensional semantic embeddings invariant to superficial lighting changes.
4. **Platt-Calibrated Classification**: Evaluates embeddings with a Platt-calibrated StyleGAN support vector classifier, producing a statistically sound posterior probability $p \in [0.0, 1.0]$.
5. **Adaptive 3-Way Uncertainty Boundary**:
   - Baseline thresholds: $p \le 0.8682$ (`NOT FLAGGED`), $0.8682 < p < 0.9156$ (`UNCERTAIN BAND`), $p \ge 0.9156$ (`LIKELY SYNTHETIC`).
   - Dynamically widens the uncertain interval when compression or blur exceeds tolerance thresholds.
6. **Multi-Channel Digital Provenance Engine**:
   - **C2PA Content Credentials**: Parses JUMBF boxes to extract C2PA provenance manifests, verifying assertion stores, claim generators, and signing authorities.
   - **IPTC & XMP Generative Metadata**: Inspects image metadata for generative AI signatures (`DigitalSourceType`, `trainedAlgorithmicMedia`, `SoftwareAgent`, Midjourney, DALL-E, Gemini, Stable Diffusion).
   - **Watermark Template Matching**: Detects synthesized media corner watermarks (e.g. Synthesia, D-ID) via normalized cross-correlation.
   - When generative provenance is established, the overall verdict displays **`AI PROVENANCE FOUND`** with detailed manifest disclosure regardless of classifier score.
7. **Sensitivity Heatmaps**: Computes integrated gradient attribution across the input face crop to produce an explainable sensitivity heatmap highlighting which facial regions (eyes, mouth, skin texture) contributed to the classification.
8. **Zero Raw Retention Contract**: In strict accordance with privacy and forensic integrity standards, the uploaded full-resolution image is processed strictly in memory and **never saved to disk or database**. Forenix retains only forensic metrics, the $256\text{px}$ face thumbnail, and the sensitivity map.

---

## Module 4: Static Malware Triage & Analysis

### Problem Addressed
Security analysts face hundreds of suspicious documents and executables daily. Naive keyword matching across raw file bytes generates catastrophic false-positive rates—for example, benign academic theses or security reports that cite `powershell` or `OpenAction` in page text frequently score 100/100 ("HIGH RISK") under naive scanners. Forenix Module 4 replaces naive heuristics with a hardened, structure-aware triage engine.

### Architecture & Implementation Details
- **Multi-Format Ingestion**: Triage support across Portable Executables (`.exe`, `.dll`, `.sys`), PDF documents (`.pdf`), Office Open XML / OLE compound documents (`.docx`, `.xlsx`, `.pptx`, `.docm`), and compressed archives (`.zip`, `.tar`, `.gz`).
- **Hardened PDF Structural Object-Graph Parser**:
  - Implements a deep object-graph walker utilizing `pikepdf` / `pypdf` that traverses the PDF catalog, dictionary trees, and indirect objects.
  - Distinguishes between actual **executable object structure** (e.g. catalog `/OpenAction`, `/Names /JavaScript`, `/AA` annotation dictionaries, `/Launch` actions) and mere **page text / stream prose**.
  - Completely eliminates false positives where security papers or academic documents discuss malware concepts in prose.
- **PE Header Inspection (`pefile`)**:
  - Parses DOS, PE, and Optional headers.
  - Computes section-by-section Shannon entropy to detect packed or encrypted code (`.upx`, `.vmp`, non-standard sections).
  - Evaluates Import Address Table (IAT) combinations for suspicious capabilities (process injection, keylogging, anti-debugging).
  - Inspects compile timestamps, TLS callbacks, and export tables.
- **Office / Archive Inspection (`oletools`)**:
  - Extracts and analyzes VBA macros using `oletools` (`olevba`), flagging auto-execution entry points (`AutoOpen`, `Document_Open`) combined with suspicious system calls (`Shell`, `WScript.Shell`, `URLDownloadToFile`).
  - Analyzes OOXML relationships for remote template injection and anomalous external targets.
- **Tiered Evidence Scoring Model**:
  Replaces unconstrained additive scoring with a structured, tiered evidence architecture:
  - **STRONG TIER** (Structural, confirmed): Actual `/OpenAction` referencing a `/JS` or `/Launch` object; `/Launch` dictionary with a command target; embedded executable (MZ/ELF magic bytes); macro auto-exec combined with network/process invocation; verified malicious threat-intel verdict; structural YARA rule match.
  - **MEDIUM TIER**: Single structural indicator without trigger (unlinked JavaScript object, macro without auto-exec, anomalous PE section naming, suspicious import combo).
  - **WEAK / INFORMATIONAL TIER** (Zero or minimal capped points): Standard external URLs, producer metadata, page counts. Whole-file entropy is kept as an unscored informational metric to prevent false positives on compressed files.
  - **Category Caps**: Strict mathematical ceilings per category prevent single repetitive indicators from saturating the risk score to 100/100.
- **YARA Signature Matching**: Runs curated YARA rule sets (`malware_rules.yar`, `packer_rules.yar`, `office_rules.yar`) with strict structural condition requirements.
- **Threat Intelligence Integration**:
  - Queries VirusTotal and AlienVault OTX APIs with local SQLite caching (`malware_ti_cache`) to prevent redundant lookups and respect rate limits.
  - Transparently reports `UNAVAILABLE` or `RATE_LIMITED` states without guessing or fabricating consensus verdicts.
- **Reporting**: Generates ReportLab executive PDF dossiers and structured JSON exports for automated ingestion into SIEM / SOAR platforms.

---

## Authentication & Platform Security

Forenix is hardened against OWASP Top 10 vulnerabilities platform-wide:
- **Password Security**: Passwords hashed using Werkzeug `scrypt` (memory-hard, resistant to GPU brute-force attacks) with fallback to `pbkdf2:sha256`.
- **Google OAuth 2.0**: Native single-sign-on integration powered by `Authlib`.
- **Two-Factor OTP Password Reset**: Secure 6-digit one-time token generation with expiration tracking, delivered via SendGrid.
- **Session Protection**: HTTP-only, SameSite=Lax cookie flags, strict session timeout enforcement, and automatic session invalidation upon logout or password change.
- **Brute-Force & Abuse Defense**: Rate limiting enforced by `Flask-Limiter` across authentication routes (`/auth/login`, `/auth/register`, `/auth/reset-password`).
- **Security Headers**: Injected via Flask middleware:
  - `X-Frame-Options: DENY` (Clickjacking mitigation)
  - `X-Content-Type-Options: nosniff` (MIME sniffing prevention)
  - `X-XSS-Protection: 1; mode=block`
  - Strict Content Security Policy (CSP) directives
- **Upload Hardening**: Magic-byte signature verification across all upload endpoints prevents extension-spoofing and polyglot file attacks. Temporary uploads are strictly stored in designated directories and cleaned up immediately after processing.

---

## Technology Stack

| Component | Technologies & Libraries |
| :--- | :--- |
| **Core Framework** | Python 3.10+, Flask, Jinja2, Werkzeug |
| **Database** | SQLite3 with WAL mode, parameterized queries, and foreign-key enforcement |
| **Authentication** | Authlib (OAuth 2.0), SendGrid API, Flask-WTF (CSRF), Flask-Limiter |
| **Module 1 (USB)** | RegRipper (`subprocess`), `python-evtx`, ReportLab |
| **Module 2 (Email)** | `extract-msg`, `pyspf`, `dkimpy`, `checkdmarc`, `dnspython`, `tldextract`, `rapidfuzz`, `idna` |
| **Module 3 (Deepfake)**| PyTorch, Torchvision, MediaPipe / BlazeFace, OpenAI CLIP (`transformers`), OpenCV, scikit-learn, NumPy |
| **Module 4 (Malware)** | `pefile`, `pikepdf`, `pypdf`, `oletools`, `yara-python`, `requests` (VirusTotal / OTX) |
| **Frontend UI** | HTML5, Tailwind CSS, Feather Icons, Chart.js |

---

## Project Structure

```text
Forenix/
├── app.py                         # Flask application server & core routing
├── auth.py                        # Authentication blueprint (Login, Signup, OAuth, OTP)
├── database.py                    # SQLite database schema, initialization, and queries
├── email_service.py               # SendGrid integration for OTP delivery
├── settings.py                    # User account settings, profile updates, and preferences
├── schema.sql                     # Core relational database schema
├── requirements.txt               # Complete Python package requirements
├── .env.example                   # Environment configuration template
│
├── module1/                       # Module 1: USB Device Forensics
│   ├── regripper_runner.py        # Subprocess execution of RegRipper plugins
│   ├── usbstor_parser.py          # USBSTOR registry output regex parser
│   └── adapters/
│       └── event_log_adapter.py   # Windows EVTX correlation engine
│
├── module2/                       # Module 2: Email Forensic Analysis
│   ├── parser.py                  # RFC 822 & Outlook MSG file parser
│   ├── auth_service.py            # SPF, DKIM, DMARC validation service
│   ├── spoofing_service.py        # Display-name & header spoofing detection
│   ├── url_service.py             # Domain mismatch, typosquatting, IDN homograph engine
│   └── attachment_service.py      # Magic-byte attachment risk analyzer
│
├── module3/                       # Module 3: Deepfake Detection & Provenance
│   ├── face_extractor.py          # BlazeFace / MediaPipe face detection & alignment
│   ├── feature_extractor.py       # Frozen CLIP ViT-B/16 embedding extraction
│   ├── detector.py                # Platt-calibrated StyleGAN SVM classifier
│   ├── provenance.py              # C2PA, IPTC/XMP, and watermark matching engine
│   └── heatmap.py                 # Integrated gradient sensitivity map generation
│
├── module4/                       # Module 4: Static Malware Triage
│   ├── triage_manager.py          # Static triage coordinator & pipeline orchestrator
│   ├── scoring_engine.py          # Hardened tiered evidence scoring engine
│   ├── services/
│   │   ├── pe_service.py          # Portable Executable inspection via pefile
│   │   ├── pdf_service.py         # Hardened PDF object-graph walker
│   │   ├── office_service.py      # OLE/VBA macro extraction via oletools
│   │   ├── archive_service.py     # Defensive archive decompression & traversal
│   │   ├── yara_service.py        # YARA rule compiler & scanning service
│   │   └── ti_service.py          # VirusTotal & OTX cache & query manager
│   └── rules/                     # Curated YARA rule collections
│       ├── malware_rules.yar
│       ├── packer_rules.yar
│       └── office_rules.yar
│
├── templates/                     # Jinja2 HTML UI templates
│   ├── app_base.html              # Authenticated dashboard base layout
│   ├── base.html                  # Unauthenticated authentication layout
│   ├── dashboard.html             # Multi-module investigation hub
│   ├── usb_forensic.html          # Module 1 UI
│   ├── email/                     # Module 2 UI templates
│   ├── deepfake/                  # Module 3 UI templates (Upload, Results, Provenance)
│   └── malware/                   # Module 4 UI templates (Upload, Results, History)
│
├── tools/                         # Reporting utilities
│   └── report_generator.py        # ReportLab PDF building logic
│
└── tests/                         # Comprehensive 427-test automated test suite
    ├── test_usb_*.py              # Module 1 test cases
    ├── test_email_*.py            # Module 2 test cases
    ├── test_module3_*.py          # Module 3 test cases
    ├── test_module4_*.py          # Module 4 test cases
    └── test_security_*.py         # Security, auth, and production audit tests
```

---

## Installation & Setup

### 1. Prerequisites
- **Python**: Version 3.10 or 3.11 installed.
- **Git**: Installed and available on your PATH.
- **Hardware (Recommended for Module 3)**: NVIDIA GPU with CUDA support for accelerated CLIP feature extraction (CPU execution is fully supported as fallback).

### 2. Clone the Repository
```bash
git clone https://github.com/sarthakpolshettiwar-alt/Nextrace.git
cd Nextrace
```

### 3. Create & Activate Virtual Environment

**Standard Virtual Environment (CPU / General):**
```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

**Dedicated GPU Environment (if using custom venv, e.g. `C:\envs\forenix_gpu`):**
```powershell
& C:\envs\forenix_gpu\Scripts\Activate.ps1
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables
Copy `.env.example` to `.env` and provide your secrets:
```bash
cp .env.example .env
```

Configure `.env` entries:
```ini
# Flask Security
SECRET_KEY=generate_a_secure_random_64_character_hex_string

# Google OAuth 2.0 (Optional, for SSO)
GOOGLE_CLIENT_ID=your_google_oauth_client_id.apps.googleusercontent.com
GOOGLE_CLIENT_SECRET=your_google_oauth_client_secret

# SendGrid Email (Optional, for 2FA OTP Password Reset)
SENDGRID_API_KEY=SG.your_sendgrid_api_key
SENDER_EMAIL=security@yourdomain.com

# Threat Intelligence APIs (Optional, for Module 4 live queries)
VIRUSTOTAL_API_KEY=your_virustotal_api_key
OTX_API_KEY=your_alienvault_otx_api_key
```

### 6. Run the Application
```bash
python app.py
```
*(Or with explicit environment interpreter)*:
```powershell
& C:\envs\forenix_gpu\Scripts\python.exe app.py
```

Access the web interface at `http://localhost:5000`.

---

## Running Automated Verification Suite

Forenix includes an exhaustive test suite covering all modules, security boundaries, edge cases, and production checkpoints.

```bash
# Run entire test suite across all 4 modules and platform security
pytest tests/ -v
```

**Sample Output**:
```text
======================= 427 passed in 442.25s =======================
Module 1 (USB Forensics)   : 16 passed
Module 2 (Email Forensics) : 39 passed
Module 3 (Deepfake)        : 60 passed
Module 4 (Malware Triage)  : 273 passed
Security & Checkpoints     : 39 passed
Total                      : 427 passed, 0 failed (100% Pass Rate)
```

---

## Ethical & Legal Disclaimer

Forenix is engineered exclusively for authorized incident response, legal digital forensics investigations, academic research, and defensive security auditing.

- **Prohibition on Unauthorized Use**: Analyzing computer systems, extracting registry hives, inspecting private emails, or reverse-engineering software without explicit, documented authorization from the asset owner is strictly prohibited and may violate local and international law (e.g. CFAA in the United States, Computer Misuse Act in the UK, Information Technology Act in India).
- **No Weaponization**: Forenix tools, YARA rules, and detection heuristics are defensive instruments designed to protect systems and identify unauthorized tampering.

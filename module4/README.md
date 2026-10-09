# Forenix Module 4: Malware Analysis & File Threat Intelligence

> **CRITICAL SECURITY TENET: STATIC ANALYSIS ONLY.**
> Uploaded samples are inspected purely as static binary data. Files are **never executed**, detonated, or passed to system command interpreters.

---

## 1. Purpose & Overview
**Module 4 (Malware Analysis & File Threat Intelligence)** is an isolated, enterprise-grade forensic engine designed to inspect suspicious binary samples, documents, and archives without dynamic execution.

The module provides deterministic, auditable evidence extraction including:
- Cryptographic identity generation (**SHA-256**, **SHA-1**, **MD5**)
- Magic-byte signature verification and **Extension Mismatch Detection**
- Defensive **ZIP Archive Inspection** with recursive nested unrolling
- Rigorous **Zip-Bomb / Decompression Bomb** and **Path Traversal** defense
- **Shannon Entropy Analysis** (0.00 – 8.00 bits/byte) to identify compression, packing, and encryption
- **Portable Executable (PE / EXE / DLL) Static Binary Analysis** (Prompt 3):
  - Architecture detection (x86 / 32-bit, x64 / 64-bit, ARM, ARM64)
  - PE header metadata, entry point, and image base derivation
  - Section headers, RWX permission alerts, and per-section Shannon entropy
  - Import directory telemetry and maintainable suspicious API detection
  - Multi-group threat capability correlations (e.g., Process Injection, Downloader/Stager)
  - Export table and resource directory inspection with embedded executable detection
  - Authenticode digital signature directory presence detection
  - Header timestamp extraction with explicit malleability disclosures
  - Appended overlay data detection
- **Adobe PDF Static Document Analysis** (Prompt 4):
  - Document metadata extraction (Title, Author, Subject, Creator, Producer, Creation/Modification dates)
  - Page count, encryption status, and version identification
  - Passive JavaScript detection (/JS and /JavaScript dictionaries)
  - Interactive & structural action inspection (OpenAction, Additional Actions /AA, Launch actions)
  - Embedded file stream enumeration (names, sizes, xref object IDs)
  - External URI / hyperlink indicator extraction (stored as IOCs, ZERO external network requests)
  - Form & XFA dynamic field detection
  - Structural anomaly detection (malformed xrefs, excessive streams, parse errors)
- **Microsoft Office Static Document Analysis** (Prompt 4):
  - Full support for Office Open XML (DOCX, DOCM, XLSX, XLSM, PPTX, PPTM) and legacy OLE (DOC, XLS, PPT)
  - VBA macro detection via `oletools` without code detonation
  - Auto-execution macro indicators (`AutoOpen`, `Workbook_Open`, `Document_Open`, `AutoExec`)
  - Suspicious API primitives in VBA (`PowerShell`, `cmd.exe`, `WScript.Shell`, `CreateObject`, `URLDownloadToFile`, `WinHttp`)
  - OOXML package relationship inspection (`TargetMode="External"`, external template injection detection)
  - Extracted document hyperlinks across Word, Excel, and PowerPoint
  - Embedded OLE objects and embedded PE (`MZ`) binary detection in document streams
  - Dynamic Data Exchange (DDE / DDEAUTO) formula and command indicator detection
- **YARA Static Pattern Detection Engine** (Prompt 4):
  - Organized rule directory (`module4/rules/*.yar`) with modular namespaces
  - Starter rule sets: Suspicious PowerShell, Command Shells, Downloaders, Process Injection strings, Office Auto-Run Macros, PDF JavaScript, PDF Launch Actions, and Embedded Executables
  - Safe, controlled compilation caching and scan execution timeout enforcement (`YARA_TIMEOUT_SECONDS = 10`)
  - Dual-mode engine: native `yara-python` if compiled wheel is available, or pure-Python `plyara` AST parser with recursive descent boolean evaluator (100% zero-eval / zero-exec)
  - Normalized findings output mapped to Forenix risk scoring engine
- Explainable, transparent risk evaluation with full audit trails

---

## 2. Security Model & Defensive Controls
Module 4 enforces strict security constraints to ensure safe operation in incident response environments:

> **FORENSIC SAFETY PRINCIPLE**:
> Module 4 performs static document and pattern analysis and does not execute macros, JavaScript, embedded objects, external URLs or binaries.

1. **No Execution Guarantee**:
   Uploaded files are treated strictly as read-only byte streams. No `os.system`, `subprocess`, `exec`, or shell execution is ever invoked on uploaded content.
2. **Safe Static Document Parsing**:
   PDF and Office files are analyzed statically without launching reader engines or rendering active content. Macros are extracted as passive text streams via `oletools.olevba.VBA_Parser`. PDF streams are inspected through PyMuPDF object dictionaries. Embedded URLs and external relationships are extracted as indicators of compromise (IOCs) and never resolved over the network.
3. **Safe Static PE Parsing**:
   PE parsing is executed strictly via `pefile` in safe mode without code execution or dynamic linking. Malformed headers, corrupted import tables, or invalid RVAs are handled defensively with normalized error findings rather than unhandled exceptions.
4. **Path Traversal Protection**:
   All user-provided filenames are sanitized via `werkzeug.utils.secure_filename` and stripped of control characters, null bytes, and path delimiters. Internal disk staging uses randomized UUID4 tokens (`sample_<uuid>.bin`) in an isolated temporary directory outside the public web root.
5. **Archive Traversal Neutralization**:
   Archive member paths containing `../`, `..\`, absolute roots (`/`, `C:\`), or null bytes are rejected from extraction and flagged as `HIGH_RISK` security violations.
6. **Zip-Bomb & Resource Exhaustion Defense**:
   - `MAX_ARCHIVE_DEPTH = 3`: Bounds nested archive inspection depth.
   - `MAX_ARCHIVE_FILES = 500`: Bounds total member count.
   - `MAX_TOTAL_UNCOMPRESSED_SIZE = 100MB`: Bounds decompressed volume.
   - `MAX_SINGLE_ENTRY_SIZE = 25MB`: Bounds single entry expansion.
   - `MAX_COMPRESSION_RATIO = 100.0x`: Flags extreme compression ratios as decompression bombs.
7. **Memory-Safe Streaming Operations**:
   Fingerprint hashing and Shannon entropy calculations operate in streaming 64KB chunks (`CHUNK_SIZE`). Memory consumption remains constant (< 2KB histogram) regardless of sample size.
8. **Deterministic File Cleanup**:
   Staged temporary files are guaranteed to be unlinked after analysis via `try...finally` cleanup blocks.

---

## 3. Architecture & File Flow

```
HTTP Upload (POST /malware-analysis/upload)
         ↓
Secure Intake & Staging (UUID4 Token, Size & CSRF Check)
         ↓
Streaming Cryptographic Fingerprinting (SHA-256, SHA-1, MD5)
         ↓
Magic-Byte / MIME Signature Inspection (Extension Mismatch Detection)
         ↓
Analyzer Registry Pipeline
  ├── Structure Analyzer (Header validation & MIME conformity)
  ├── Archive Analyzer (Defensive unrolling, tree generation, traversal & bomb defense)
  ├── Entropy Analyzer (Shannon byte-level randomness & forensic interpretation)
  ├── PE Analyzer (Headers, sections, RWX, imports, suspicious APIs, capabilities, resources)
  ├── PDF Analyzer (Metadata, JS, OpenAction, Launch, embedded files, URLs, form/XFA)
  ├── Office Analyzer (VBA macros, auto-run, external rels, hyperlinks, OLE/PE, DDE)
  └── YARA Analyzer (Pattern matching against local rule library with timeout control)
         ↓
Explainable Risk Engine (0-100 Score, Severity Band, Auditable Breakdown)
         ↓
Persistence (SQLite malware_scans table) & Temp Cleanup
         ↓
Render Forensic Dossier (GET /malware-analysis/result/<scan_id>)
```

---

## 4. Directory & Module Structure

```
module4/
├── __init__.py                # Blueprint initialization & factory
├── config.py                  # Module 4 security bounds, thresholds, & limits
├── routes.py                  # Isolated Flask Blueprint routes (/malware-analysis)
├── models/
│   ├── __init__.py
│   ├── finding.py             # Normalized Finding dataclass
│   └── scan_record.py         # SQLite persistence model
├── services/
│   ├── __init__.py
│   ├── intake_service.py      # Upload streaming, staging, & orchestration
│   ├── hashing_service.py     # Streaming SHA-256, SHA-1, MD5 generator
│   ├── file_type_service.py   # Signature verification & mismatch detector
│   ├── archive_service.py     # Safe recursive archive inspector
│   ├── entropy_service.py     # Shannon byte-entropy calculator
│   ├── pe_service.py          # Safe static PE parser, headers, imports, & correlations
│   ├── pdf_service.py         # Safe static PDF structure & indicator extractor
│   ├── office_service.py      # Safe static Office OOXML & OLE inspector
│   ├── yara_service.py        # Local YARA compilation & scanning engine
│   ├── analyzer_registry.py   # Extensible registry for static analyzers
│   └── risk_engine.py         # Auditable, explainable scoring engine
├── analyzers/
│   ├── __init__.py
│   ├── base.py                # BaseAnalyzer abstract interface
│   ├── structure_analyzer.py  # File format & extension mismatch analyzer
│   ├── archive_analyzer.py    # Archive metadata & defensive unrolling analyzer
│   ├── entropy_analyzer.py    # Shannon byte-level randomness analyzer
│   ├── pe_analyzer.py         # PE binary header, imports, & section analyzer
│   ├── pdf_analyzer.py        # PDF document structure & action analyzer
│   ├── office_analyzer.py     # Office OOXML & OLE static analyzer
│   └── yara_analyzer.py       # YARA static pattern analyzer
├── utils/
│   ├── __init__.py
│   ├── security.py            # Path traversal & filename sanitization helpers
│   └── cleanup.py             # Safe filesystem removal utilities
├── rules/
│   ├── README.md              # YARA rule directory documentation & metadata schema
│   ├── suspicious_apis.json   # Configurable suspicious API & correlation knowledge base
│   ├── script_indicators.yar  # YARA rules for PowerShell & shell execution indicators
│   ├── suspicious_files.yar   # YARA rules for downloaders, injection, & embedded executables
│   └── document_threats.yar   # YARA rules for auto-run macros, PDF JS, & PDF Launch
└── templates/
    └── module4/
        ├── upload.html        # Drag-and-drop intake view
        ├── results.html       # Forensic dossier & findings view (PE, PDF, Office, YARA cards)
        └── history.html       # Historical investigation archive
```
- **Correlated Threat Capabilities**: Combines multiple complementary API primitives into cohesive capabilities:
  - *Potential Process Injection Capability* (`VirtualAlloc` + `WriteProcessMemory` + `CreateRemoteThread`)
  - *Potential Downloader / Stager Capability* (Download API + Execution primitive)
  - *Potential Keystroke Logging Capability* (`SetWindowsHookEx` + `GetAsyncKeyState`)
  - *Potential Anti-Debugging Defense* (`IsDebuggerPresent` / `CheckRemoteDebuggerPresent`)
- **Exports**: Total export count and exported symbol names for DLLs and executables.
- **Resources**: Resource type counts and detection of embedded executable binaries (`MZ` header in resource streams).
- **Digital Signatures**: Authenticode data directory detection with clear trust-chain limitation notice.
- **Overlay Detection**: Identifies and quantifies appended data residing beyond the declared end of raw PE sections.

---

## 5. Forensic Honesty & Methodological Disclosures

Module 4 explicitly adheres to Forenix's core forensic integrity rules:
1. **Zero Fabricated Assertions**: All metrics (entropy bits, section offsets, API counts, hashes) are derived directly from the uploaded file's binary stream.
2. **Static Import Limitations**:
   > *"Static PE imports identify available capabilities, not confirmed runtime behavior."*
   Imports indicate what library functions the binary is linked against, not whether those functions are actually invoked or malicious in intent.
3. **PE Timestamp Disclaimer**:
   > *"PE Header Timestamp is metadata only and easily manipulated; it does not represent guaranteed file creation time."*
4. **Signature Verification Limits**:
   > *"Authenticode signature directory presence detected; full root trust-chain validation was not performed."*
   Unsigned binaries are noted as factual evidence, not condemned as malware.
5. **Entropy Interpretation**:
   Elevated entropy (e.g. 7.5+ bits/byte) is reported as evidence of compression, encryption, or packing—not as proof of malicious payload content.

---

## 6. Directory Structure

```text
module4/
├── __init__.py                # Package root & Blueprint export
├── config.py                  # Centralized limits, bounds, and extensions
├── routes.py                  # HTTP controllers (/malware-analysis namespace)
├── database.py                # Isolated SQLite malware_scans table & queries
├── README.md                  # Module documentation & security specification
├── models/
│   ├── __init__.py
│   ├── finding.py             # Standardized Finding schema (Status, Severity, Evidence)
│   └── scan.py                # ScanRecord metadata & persistence model
├── services/
│   ├── __init__.py
│   ├── intake_service.py      # Secure staging, pipeline orchestration, & cleanup
│   ├── fingerprint_service.py # Memory-safe chunked SHA-256, SHA-1, MD5
│   ├── file_type_service.py   # Magic-byte detection & extension mismatch logic
│   ├── archive_service.py     # Defensive recursive ZIP inspection & tree builder
│   ├── entropy_service.py     # Shannon entropy calculation & region capability
│   ├── pe_service.py          # Safe static PE parser, headers, imports, & correlations
│   ├── analyzer_registry.py   # Extensible registry for static analyzers
│   └── risk_engine.py         # Auditable, explainable scoring engine
├── analyzers/
│   ├── __init__.py
│   ├── base.py                # BaseAnalyzer abstract interface
│   ├── structure_analyzer.py  # File format & extension mismatch analyzer
│   ├── archive_analyzer.py    # Archive metadata & defensive unrolling analyzer
│   ├── entropy_analyzer.py    # Shannon byte-level randomness analyzer
│   └── pe_analyzer.py         # PE binary header, imports, & section analyzer
├── utils/
│   ├── __init__.py
│   ├── security.py            # Path traversal & filename sanitization helpers
│   └── cleanup.py             # Safe filesystem removal utilities
├── rules/
│   ├── README.md              # YARA detection rules specification
│   ├── suspicious_apis.json   # Configurable suspicious API & correlation knowledge base
│   ├── suspicious_files.yar   # Starter YARA rules (PowerShell, Downloader, Process Injection)
│   ├── document_threats.yar   # Starter YARA rules (Macros, PDF JS, PDF Launch)
│   └── script_indicators.yar  # Script & shell indicator YARA rules
├── services/
│   ├── ...
│   ├── ioc_service.py         # Dedicated IOC extraction, classification, normalization, & deduplication
│   ├── threat_intel/          # Modular Threat Intelligence framework
│   │   ├── base.py            # BaseTIProvider abstract adapter interface
│   │   ├── cache.py           # SQLite-backed persistent TI lookup cache
│   │   ├── manager.py         # TI query orchestrator, rate limiter, & consensus evaluator
│   │   └── providers/
│   │       ├── virustotal.py   # VirusTotal v3 API adapter
│   │       ├── urlhaus.py      # abuse.ch URLhaus API adapter
│   │       ├── malwarebazaar.py# abuse.ch MalwareBazaar API adapter
│   │       ├── abuseipdb.py    # AbuseIPDB v2 API adapter
│   │       └── otx.py          # AlienVault OTX API adapter
│   └── risk_engine.py         # Explainable Risk Engine, cross-layer evidence correlator, & anti-inflation
├── analyzers/
│   ├── ...
│   └── ioc_analyzer.py        # Pluggable IOC analyzer aggregating all forensic layers
```

---

## 7. HTTP Endpoints
All endpoints require authentication (`@login_required`) and are scoped under `/malware-analysis`:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/malware-analysis/` | Upload landing page & recent scans |
| `POST` | `/malware-analysis/upload` | File intake, static inspection, & dossier redirection |
| `GET` | `/malware-analysis/result/<scan_id>` | Detailed forensic findings dossier |
| `GET` | `/malware-analysis/history` | User's complete historical investigation table |
| `GET` | `/malware-analysis/export/<scan_id>` | Export structured analysis result as JSON |
| `POST` | `/malware-analysis/delete/<scan_id>` | Delete scan record owned by authenticated user |

---

## 8. Threat Intelligence & Explainable Risk Architecture (Prompt 5)

> **CRITICAL FORENSIC MANDATES**:
> 1. *"Threat intelligence is enrichment and does not replace local forensic analysis."*
> 2. *"Risk score is a heuristic triage score and is not a calibrated probability of malware."*

### A. Dedicated IOC Engine
The dedicated IOC Engine (`module4/services/ioc_service.py` & `module4/analyzers/ioc_analyzer.py`) aggregates, normalizes, deduplicates, and classifies indicators across all forensic inspection layers:
- **Supported IOC Types**: `URL`, `DOMAIN`, `IPV4`, `IPV6`, `EMAIL`, `SHA256`, `SHA1`, `MD5`, `FILE_PATH`, `REGISTRY_PATH`, `COMMAND`, `POWERSHELL`, `HASH_OTHER`.
- **Extraction Layers**:
  - PE binaries: embedded strings, imported DLLs/APIs, command invocations, registry paths.
  - PDF documents: `/URI` actions, external hyperlinks, JavaScript snippets, embedded attachment names.
  - Office documents: external package relationships, visible hyperlinks, VBA macro code blocks, DDE formulas.
  - Archives: member file paths, nested executable/script names, internal entry hashes.
  - YARA patterns: matched rule metadata, string hit values, and byte offsets.
  - Raw sample stream: bounded ASCII & UTF-16LE string scanner.
- **Strict Normalization**:
  - URLs: surrounding brackets, quotes, and punctuation stripped; scheme and hostname lowercased; meaningful path and query preserved.
  - Domains: extracted via `tldextract`; validated against numeric sequences or system DLL names; stores full `hostname` and `registered_domain`.
  - IPs: validated with Python's standard `ipaddress` module; canonical compressed text returned; non-IPs rejected.
  - Hashes: exact hexadecimal format and character length validation (MD5=32, SHA1=40, SHA256=64); lowercased.
- **Deduplication & Full Provenance**:
  - Canonical IOC records track `type`, `value`, `occurrences`, and an audit trail of `sources` and `locations`.
  - Never loses provenance when the same indicator appears across multiple analyzers.

### B. Adapter-Based Threat Intelligence Framework
Located in `module4/services/threat_intel/`, the system connects to external reputation services via pluggable adapters:
- **Supported Providers**:
  - `VirusTotalProvider`: Queries file hashes, IPs, domains, and URLs via VirusTotal v3 REST API.
  - `URLhausProvider`: Queries abuse.ch URLhaus for malicious URLs, domains, and payload hashes.
  - `MalwareBazaarProvider`: Queries abuse.ch MalwareBazaar for known malware hashes.
  - `AbuseIPDBProvider`: Queries AbuseIPDB v2 for IP abuse confidence scores.
  - `AlienVaultOTXProvider`: Queries AlienVault Open Threat Exchange for threat pulse telemetry.
- **Privacy & Security Guarantee**:
  - **Zero file upload by default**: Samples are NEVER uploaded to external services. Queries are strictly hash-based or network-indicator-based.
  - **Zero connection to extracted URLs (SSRF protection)**: Extracted URLs are forensic data; the platform NEVER fetches, browses, or connects to extracted URLs.
  - **Server-side keys**: API keys (`VT_API_KEY`, `ABUSEIPDB_API_KEY`, etc.) remain server-side only and are never exposed to clients, templates, or logs.
  - **Graceful degradation**: If no API keys are configured, or if an external provider times out or fails, static analysis completes normally and reports `"Threat Intelligence: Not configured"` or `"Unavailable / Unknown"`.
- **Resilience Controls**:
  - SQLite persistent cache (`malware_ti_cache`) with 24-hour default TTL (`TI_CACHE_TTL_SECONDS`).
  - Strict timeouts: `TI_REQUEST_TIMEOUT_SECONDS = 5s`, `TI_TOTAL_TIMEOUT_SECONDS = 15s`.
  - Max queries per scan: `MAX_TI_LOOKUPS_PER_SCAN = 10`.
  - Bounded response payload reading (capped at 64 KB).

### C. Explainable Risk Engine & Evidence Correlator
Located in `module4/services/risk_engine.py`:
- **Heuristic Scoring (0 – 100)**: Transparent, auditable triage score derived from documented weights in `module4/config.py`.
- **Anti-Inflation & Duplicate Evidence Protection**:
  - Clustered signals (e.g. Process Injection capability) cap individual component API points (`pe_api_cluster_cap`) to prevent score explosion.
  - Category caps (`CATEGORY_CAPS`) limit the maximum contribution of any single category (PE, Document, Archive, IOC, Threat Intel).
- **Severity Mapping**:
  - `0 – 19`: LOW (Clean / Low Risk)
  - `20 – 49`: MODERATE
  - `50 – 74`: SUSPICIOUS
  - `75 – 100`: HIGH RISK
- **Confidence Rating**:
  - Calculated independently (`LOW`, `MEDIUM`, `HIGH`) based on evidence volume, cross-layer corroboration, and absence of contradictory signals.
- **Multi-Provider Consensus & Conflict Handling**:
  - Retains per-provider verdicts (`MALICIOUS`, `SUSPICIOUS`, `CLEAN`, `UNKNOWN`, `UNAVAILABLE`).
  - If providers return contradictory assessments (e.g., one Clean, one Malicious), flags `"Consensus: MIXED"` with explanation `"Providers returned differing assessments."`
- **Dynamic Explanation & Audit Trail**:
  - Generates top primary forensic reasons dynamically from real analysis findings.
  - Stores a comprehensive scoring trail with source, finding, points, rule, reason, and UTC timestamp.

---

## 9. Forensic Workflow, Reporting & UI Layer (Prompt 6)

### A. Intake & Upload Experience (`/malware-analysis/upload`)
- **Supported Formats**: EXE, DLL, PDF, DOCX, DOCM, XLSX, XLSM, PPTX, PPTM, ZIP (displayed via visual badges).
- **Interaction**: Drag-and-drop file intake card, browse selector, file size indicators, and client-side pre-validation (< 50MB).
- **Security Affirmation**: Prominent disclosure: *"Files are analyzed statically using passive forensic techniques. Uploaded content is not directly executed or detonated."*
- **Recent Investigation List**: Quick access to recent user investigations and status indicators.

### B. Scan Status & Progress Telemetry (`/malware-analysis/scan/<scan_id>`)
- **Lifecycle Tracking**: Displays 9 discrete forensic analysis checkpoints:
  1. File Staged & Validated
  2. Cryptographic Fingerprints
  3. Format & Magic Inspection
  4. Shannon Entropy Computed
  5. Specialized Static Dissection
  6. Pattern Signature Evaluation
  7. Threat Intel Enrichment
  8. Risk Assessment Finalized
  9. Forensic Dossier Ready
- **Dynamic Polling & Completion**: Auto-refreshes state and routes directly to `/malware-analysis/result/<scan_id>` upon completion.

### C. Interactive Result Dashboard (`/malware-analysis/result/<scan_id>`)
- **Investigator Action Bar**: Instant access to Download PDF Report, Download JSON, Print Report, and Scan New Sample.
- **Prominent Risk Card**: Visual gauge (0–100), severity badge (`HIGH RISK`, `SUSPICIOUS`, `MODERATE`, `CLEAN`), confidence badge, and dynamic primary reasons.
- **Cryptographic Fingerprints**: Monospace display of SHA-256, SHA-1, MD5 with one-click copy buttons and fallback.
- **Conditional Technical Analysis Cards**:
  - *PE Analysis*: Architecture, Entry Point, Image Base, Subsystem, Section Table (entropy, permissions, RWX alert), Imported APIs, Capabilities.
  - *PDF Analysis*: Metadata, page count, JavaScript detection, Launch actions, embedded files, extracted URLs.
  - *Office Analysis*: Macros detected, VBA modules count, auto-execution indicators, suspicious API primitives, external package relationships, embedded OLE objects.
  - *Archive Analysis*: Entry count, compression ratio, file tree with nested executable/script indicators.
  - *Entropy Analysis*: Metric gauge, byte distribution, and forensic packaging interpretation.
  - *YARA Analysis*: Rules loaded, rules matched, rule metadata, tags, and string hit locations.
- **IOC Explorer & Evidence Drawer**:
  - Type filters (URL, Domain, IPv4, Hashes, Commands, PowerShell).
  - One-click copy with defensive toast confirmation.
  - **Interactive Provenance Drawer (`#iocDrawerModal`)**: Inspects individual IOCs with normalized vs. original values, occurrence count, discovery source layers, byte offsets, and threat intel status.
- **Audit Trail & Filtering**: Full chronological list of deterministic findings with interactive severity filters (`ALL`, `INFO`, `SUSPICIOUS`, `HIGH_RISK`, `ERROR`).
- **Print-Ready Stylesheet**: Dedicated `@media print` CSS cleanly omits navigational chrome, action buttons, and modal overlays for paper records.

### D. Historical Investigation Ledger (`/malware-analysis/history`)
- **User Isolation**: Strictly scopes queries to `user_id == current_user.id`.
- **Full Search**: Substring search on original filename or SHA-256 hash prefix.
- **Faceted Filters**: Status (`COMPLETED`, `QUEUED`, `PROCESSING`, `FAILED`) and Severity (`CLEAN`, `MODERATE`, `SUSPICIOUS`, `HIGH_RISK`).
- **Sorting**: Order by Newest, Oldest, Highest Risk, or Lowest Risk.
- **Pagination**: Server-side pagination controls (Previous, Next, page numbers) with preserved search and filter parameters.

### E. Court-Ready Forensic PDF Report (`/malware-analysis/report/<scan_id>`)
- **Engine**: Built with ReportLab using a custom `NumberedCanvas`.
- **Visual Language**: Running headers with classification banner, dynamic *"Page X of Y"* footers with UTC generation timestamps, and Forenix DFIR palette.
- **Modular Chapters**: Executive summary, risk assessment, file overview, cryptographic fingerprints, applicable technical dissections (PE, PDF, Office, Archive), IOC inventory, and findings audit trail.
- **Legal Disclaimer**: Formally documents heuristic triage limitations and chain of custody notices.

### F. Sanitized JSON Forensic Dossier (`/malware-analysis/report/<scan_id>/json`)
- **Structured Dossier**: Deterministically formatted JSON output for SIEM/SOAR ingestion or external court archive.
- **Security Scrubbing**: Recursively redacts API keys, credentials, and tokens with `[REDACTED_API_SECRET]`; removes internal server filesystem paths.

### G. Access Authorization & Security Controls
- **Strict Ownership Check**: Backend authorization on every route validates `scan.user_id == current_user.id`. Unauthorized access returns 404 or redirect.
- **XSS Output Sanitization**: All untrusted user-supplied filenames, paths, and IOC values are HTML-escaped across all templates and PDF report cells.
- **Zero Execution Invariant**: All operations remain strictly passive and static. Extracted indicators are never fetched over HTTP (zero SSRF).

---

## 10. Final Release Hardening & Verification (Prompt 7)

### A. Execution Invariant Verification
Source code static inspection verifies:
- `subprocess`: 0 production occurrences.
- `os.system`: 0 production occurrences.
- `shell=True`: 0 occurrences.
- `eval()`: 0 production occurrences.
- `exec()`: 0 occurrences.
- Dynamic native DLL loading (`ctypes.cdll`): 0 occurrences.
- Outbound URL fetching of extracted indicators: 0 occurrences.

### B. Security Test Matrix & Verification Coverage
Comprehensive automated security testing covers:
- **Upload Hardening**: Empty files, oversized files, path traversal in filenames (`../../evil.exe`), and extension mismatches.
- **Archive Defenses**: Path traversal member names (`../../evil.exe`, absolute paths, drive letters `C:`), nested archive recursion limits, entry count caps, and anomalous compression ratios (decompression bomb defense).
- **Parser Robustness**: Corrupted and truncated PE, PDF, Office, and ZIP fixtures produce structured error findings without unhandled exceptions or service crashes.
- **SSRF Hardening**: Strict host allowlisting on threat intelligence providers; rejection of loopback (`127.0.0.1`), link-local metadata (`169.254.169.254`), private RFC 1918 subnets, and non-HTTPS schemes.
- **Web & Object Security**: CSRF verification on state-changing endpoints, IDOR verification preventing cross-user report downloads and scan viewing, and template XSS escaping.
- **Sanitized Export**: Automatic recursive redaction of secrets, API keys, and internal server filesystem paths in JSON exports.

### C. Operational Deployment Guidelines
1. **Reverse Proxy & HTTPS**: Deploy behind Nginx or Cloudflare with TLS 1.3, HSTS, `Secure` and `SameSite=Lax` cookies.
2. **Least Privilege**: Execute the application under an unprivileged user (`forenix`) on a filesystem mount with `noexec` on the staging folder.
3. **Environment Secrets**: Provide API keys strictly via environment variables (see `.env.example`).




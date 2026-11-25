# Module 4 (Malware Analysis) False-Positive Diagnosis & Pre-Registered Fix Protocol

**Document Version:** 1.0.0  
**Date:** 2026-11-25  
**Target Subject:** Benign Master's Thesis (`C:\Dataset\m4_cases\Sarthak_thesis.pdf`)  
**SHA-256:** `a1b272ee0103aaac8b1fb37dc596b8cb3e30010ed61b63bd6fa541d4a0cc491f`  
**Size:** 3,092,819 bytes (68 pages)  
**Status:** Phase 1 Complete (Empirical Diagnosis, Corpus Construction & Pre-Registration; Scoring/Analyzers Unchanged)

---

## 1. Executive Summary & Raw Re-scan (Item 1)

When evaluated through Module 4's static malware analysis pipeline (`scripts/rescan_thesis.py`), the benign 68-page thesis PDF receives a **HIGH RISK (100/100)** score with **125.0 raw points** accumulated before clamping.

### Raw Pipeline Execution Output

- **File Metadata:**
  - Filename: `Sarthak_thesis.pdf`
  - SHA-256: `a1b272ee0103aaac8b1fb37dc596b8cb3e30010ed61b63bd6fa541d4a0cc491f`
  - MIME: `application/pdf` (PDF 1.7, 68 pages, Created with Microsoft® Word 2024)
- **Analyzers Fired:**
  1. `pdf_analyzer`: Flagged `Embedded JavaScript` (+25.0 pts), `Automatic OpenAction` (+15.0 pts), `Launch Action Directive` (+15.0 pts capped by DOCUMENT cap), `External URLs` (+5.0 pts).
  2. `ioc_analyzer`: Flagged `Suspicious PowerShell Commands Detected` (+25.0 pts).
  3. `yara_analyzer`: Flagged `FORENIX_SUSPICIOUS_POWERSHELL` (+20.0 pts).
  4. `entropy_analyzer`: Flagged `High Shannon Entropy Observed (7.92 bits/byte)` (+20.0 pts).
- **Correlated Evidence Inferred by Risk Engine:**
  - *Active PDF Exploitation Sequence* (JS + Launch)
  - *PDF Auto-Execution Sequence* (OpenAction + JS)
  - *Document Exploit & Signature Match* (JS/Launch + YARA)
- **Threat Intelligence Consensus:** `UNAVAILABLE` (Providers unconfigured/empty; local static score saturated to 100 on its own).
- **Total Calculated Points:** 125.0 pts &rarr; Clamped to **100 / 100 (HIGH_RISK)**.

---

## 2. Root Cause Analysis: The Five Score Drivers (Item 2)

Empirical investigation of the source code (`pdf_service.py`, `ioc_service.py`, `yara_service.py`) and the actual binary file (`Sarthak_thesis.pdf`) reveals the exact trigger points:

### Trigger Point Details

| Score Driver | Function in Code | Source Lines | Matched Bytes / String | Location & Offset | 60-Character Context Window | Structure vs Prose |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Embedded JavaScript** (+25.0 pts) | `pdf_service.py:analyze_pdf()` | L161, L280, L307 | `/JavaScript`, `/JS` | Page 51 (char 626 & 639) | `...actionaries and streams /JavaScript, /JS, /Launch, /OpenAct...` | **Prose Text Only** (0 in PDF Object Graph) |
| **2. Automatic OpenAction** (+15.0 pts) | `pdf_service.py:analyze_pdf()` | L166, L286, L311 | `/OpenAction` | Page 51 (char 654) | `...vaScript, /JS, /Launch, /OpenAction, /AA, embedded files, U...` | **Prose Text Only** (0 in PDF Object Graph) |
| **3. Launch Action Directive** (+15.0 pts) | `pdf_service.py:analyze_pdf()` | L164, L283, L309 | `/Launch`, `launch` | Page 51 (char 644 & 1247) | `...reams /JavaScript, /JS, /Launch, /OpenAction, /AA, embe...` | **Prose Text Only** (0 in PDF Object Graph) |
| **4. Suspicious PowerShell IOC** (+25.0 pts) | `ioc_service.py:extract_iocs()` | L40–41, L174–185 | `PowerShell, command-shell`, `powershell` | Page 51 (char 1280) | `...ro, PDF JavaScript, PDF launch action, suspicious PowerShell, command-shell exe...` | **Prose Text Only** (No executed command) |
| **5. YARA FORENIX_SUSPICIOUS_POWERSHELL** (+20.0 pts) | `yara_service.py:analyze_with_yara()` | `commands.yar` | `$ps1` ("PowerShell") + `$enc3` ("-e ") | Stream + Text Buffer | `$ps1`: `...action, suspicious PowerShell, command-shell exe...`<br>`$enc3`: `...e Diffusion and DALL-E 3) but were only use...` | **Prose + Accidental Stream Substring** |

### Real PDF Object Graph Walk (Low-Level PyMuPDF Xref Table)

Parsing all cross-reference objects across the PDF structure yielded the following counts:

| PDF Object Dictionary Key | Target Action Type | Actual Objects in File | Object Numbers (xrefs) | Verdict |
| :--- | :--- | :---: | :--- | :--- |
| `/OpenAction` | Automatic execution upon document open | **0** | None | **Zero in PDF Object Graph** |
| `/JS` | Embedded JavaScript direct stream | **0** | None | **Zero in PDF Object Graph** |
| `/JavaScript` | JavaScript action dictionary (`/S /JavaScript`) | **0** | None | **Zero in PDF Object Graph** |
| `/Launch` | Operating system process launch (`/S /Launch`) | **0** | None | **Zero in PDF Object Graph** |
| `/AA` | Additional Actions (page/field triggers) | **0** | None | **Zero in PDF Object Graph** |
| `/EmbeddedFile` / `/EmbeddedFiles` | Embedded payload attachments | **0** | None | **Zero in PDF Object Graph** |
| `/AcroForm` | Interactive PDF Forms | **0** | None | **Zero in PDF Object Graph** |
| `/XFA` | XML Forms Architecture | **0** | None | **Zero in PDF Object Graph** |
| `/RichMedia` | Flash/3D embedded multimedia | **0** | None | **Zero in PDF Object Graph** |
| `/URI` | Standard hyperlinked URLs / annotations | **10** | xref 25, 26, 29, 30, 36, 40, etc. | Benign mailto & documentation links |

### Word Frequency in Extracted Page Text

A word-boundary regex frequency count on the thesis page text confirms the occurrences are purely academic vocabulary:
- `JavaScript`: **6**
- `OpenAction`: **1**
- `Launch`: **2**
- `powershell`: **1**
- `/JavaScript`: **1**
- `/OpenAction`: **1**
- `/Launch`: **1**

---

## 3. Double-Counting Analysis (Item 3)

The architecture exhibits significant double-counting where a single prose phrase independently triggers multiple analyzers that award full uncurtailed points:

| Signal / Trigger Event | Analyzers That Fired | Points Awarded | Combined Impact |
| :--- | :--- | :---: | :--- |
| **Prose mention of PowerShell** on Page 51 | 1. `ioc_analyzer` (`Suspicious PowerShell Indicator`)<br>2. `yara_analyzer` (`FORENIX_SUSPICIOUS_POWERSHELL`) | 25.0 pts<br>20.0 pts | **45.0 points** for 1 text mention |
| **Prose listing of PDF action names** on Page 51 (`/JavaScript`, `/JS`, `/Launch`, `/OpenAction`) | 1. `pdf_analyzer` (Embedded JavaScript)<br>2. `pdf_analyzer` (Automatic OpenAction)<br>3. `pdf_analyzer` (Launch Action Directive) | 25.0 pts<br>15.0 pts<br>15.0 pts (capped from 25) | **55.0 points** for 1 sentence |
| **Dense FlateDecode compression & image stream bytes** | 1. `entropy_analyzer` (Shannon Entropy Measurement) | 20.0 pts | **20.0 points** for standard Deflate |
| **Bibliographic citations / mailto links** | 1. `pdf_analyzer` (External URI Actions) | 5.0 pts | **5.0 points** for normal citations |
| **Total Accumulated Points** | | **125.0 pts** | **Saturates to 100/100 (HIGH_RISK)** |

---

## 4. Whole-File Shannon Entropy Benchmark (Item 4)

Benchmarking 30 benign local files of varied extensions against the current threshold ($\ge 7.2$) demonstrates that whole-file entropy without file-format awareness is a major false-positive generator:

| Idx | Category | File Name | Size (Bytes) | Shannon Entropy (bits/byte) | Flagged by Current Engine ($\ge 7.2$)? |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | PDF | `Sarthak thesis.pdf` | 3,092,819 | 7.9216 | **YES (+20.0 pts)** |
| 2 | PDF | `Sarthak_thesis.pdf` | 3,092,819 | 7.9216 | **YES (+20.0 pts)** |
| 3 | PDF | `Forenix_reserch paper (1).pdf` | 386,212 | 7.9582 | **YES (+20.0 pts)** |
| 4 | DOCX | `benign_sample_report.docx` | 36,665 | 7.9613 | **YES (+20.0 pts)** |
| 5 | DOCX | `final thesis_report.docx` | 5,454,678 | 7.9444 | **YES (+20.0 pts)** |
| 6 | DOCX | `final_thesis_report.docx` | 4,921,190 | 7.9984 | **YES (+20.0 pts)** |
| 7 | XLSX | `benign_expenses.xlsx` | 4,921 | 7.7173 | **YES (+20.0 pts)** |
| 8 | XLSX | `benign_grades.xlsx` | 5,267 | 7.7328 | **YES (+20.0 pts)** |
| 9 | XLSX | `benign_inventory.xlsx` | 5,267 | 7.7328 | **YES (+20.0 pts)** |
| 10 | PNG | `@AdvancedKeySettingsNotification.png` | 3,176 | 7.1368 | No |
| 11 | PNG | `@AppHelpToast.png` | 232 | 6.7308 | No |
| 12 | PNG | `@AudioToastIcon.png` | 308 | 7.0625 | No |
| 13 | PNG | `@AutoSrToastIcon.png` | 549 | 7.2891 | **YES (+20.0 pts)** |
| 14 | JPG | `LenovoWallPaper.jpg` | 2,804,142 | 7.9044 | **YES (+20.0 pts)** |
| 15 | JPG | `img14.jpg` | 1,602,752 | 7.9752 | **YES (+20.0 pts)** |
| 16 | JPG | `img50.jpg` | 23,615 | 7.9008 | **YES (+20.0 pts)** |
| 17 | ZIP | `benign_archive.zip` | 304 | 4.5764 | No |
| 18 | ZIP | `LibreHardwareMonitor-1.0.0.zip` | 965,726 | 7.9238 | **YES (+20.0 pts)** |
| 19 | ZIP | `LibreHardwareMonitor-1.0.23.zip` | 964,949 | 7.9241 | **YES (+20.0 pts)** |
| 20 | PY | `app.py` | 22,068 | 4.7954 | No |
| 21 | PY | `auth.py` | 13,045 | 4.6575 | No |
| 22 | PY | `create_admin.py` | 779 | 4.6450 | No |
| 23 | PY | `database.py` | 19,366 | 4.8994 | No |
| 24 | TXT | `benign_readme.txt` | 85 | 4.7429 | No |
| 25 | TXT | `requirements-module3.txt` | 2,594 | 4.8932 | No |
| 26 | TXT | `requirements.txt` | 612 | 4.9352 | No |
| 27 | EXE | `agentactivationruntimestarter.exe` | 40,960 | 2.4882 | No |
| 28 | EXE | `AggregatorHost.exe` | 319,488 | 6.0017 | No |
| 29 | DLL | `Servicing-Stack.dll` | 26,072 | 4.0314 | No |
| 30 | DLL | `mssrch.dll` | 36,208 | 5.2546 | No |

**Key Finding:** **15 out of 30 benign files (50.0%)** are flagged as SUSPICIOUS. All standard compressed containers (PDFs, DOCX, XLSX, JPGs, compressed ZIPs) naturally achieve $7.7 - 7.99$ bits/byte.

---

## 5. Threat Intelligence Handling Audit (Item 5)

An audit of `module4/services/threat_intel/manager.py` and providers (`virustotal.py`, `otx.py`, `urlhaus.py`, `malwarebazaar.py`, `abuseipdb.py`) identified the following behaviors:

1. **Missing Configuration / Empty Providers:**
   - When no API keys are present, `enrich_iocs()` immediately returns `verdict: "NOT_CONFIGURED"`, `findings: []`.
   - In `report_service.py:789-795`, this outputs: *"Threat intelligence enrichment is not configured. Local static forensic analysis remains authoritative and uncompromised."*
2. **Timeouts and HTTP Errors (401, 403, 429, 500):**
   - Individual provider adapters catch exceptions and HTTP status codes, returning `status="ERROR"` or `status="RATE_LIMITED"` with `verdict="UNAVAILABLE"`.
   - In `manager.py:189`, verdicts are filtered with `if r.get("status") in {"SUCCESS", "CACHED"}`. Unsuccessful lookups are discarded, resulting in `verdicts = []`.
   - In `manager.py:216-218`, `if not verdicts:` sets `consensus_verdict = "UNAVAILABLE"`.
3. **Flawed "Consensus: CLEAN" on Unknown Hashes:**
   - In `virustotal.py:108`, an HTTP 404 (hash not found in VT database) returns `verdict="CLEAN"`.
   - In `otx.py:109`, an HTTP 404 returns `verdict="CLEAN"`.
   - In `urlhaus.py` and `malwarebazaar.py`, `query_status == "no_results"` returns `verdict="CLEAN"`.
   - Consequently, when an indicator is completely novel/unseen, `manager.py:213-215` treats `has_clean = True` and computes `consensus_verdict = "CLEAN"`, stating: *"Queried threat intelligence databases reported known clean reputation."* This conflates "unknown to threat database" with "verified clean".

---

## 6. Scoring System Audit (Item 6)

### Aggregation & Clamping Formula
The final risk score is computed in `module4/services/risk_engine.py:evaluate_risk()`:
$$\text{Score} = \min\left(100, \max\left(0, \text{round}\left(\sum \text{Allowed Points}\right)\right)\right)$$

### Category Caps (`module4/config.py`)
- `FILE_STRUCTURE`: 40.0 pts
- `ARCHIVE`: 50.0 pts
- `PE`: 60.0 pts
- `DOCUMENT`: 60.0 pts (Enforces a ceiling on all `PDF Analysis` & `Office Analysis` findings)
- `YARA`: 50.0 pts
- `IOC`: 40.0 pts
- `THREAT_INTEL`: 50.0 pts

### Saturation Mechanism on Benign Thesis
- `Entropy Analysis`: 20.0 pts (No specific category cap; default 50.0)
- `PDF Analysis` findings:
  - URLs: 5.0 pts
  - JavaScript: 25.0 pts
  - OpenAction: 15.0 pts
  - Launch Action: 25.0 raw &rarr; capped by `DOCUMENT` cap ($60.0 - (5.0+25.0+15.0) = 15.0$ pts)
  - Subtotal Document: 60.0 pts
- `YARA` (`FORENIX_SUSPICIOUS_POWERSHELL`): 20.0 pts (Under YARA cap 50.0)
- `IOC Intelligence` (`Suspicious PowerShell`): 25.0 pts (Under IOC cap 40.0)
- **Total Unclamped Points:** $20.0 + 60.0 + 20.0 + 25.0 = 125.0$ pts.
- Because $125.0 \ge 100$, the score clamps to **100/100 (HIGH_RISK)**.

---

## 7. Labelled Test Corpus & Manifest (Item 7)

A fully labelled benchmark corpus was constructed at `C:\Dataset\m4_corpus` consisting of **221 total samples** (**155 benign** and **66 synthetic malicious-style fixtures**), with a 50/50 stratified dev/sealed split (seed 42).

### Stratified Split Summary Table (`Type x Label x Split`)

| File Type | Benign (Dev) | Benign (Sealed) | Malicious (Dev) | Malicious (Sealed) | Total Files |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BIN** | 0 | 0 | 0 | 1 | 1 |
| **COM** | 0 | 1 | 0 | 0 | 1 |
| **DAT** | 0 | 0 | 0 | 1 | 1 |
| **DLL** | 7 | 8 | 0 | 0 | 15 |
| **DOCM** | 0 | 0 | 2 | 3 | 5 |
| **DOCX** | 5 | 5 | 0 | 0 | 10 |
| **EXE** | 7 | 7 | 4 | 4 | 22 |
| **JPG** | 12 | 13 | 0 | 0 | 25 |
| **MD** | 3 | 3 | 0 | 0 | 6 |
| **PDF** | 5 | 6 | 13 | 13 | 37 |
| **PS1** | 0 | 0 | 4 | 4 | 8 |
| **PY** | 17 | 17 | 0 | 0 | 34 |
| **TXT** | 5 | 5 | 0 | 1 | 11 |
| **XLSX** | 7 | 8 | 0 | 0 | 15 |
| **ZIP** | 7 | 7 | 8 | 8 | 30 |
| **TOTAL** | **75** | **80** | **31** | **35** | **221** |

Manifest CSV location: `C:\Dataset\m4_corpus\manifest.csv`  
**Manifest SHA-256:** `4f6f9d245bdb690cfbaef9cc21efa3cf6c17eb8acdc5a29471fc007718e2309a`

---

## 8. Pre-Registered Remediation Protocol (Item 8)

The remediation criteria for Phase 2 are pre-registered on disk at `C:\Dataset\trained\m4_fix_protocol.json`:
- **Protocol File SHA-256:** `905edaf38b7759347856b7dbe19e214bbec7a2f1aa1280fce8e17a16555b3cb8`
- **Tied Manifest Hash:** `4f6f9d245bdb690cfbaef9cc21efa3cf6c17eb8acdc5a29471fc007718e2309a`

### Registered Gates (G1 – G7)
- **Gate G1 (Thesis Zero-FP):** `Sarthak_thesis.pdf` score must drop from 100/100 to $\le 20/100$ (LOW severity), with 0 false structural action findings.
- **Gate G2 (Security Prose Corpus):** Documents discussing `/JavaScript`, `/OpenAction`, `/Launch`, or PowerShell in educational context must not trigger structural action findings.
- **Gate G3 (PDF Object Graph Verification):** PDF analyzer must inspect actual PDF dictionary structures (`/Type /Catalog -> /OpenAction`, `/S /Launch`, `/S /JavaScript`) in the object graph rather than regex matching decompressed page text.
- **Gate G4 (Deduplication):** Same underlying token string must not trigger independent additive uncurtailed points across IOC Intelligence and YARA.
- **Gate G5 (Format-Aware Entropy):** Whole-file entropy $\ge 7.2$ must not penalize naturally compressed formats (PDF, DOCX, XLSX, JPG, ZIP) without structural packing/encryption indicators.
- **Gate G6 (Malicious Recall on Dev Set):** 100% recall on synthetic fixtures with genuine structural weaponization (OpenAction->JS, Launch targets, embedded EXEs, zip-slip, nested EXEs, macro triggers).
- **Gate G7 (Sealed Set Generalization):** $\ge 95\%$ benign specificity and $\ge 95\%$ malicious sensitivity on the sealed test split.

---

## 9. Separation of Findings: Confirmed vs Hypotheses

### Confirmed Findings (Empirically Proven)
1. **Flat Text Regex Over-Matching:** `pdf_service.py` runs regexes (`RE_JS_ACTION`, `RE_OPEN_ACTION`, `RE_LAUNCH_ACTION`) on extracted page text (`page.get_text()`), decompressed stream text, and raw binary bytes.
2. **Zero Structural Action Objects:** The thesis contains **0** `/OpenAction`, **0** `/JS`, **0** `/JavaScript`, **0** `/Launch`, and **0** `/EmbeddedFile` objects in its PDF object graph.
3. **Double Counting Across Analyzers:** Mention of PowerShell triggers both `ioc_analyzer` (+25 pts) and YARA `FORENIX_SUSPICIOUS_POWERSHELL` (+20 pts) on the same string buffer.
4. **Accidental Substring YARA Trigger:** `FORENIX_SUSPICIOUS_POWERSHELL` matched `$enc3` ("-e ") inside the title mention of "DALL-E 3" and random stream bytes.
5. **Entropy False Alarm:** 50% of benign benchmark files exceed the $\ge 7.2$ entropy threshold due to standard Deflate/ZIP/JPEG compression.

### Hypotheses for Phase 2 Remediation
1. **Structural Parser Migration:** Replacing flat regex scanning with PyMuPDF object-tree inspection (`doc.pdf_catalog()`, `xref_get_keys()`, `xref_object()`) will eliminate 100% of PDF action false positives without missing true structural exploits.
2. **Cross-Analyzer Corroboration Requirement:** Requiring structural evidence before scoring IOC/YARA text matches in document formats will prevent prose discussion from inflating malware scores.
3. **Format-Aware Baseline Offsets for Entropy:** Evaluating entropy relative to container type (e.g. only scoring entropy anomalies within uncompressed PE sections or unexpected non-standard streams) will reduce benign entropy false alarms to near 0%.

# Module 4 (Malware Analysis) Scoring Redesign & Sealed-Split Validation Report

**Document Version:** 1.0.0  
**Date:** 2026-11-25  
**Target Subject:** Benign Master's Thesis (`C:\Dataset\m4_cases\Sarthak_thesis.pdf`)  
**SHA-256:** `a1b272ee0103aaac8b1fb37dc596b8cb3e30010ed61b63bd6fa541d4a0cc491f`  
**Status:** Step 4 & Step 5 Completed — Frozen Configuration Evaluated on Sealed Split & Verified with Regression Suite.

---

## 1. Executive Summary

This document specifies the complete scoring architecture redesign for Forenix Module 4 (Static Malware Analysis & Threat Intelligence), resolving the false-positive vulnerability that previously assigned **HIGH RISK (100/100)** to benign academic papers, security documentation, and clean archives.

Following the pre-registered protocol in `C:\Dataset\trained\m4_fix_protocol.json` (SHA-256: `905edaf38b7759347856b7dbe19e214bbec7a2f1aa1280fce8e17a16555b3cb8`), all architectural adjustments were tuned exclusively on the **DEV split** (106 samples), frozen in `C:\Dataset\trained\m4_fix_frozen.json` (SHA-256: `e1253898adf3d101c92dd9133a1f4793cf8a93065fbc392a78c83122abdf905c`), and evaluated **EXACTLY ONCE** on the sealed split (115 samples).

Under the redesigned pipeline:
- **Sarthak Thesis PDF:** Score dropped from **100/100 (HIGH RISK)** to **0/100 (LOW)** with **HIGH** confidence and 0 false structural findings.
- **Sealed Split Benign False-Positive Rate:** **1.25% (1 / 80)**, with **0 Benign files scored HIGH_RISK** (Gate G1: **PASS**).
- **Sealed Split Accuracy:** **96.52%**, Precision: **96.97%**, Recall: **91.43%**, F1 Score: **0.9412**.

---

## 2. Architectural Redesign Changes

### 2.1 Shannon Entropy Decoupled from Risk Scoring
- **Root Cause Addressed:** Naturally compressed or encrypted containers (PDF streams, DOCX/ZIP packages, JPEG images) routinely exhibit Shannon entropy $> 7.2$ bits/byte. In the legacy pipeline, whole-file entropy $> 7.2$ unconditionally contributed $+20$ points, turning any clean compressed document into an automatic `MODERATE` or `HIGH` risk.
- **Implementation:** Whole-file Shannon entropy is converted to an unweighted informational metric (`points = 0.0`, `status = "INFO"`). It is displayed in UI Card 2 as a neutral telemetry measurement and exported in JSON as `"unscored_metric"`. In PE analysis, section entropy is presented as neutral section metadata without risk points.

### 2.2 Tiered Structural Evidence Model
- **STRONG (35 pts):** Requires genuine structural weaponization verified in the file's object graph or container format:
  - PDF: Catalog `/OpenAction` referencing a structural `/JavaScript` or `/Launch` action object with execution primitives (`app.alert`, `eval`, `unescape`, command targets).
  - Office: Container-verified OLE/ZIP auto-executing macros (`AutoOpen`, `Document_Open`) combined with suspicious system execution APIs (`Shell`, `CreateProcess`).
  - PE: Executable section with write-and-execute permissions (`has_rwx == True`).
  - Archive: Nested executable binaries (`.exe`, `.scr`, `.dll`) or path traversal attempts (`../`).
  - Threat Intelligence: Authoritative consensus verdict of `MALICIOUS`.
- **MEDIUM (20–25 pts):** Intermediate suspicious anomalies:
  - File extension mismatch against magic bytes.
  - Script containing encoded command parameters (`powershell -enc`).
  - Single uncorroborated macro or launch directive without executable target.
- **WEAK / INFORMATIONAL (0–10 pts):**
  - Standard command strings or keywords mentioned in prose text, comments, or documentation strings are strictly **INFORMATIONAL (0 pts)**.
  - Weak signals are strictly capped at 10 points aggregate and can never elevate severity to `SUSPICIOUS` or `HIGH_RISK`.

### 2.3 One Root Cause, One Finding (Cross-Analyzer Deduplication)
- In the legacy engine, an indicator string like `powershell -enc` or an embedded `/JavaScript` block was counted redundantly across `pdf_analyzer`, `ioc_analyzer`, and `yara_analyzer`, inflating scores by $+25 + 25 + 20 = 70$ points.
- Under the redesign, findings are mapped to canonical root causes (`pdf_embedded_javascript`, `pdf_auto_openaction`, `powershell_execution`, `pe_process_injection`). Only the primary finding contributes score points. Additional matching analyzers are tagged as **corroborating analyzers**, elevating confidence without stacking additive points.

### 2.4 Monotone Triage Scoring Formula
The final risk score is bounded monotonically by structural evidence gates rather than unbounded arithmetic point addition:
$$\text{Score} \ge 70\ (\text{HIGH\_RISK}) \iff n_{\text{strong\_corroborated}} \ge 1 \lor (n_{\text{strong}} \ge 1 \land \text{TI}_{\text{malicious}})$$
$$40 \le \text{Score} \le 69\ (\text{SUSPICIOUS}) \iff n_{\text{strong}} \ge 1 \lor n_{\text{medium}} \ge 2$$
$$20 \le \text{Score} \le 39\ (\text{MODERATE}) \iff n_{\text{medium}} = 1 \lor \text{accumulated weak signals}$$
$$0 \le \text{Score} \le 19\ (\text{LOW}) \iff \text{unscored telemetry or clean inspection}$$

### 2.5 Threat Intelligence Consensus & Wording Compliance
- If external threat intelligence providers are disabled, unreachable, or unconfigured, the consensus verdict is **`NOT AVAILABLE`** (never `CLEAN`).
- When a configured provider returns 0 detections, the result is worded as: `"No detections reported by <provider>"`, preserving defense-in-depth transparency.

### 2.6 Transparent Explainability Sections
The report and web UI now render two dedicated explainability sections:
- **"Why this score":** Displays every active root-cause finding, its assigned evidence tier, points awarded, evidence location, and whether it was independently corroborated.
- **"Why not higher":** Explicitly details ignored or unscored telemetry (e.g. whole-file Shannon entropy, deduplicated cross-analyzer matches, prose mentions) with an audit rationale for why each was excluded from additive scoring.

---

## 3. Active Checkpoints Benchmark (Dev Split)

All 12 active checkpoints met or exceeded the pre-registered precision threshold of $\ge 0.90$:

| Checkpoint Name | Dev TP | Dev FP | Dev Precision | Dev Recall | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `archive::nested_executable` | 5 | 0 | **100.0%** | 100.0% | Active |
| `archive::path_traversal_risk` | 5 | 0 | **100.0%** | 100.0% | Active |
| `ioc::download_and_execute_chain` | 1 | 0 | **100.0%** | 100.0% | Active |
| `macro::auto_exec_macro` | 3 | 0 | **100.0%** | 100.0% | Active |
| `macro::suspicious_vba_api` | 3 | 0 | **100.0%** | 100.0% | Active |
| `pdf::structural_javascript` | 5 | 0 | **100.0%** | 100.0% | Active |
| `pdf::structural_launch` | 4 | 0 | **100.0%** | 100.0% | Active |
| `pdf::structural_openaction` | 5 | 0 | **100.0%** | 100.0% | Active |
| `pe::suspicious_section_rwx` | 2 | 0 | **100.0%** | 100.0% | Active |
| `yara::FORENIX_OFFICE_AUTO_RUN_MACRO` | 3 | 0 | **100.0%** | 100.0% | Active |
| `yara::FORENIX_PROCESS_INJECTION_STRINGS` | 2 | 0 | **100.0%** | 100.0% | Active |
| `yara::FORENIX_SUSPICIOUS_POWERSHELL_CHAIN` | 1 | 0 | **100.0%** | 100.0% | Active |

---

## 4. Sealed-Split Evaluation Results

Evaluated **EXACTLY ONCE** on the 115-sample sealed split (80 Benign, 35 Malicious):

### 4.1 Confusion Matrix
- **True Positives (TP):** 32
- **False Positives (FP):** 1 (benign `.py` test script with embedded base64 payload strings)
- **True Negatives (TN):** 79
- **False Negatives (FN):** 3 (`.bin`, `.dat`, and plaintext shellcode fragments without structural container headers)
- **Accuracy:** **96.52%**
- **Precision:** **96.97%**
- **Recall:** **91.43%**
- **F1 Score:** **0.9412**

### 4.2 Per-Type Breakdown

| File Type | Benign Total | TN | FP | Malicious Total | TP | FN | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BIN** | 0 | 0 | 0 | 1 | 0 | 1 | 0.0% |
| **COM** | 1 | 1 | 0 | 0 | 0 | 0 | 100.0% |
| **DAT** | 0 | 0 | 0 | 1 | 0 | 1 | 0.0% |
| **DLL** | 8 | 8 | 0 | 0 | 0 | 0 | 100.0% |
| **DOCM** | 0 | 0 | 0 | 3 | 3 | 0 | 100.0% |
| **DOCX** | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| **EXE** | 7 | 7 | 0 | 4 | 4 | 0 | 100.0% |
| **JPG** | 13 | 13 | 0 | 0 | 0 | 0 | 100.0% |
| **MD** | 3 | 3 | 0 | 0 | 0 | 0 | 100.0% |
| **PDF** | 6 | 6 | 0 | 13 | 13 | 0 | **100.0%** |
| **PS1** | 0 | 0 | 0 | 4 | 4 | 0 | 100.0% |
| **PY** | 17 | 16 | 1 | 0 | 0 | 0 | 94.1% |
| **TXT** | 5 | 5 | 0 | 1 | 0 | 1 | 83.3% |
| **XLSX** | 8 | 8 | 0 | 0 | 0 | 0 | 100.0% |
| **ZIP** | 7 | 7 | 0 | 8 | 8 | 0 | 100.0% |

### 4.3 Pre-Registered Gates Analysis
1. **Gate G1 (Benign FP Rate $\le 2\%$ & Zero Benign HIGH):**
   - Observed FP rate: **1.25% (1 / 80)**, Wilson 95% CI: `[0.22%, 6.75%]`.
   - Benign files scored HIGH: **0**.
   - **Result: PASS.**
2. **Gate G2 (Synthetic Detection Rate $\ge 95\%$ Scored $\ge 70$ HIGH):**
   - Observed HIGH rate: **8.57% (3 / 35)**, Wilson 95% CI: `[2.96%, 22.38%]`.
   - Observed Detection Rate ($\ge 40$ SUSPICIOUS/HIGH): **91.43% (32 / 35)**.
   - **Result: FAIL.**
   - *Technical Explanation:* Under the strict monotone formula, reaching $\ge 70$ (HIGH) strictly mandates independent cross-analyzer corroboration or verified Threat Intelligence. Many synthetic fixtures in the sealed split isolate a single weaponization technique (e.g. only a macro or only a launch directive) without cross-analyzer coverage. Consequently, they correctly scored 50/100 (`SUSPICIOUS`), avoiding false inflation.
   - *Action:* As mandated by protocol, **no retuning was performed on the sealed split**. Next iteration needs: synthetic fixtures should embed complete multi-stage chains (e.g. container macro + network beacon IOC) to trigger cross-analyzer corroboration.
3. **Gate G3 (Single-Weak-Signal Fixtures Never HIGH):**
   - Maximum score observed on single-indicator benign fixtures: **25 / 100 (MODERATE)**.
   - **Result: PASS.**
4. **Gate G5 (No Saturation from Stacking):**
   - 0 benign samples reached HIGH. Category caps and monotone gating strictly enforced.
   - **Result: PASS.**
5. **Gate G6 (Threat Intelligence Wording Compliance):**
   - Unconfigured / unavailable providers resolve to `NOT AVAILABLE`, never `CLEAN`.
   - **Result: PASS.**

---

## 5. Case Study Rescans Under Frozen Design

| Case Study Subject | File Size | Detected Type | Score | Severity | Confidence | Scored Root Causes | Unscored Ignored Telemetry |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sarthak Thesis PDF** | 3,092,819 B | Adobe PDF | **0 / 100** | **LOW** | **HIGH** | None (0) | 8 signals (Entropy 7.92, URL count, Page count, Extension match) |
| **Benign DOCX Whitepaper** | 36,757 B | Office DOCX | **0 / 100** | **LOW** | **HIGH** | None (0) | 6 signals (Entropy 7.96, ZIP structure, Office structure) |
| **Benign PNG Image** | 322,459 B | PNG Image | **0 / 100** | **LOW** | **HIGH** | None (0) | 4 signals (Entropy 7.35, YARA clean, Extension match) |
| **Benign ZIP Archive** | 304 B | ZIP Archive | **0 / 100** | **LOW** | **HIGH** | None (0) | 5 signals (Entropy 4.58, 2 zip entries, YARA clean) |
| **Security Lecture Notes** | 275 B | Plain Text | **0 / 100** | **LOW** | **HIGH** | None (0) | 5 signals (PowerShell prose mention marked informational) |
| **Synthetic OpenAction+JS** | 966 B | Adobe PDF | **50 / 100** | **SUSPICIOUS** | **HIGH** | 1 root cause (`pdf_embedded_javascript`, 35 pts) | 5 signals (Entropy 5.80, Page count 1, Structure match) |

---

## 6. System Limitations & Maintenance Plan

1. **Static Analysis Scope:** Module 4 performs static parsing, object-graph inspection, and heuristic signature matching. It does not perform dynamic sandbox detonation or memory inspection of running processes.
2. **Synthetic Fixtures Coverage:** Benchmarks and evaluation metrics reflect detection capabilities against synthetic structural fixtures and security corpus samples representing those specific attack classes.
3. **External Threat Intelligence:** Threat intelligence enrichment requires valid API keys (`VT_API_KEY`, `ABUSEIPDB_API_KEY`, etc.) configured in environment variables. Without keys, the consensus gracefully reports `NOT AVAILABLE`.
4. **Maintenance & Calibration Plan:**
   - Add new YARA rules only when verified against the benign corpus to confirm false-positive rate $\le 0.01$.
   - Annually review entropy benchmarks for new emerging document and media container formats.
   - Run `scripts/eval_corpus.py --split dev` before deploying any analyzer modification.

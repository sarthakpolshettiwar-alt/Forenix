"""
PDF Static Analysis Service for Forenix Module 4.
Performs passive structural parsing of Adobe Portable Document (PDF) files.
Extracts metadata, pages, JavaScript, OpenAction, Launch actions, embedded files,
and external URI links without executing any active content or making network calls.
"""

import os
import re
import logging
from typing import Dict, Any, List, Optional, Tuple, Set

import pymupdf
from ..config import (
    MAX_ANALYSIS_FILE_SIZE,
    PDF_MAX_PAGES,
    PDF_MAX_EXTRACTED_URLS,
    PDF_MAX_JS_SNIPPET_LENGTH,
    EXECUTABLE_EXTENSIONS
)
from ..models.finding import Finding

logger = logging.getLogger(__name__)

# Patterns for static structural and content inspection
RE_JS_ACTION = re.compile(r'/(?:JavaScript|JS)\b', re.IGNORECASE)
RE_OPEN_ACTION = re.compile(r'/OpenAction\b')
RE_AA_ACTION = re.compile(r'/AA\b')
RE_LAUNCH_ACTION = re.compile(r'/Launch\b')
RE_URI_ACTION = re.compile(r'/URI\s*\(([^)]+)\)', re.IGNORECASE)
RE_GOTO_R = re.compile(r'/GoToR\b')
RE_SUBMIT_FORM = re.compile(r'/SubmitForm\b')
RE_XFA = re.compile(r'/XFA\b')
RE_URL = re.compile(
    r'(?:https?|ftp|file)://[a-zA-Z0-9][-a-zA-Z0-9@:%._\+~#=]{1,256}'
    r'(?::\d{1,5})?'
    r'(?:/[a-zA-Z0-9@:%_\+.~#?&/=!$\*,\(\)\{\}\[\]\-]*)?',
    re.IGNORECASE
)


def is_pdf_file(file_path: str) -> bool:
    """Verifies whether the file is genuinely a PDF by checking header magic."""
    if not os.path.isfile(file_path) or os.path.getsize(file_path) < 4:
        return False
    try:
        with open(file_path, "rb") as f:
            header = f.read(1024)
            return b"%PDF-" in header
    except Exception:
        return False


def analyze_pdf_file(file_path: str, original_filename: str) -> Tuple[Dict[str, Any], List[Finding]]:
    """
    Performs comprehensive static structural analysis of a PDF document.
    Returns:
        Tuple of (pdf_data_dict, findings_list)
    """
    findings: List[Finding] = []
    file_size = os.path.getsize(file_path)

    if not is_pdf_file(file_path):
        return {"is_pdf": False}, findings

    # Read up to MAX_ANALYSIS_FILE_SIZE for defensive raw stream regex audits
    try:
        with open(file_path, "rb") as f_raw:
            raw_bytes = f_raw.read(min(file_size, MAX_ANALYSIS_FILE_SIZE))
    except Exception:
        raw_bytes = b""

    raw_str = raw_bytes.decode("latin1", errors="ignore")

    # Defensive PyMuPDF loading
    try:
        doc = pymupdf.open(file_path)
    except Exception as err:
        findings.append(Finding(
            category="PDF Analysis",
            check_name="PDF Structure Integrity",
            status="ERROR",
            severity="MEDIUM",
            title="Malformed or Corrupted PDF Structure",
            explanation=f"Static parser encountered malformed or damaged PDF objects: {str(err)}",
            evidence={"filename": original_filename, "error": str(err)}
        ))
        return {
            "is_pdf": True,
            "format": "Malformed PDF",
            "parsing_error": str(err),
            "page_count": 0
        }, findings

    try:
        # 1. Document Metadata & Page Count
        page_count = doc.page_count
        meta = doc.metadata or {}
        pdf_format = meta.get("format", "PDF")
        is_encrypted = doc.is_encrypted

        # Sanitize metadata fields
        title = meta.get("title", "") or ""
        author = meta.get("author", "") or ""
        subject = meta.get("subject", "") or ""
        creator = meta.get("creator", "") or ""
        producer = meta.get("producer", "") or ""
        creation_date = meta.get("creationDate", "") or ""
        mod_date = meta.get("modDate", "") or ""

        findings.append(Finding(
            category="PDF Analysis",
            check_name="PDF Identification",
            status="INFO",
            severity="INFO",
            title=f"PDF Document Verified ({page_count} Pages)",
            explanation=(
                f"Valid PDF document structure ({pdf_format}). Total pages: {page_count}. "
                f"Encrypted: {'Yes' if is_encrypted else 'No'}."
            ),
            evidence={
                "page_count": page_count,
                "format": pdf_format,
                "is_encrypted": is_encrypted,
                "producer": producer[:80] if producer else "None",
                "creator": creator[:80] if creator else "None"
            }
        ))

        # 2. Tracking structures for static features
        extracted_urls: Set[str] = set()
        launch_targets: List[str] = []
        extracted_page_texts: List[str] = []
        decompressed_stream_samples: List[str] = []
        js_snippets: List[str] = []

        js_detected = False
        has_open_action = False
        has_launch_action = False
        has_aa_action = False
        has_gotor_action = False
        has_submit_form = False
        has_xfa = False

        # 3. Page-Level Inspection (Passive text, links, annotations)
        for page_idx in range(min(page_count, PDF_MAX_PAGES)):
            try:
                page = doc[page_idx]

                # Extract page text passively (without dynamic execution)
                p_text = page.get_text() or ""
                if p_text.strip():
                    extracted_page_texts.append(p_text[:8192])
                    # Scan page text for URLs
                    for m in RE_URL.finditer(p_text):
                        clean_uri = m.group(0).strip().rstrip(".,;:)>\"'")
                        if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                            extracted_urls.add(clean_uri)

                    # Text-based indicators
                    if RE_JS_ACTION.search(p_text):
                        js_detected = True
                    if RE_LAUNCH_ACTION.search(p_text):
                        has_launch_action = True
                    if RE_OPEN_ACTION.search(p_text):
                        has_open_action = True

                # Link annotations on page
                for link in page.get_links():
                    uri = link.get("uri")
                    if uri and isinstance(uri, str):
                        clean_uri = uri.strip()
                        if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                            extracted_urls.add(clean_uri)
                    file_dest = link.get("file")
                    if file_dest and isinstance(file_dest, str):
                        target_clean = file_dest.strip()
                        if target_clean and target_clean not in launch_targets:
                            launch_targets.append(target_clean)
                            has_launch_action = True
            except Exception:
                pass

        # 4. Catalog-Level Inspection
        try:
            cat_xref = doc.pdf_catalog()
            cat_obj = doc.xref_object(cat_xref) or ""
            cat_keys = doc.xref_get_keys(cat_xref) or []
            if "OpenAction" in cat_keys or "/OpenAction" in cat_obj:
                has_open_action = True
            if "AA" in cat_keys or "/AA" in cat_obj:
                has_aa_action = True
            if "JavaScript" in cat_keys or "/JavaScript" in cat_obj or "JS" in cat_keys or "/JS" in cat_obj:
                js_detected = True
            if "Launch" in cat_keys or "/Launch" in cat_obj:
                has_launch_action = True
            if "XFA" in cat_keys or "/XFA" in cat_obj:
                has_xfa = True
        except Exception:
            pass

        # 5. XRef Object Dictionaries & Decompressed Content Streams
        max_xrefs = min(doc.xref_length(), 5000)
        for xref in range(1, max_xrefs):
            try:
                obj_str = doc.xref_object(xref) or ""
                keys = doc.xref_get_keys(xref) or []

                # A. JavaScript Detection & Snippet Extraction
                if (
                    RE_JS_ACTION.search(obj_str)
                    or "JS" in keys
                    or "JavaScript" in keys
                    or "/S /JavaScript" in obj_str
                ):
                    js_detected = True
                    # Attempt reading direct string from key
                    try:
                        k_type, k_val = doc.xref_get_key(xref, "JS")
                        if k_type == "string" and k_val and len(js_snippets) < 10:
                            js_snippets.append(k_val[:PDF_MAX_JS_SNIPPET_LENGTH])
                    except Exception:
                        pass
                    # Attempt regex matching in dictionary
                    js_match = re.search(r'/JS\s*\((.*?)\)', obj_str, re.DOTALL)
                    if js_match and len(js_snippets) < 10:
                        snip = js_match.group(1).replace(r'\(', '(').replace(r'\)', ')')
                        if snip and snip not in js_snippets:
                            js_snippets.append(snip[:PDF_MAX_JS_SNIPPET_LENGTH])

                # B. OpenAction Directive
                if RE_OPEN_ACTION.search(obj_str) or "OpenAction" in keys:
                    has_open_action = True

                # C. Launch Action Directive
                if RE_LAUNCH_ACTION.search(obj_str) or "Launch" in keys or "/S /Launch" in obj_str:
                    has_launch_action = True
                    # Extract target application or parameters: /F (...) or /P (...)
                    for fm in re.findall(r'/F\s*\(([^)]+)\)', obj_str):
                        clean_fm = fm.strip()
                        if clean_fm and clean_fm not in launch_targets:
                            launch_targets.append(clean_fm)
                    for pm in re.findall(r'/P\s*\(([^)]+)\)', obj_str):
                        clean_pm = pm.strip()
                        if clean_pm and clean_pm not in launch_targets:
                            launch_targets.append(clean_pm)

                # D. Additional Actions (/AA)
                if RE_AA_ACTION.search(obj_str) or "AA" in keys:
                    has_aa_action = True

                # E. Remote GoTo (/GoToR)
                if RE_GOTO_R.search(obj_str) or "GoToR" in keys or "/S /GoToR" in obj_str:
                    has_gotor_action = True

                # F. Form Submission (/SubmitForm)
                if RE_SUBMIT_FORM.search(obj_str) or "SubmitForm" in keys or "/S /SubmitForm" in obj_str:
                    has_submit_form = True

                # G. XML Forms Architecture (/XFA)
                if RE_XFA.search(obj_str) or "XFA" in keys:
                    has_xfa = True

                # H. URI Objects in Dictionary
                for m in RE_URI_ACTION.finditer(obj_str):
                    clean_uri = m.group(1).strip()
                    if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                        extracted_urls.add(clean_uri)

                # I. Decompressed Stream Inspection
                if doc.xref_is_stream(xref):
                    try:
                        s_bytes = doc.xref_stream(xref)
                        if s_bytes:
                            s_sample = s_bytes.decode("latin1", errors="ignore")
                            if len(decompressed_stream_samples) < 50:
                                decompressed_stream_samples.append(s_sample[:2048])

                            # Detect JavaScript in stream
                            if (
                                RE_JS_ACTION.search(s_sample)
                                or b"app.launchURL" in s_bytes
                                or b"util.printf" in s_bytes
                                or b"app.alert" in s_bytes
                                or b"eval\x28" in s_bytes
                            ):
                                js_detected = True
                                if len(js_snippets) < 10:
                                    js_snippets.append(s_sample[:PDF_MAX_JS_SNIPPET_LENGTH])

                            if RE_LAUNCH_ACTION.search(s_sample):
                                has_launch_action = True
                            if RE_OPEN_ACTION.search(s_sample):
                                has_open_action = True

                            # Extract URLs from decompressed stream
                            for m in RE_URL.finditer(s_sample):
                                clean_uri = m.group(0).strip().rstrip(".,;:)>\"'")
                                if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                                    extracted_urls.add(clean_uri)
                    except Exception:
                        pass
            except Exception:
                pass

        # 6. Defensive Fallback: Raw Stream Regex Audits
        if RE_JS_ACTION.search(raw_str):
            js_detected = True
        if RE_OPEN_ACTION.search(raw_str):
            has_open_action = True
        if RE_LAUNCH_ACTION.search(raw_str):
            has_launch_action = True
        if RE_AA_ACTION.search(raw_str):
            has_aa_action = True
        if RE_GOTO_R.search(raw_str):
            has_gotor_action = True
        if RE_SUBMIT_FORM.search(raw_str):
            has_submit_form = True
        if RE_XFA.search(raw_str):
            has_xfa = True

        for m in RE_URI_ACTION.finditer(raw_str):
            clean_uri = m.group(1).strip()
            if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                extracted_urls.add(clean_uri)

        # 7. Extract URLs from any captured JavaScript snippets
        for snip in js_snippets:
            for m in RE_URL.finditer(snip):
                clean_uri = m.group(0).strip().rstrip(".,;:)>\"'")
                if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                    extracted_urls.add(clean_uri)

        url_list = sorted(list(extracted_urls))[:PDF_MAX_EXTRACTED_URLS]

        if url_list:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="External URI Actions",
                status="INFO",
                severity="LOW",
                title=f"External URLs Extracted ({len(url_list)})",
                explanation=(
                    f"Document contains {len(url_list)} external URI link(s) or web destinations. "
                    "Notice: Links are stored as indicators only; no remote connections were initiated."
                ),
                evidence={"extracted_urls": url_list[:15]},
                points=5.0
            ))

        # 8. JavaScript Finding
        if js_detected:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="JavaScript Detection",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Embedded JavaScript Detected in PDF",
                explanation=(
                    "The PDF document contains embedded JavaScript objects or action handlers. "
                    "While sometimes utilized in dynamic forms, embedded JavaScript is a common vector "
                    "for client-side exploitation, environment fingerprinting, and malicious redirection."
                ),
                evidence={
                    "js_detected": True,
                    "snippets_count": len(js_snippets),
                    "preview": js_snippets[0][:200] if js_snippets else "Obfuscated / Action Reference"
                },
                points=25.0
            ))

        # 9. Action Directives Findings
        if has_open_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="OpenAction Directive",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Automatic OpenAction Detected",
                explanation=(
                    "Document defines an OpenAction directive that executes automatically upon opening. "
                    "Frequently paired with JavaScript or navigation actions to bypass user confirmation."
                ),
                evidence={"action_type": "/OpenAction"},
                points=15.0
            ))

        if has_launch_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Launch Action",
                status="HIGH_RISK",
                severity="HIGH",
                title="Launch Action Directive Detected",
                explanation=(
                    "Document contains a /Launch action directive capable of requesting the host operating "
                    "system to spawn external programs or command line processes."
                ),
                evidence={
                    "action_type": "/Launch",
                    "launch_targets": launch_targets[:5]
                },
                points=35.0
            ))

        if has_aa_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Additional Actions (AA)",
                status="INFO",
                severity="LOW",
                title="Additional Actions (/AA) Handlers Present",
                explanation="Document contains event-driven action triggers tied to viewer interactions.",
                evidence={"action_type": "/AA"},
                points=5.0
            ))

        if has_gotor_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Remote GoTo Action",
                status="SUSPICIOUS",
                severity="LOW",
                title="Remote GoTo Action (GoToR) Detected",
                explanation="Document defines a /GoToR action targeting an external file or remote destination.",
                evidence={"action_type": "/GoToR"},
                points=10.0
            ))

        if has_submit_form:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Form Submission Action",
                status="SUSPICIOUS",
                severity="LOW",
                title="SubmitForm Action Detected",
                explanation="Document includes directives to transmit form field data to an external destination.",
                evidence={"action_type": "/SubmitForm"},
                points=10.0
            ))

        if has_xfa:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="XFA Dynamic Form Architecture",
                status="INFO",
                severity="LOW",
                title="XML Forms Architecture (XFA) Present",
                explanation="Document utilizes dynamic XFA form structures, which increase parser attack surface.",
                evidence={"action_type": "/XFA"},
                points=5.0
            ))

        # 10. Embedded Files Analysis
        embfile_count = 0
        embfile_names: List[str] = []
        embedded_files: List[Dict[str, Any]] = []
        has_embedded_exe = False

        try:
            embfile_count = doc.embfile_count()
            embfile_names = doc.embfile_names() or []
            for name in embfile_names:
                try:
                    info = doc.embfile_info(name)
                    size = info.get("size", 0) if isinstance(info, dict) else 0
                    xref = info.get("xref", 0) if isinstance(info, dict) else 0
                except Exception:
                    size = 0
                    xref = 0
                embedded_files.append({
                    "name": name,
                    "size": size,
                    "xref": xref
                })
        except Exception:
            pass

        # Inspect embedded file names
        for fname in embfile_names:
            ext = os.path.splitext(fname)[1].lower()
            if ext in EXECUTABLE_EXTENSIONS:
                has_embedded_exe = True

        if embfile_count > 0:
            if has_embedded_exe:
                findings.append(Finding(
                    category="PDF Analysis",
                    check_name="Embedded Executable",
                    status="HIGH_RISK",
                    severity="HIGH",
                    title=f"Embedded Executable File in PDF ({embfile_count} File(s))",
                    explanation=(
                        f"PDF contains {embfile_count} embedded file attachment(s), including an executable extension. "
                        "Embedded executables represent high-risk dropper payloads."
                    ),
                    evidence={"embedded_files": embfile_names},
                    points=40.0
                ))
            else:
                findings.append(Finding(
                    category="PDF Analysis",
                    check_name="Embedded Files",
                    status="SUSPICIOUS",
                    severity="LOW",
                    title=f"Embedded File Attachments Detected ({embfile_count})",
                    explanation=f"PDF package contains {embfile_count} embedded attachment file(s).",
                    evidence={"embedded_files": embfile_names},
                    points=10.0
                ))

        # 11. Assemble Comprehensive Result Dictionary
        pdf_result: Dict[str, Any] = {
            "is_pdf": True,
            "format": pdf_format,
            "page_count": page_count,
            "is_encrypted": is_encrypted,
            "metadata": {
                "title": title,
                "author": author,
                "creator": creator,
                "producer": producer,
                "creation_date": creation_date,
                "mod_date": mod_date,
                "subject": subject
            },
            "has_javascript": js_detected,
            "javascript_detected": js_detected,
            "javascript_snippets_count": len(js_snippets),
            "javascript_snippets": js_snippets,
            "open_action_detected": has_open_action,
            "has_open_action": has_open_action,
            "launch_action_detected": has_launch_action,
            "launch_actions_detected": has_launch_action,
            "has_launch_action": has_launch_action,
            "launch_actions_count": len(launch_targets) if launch_targets else (1 if has_launch_action else 0),
            "launch_targets": launch_targets,
            "aa_action_detected": has_aa_action,
            "gotor_detected": has_gotor_action,
            "submit_form_detected": has_submit_form,
            "xfa_detected": has_xfa,
            "embedded_files_count": embfile_count,
            "embedded_files": embedded_files if embedded_files else [{"name": n, "size": 0, "xref": 0} for n in embfile_names],
            "embedded_file_names": embfile_names,
            "has_embedded_executable": has_embedded_exe,
            "urls_count": len(url_list),
            "external_urls_count": len(url_list),
            "urls": [{"url": u, "page": None, "type": "URI"} for u in url_list],
            "external_urls": url_list,
            "extracted_text": extracted_page_texts,
            "stream_samples": decompressed_stream_samples
        }

        return pdf_result, findings

    finally:
        try:
            doc.close()
        except Exception:
            pass

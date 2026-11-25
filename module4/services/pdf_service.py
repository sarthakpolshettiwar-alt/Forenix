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

DANGEROUS_LAUNCH_COMMANDS = {
    "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "wscript", "cscript",
    "calc", "calc.exe", "mshta", "rundll32", "regsvr32", "certutil", "bitsadmin"
}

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
    Performs comprehensive static structural analysis of a PDF document using
    low-level object graph inspection. Excludes rendered page text from action scoring.
    Returns:
        Tuple of (pdf_data_dict, findings_list)
    """
    findings: List[Finding] = []
    file_size = os.path.getsize(file_path)

    if not is_pdf_file(file_path):
        return {"is_pdf": False}, findings

    # Read raw bytes for incremental update object parsing
    try:
        with open(file_path, "rb") as f_raw:
            raw_bytes = f_raw.read(min(file_size, MAX_ANALYSIS_FILE_SIZE))
    except Exception:
        raw_bytes = b""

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
            evidence={"filename": original_filename, "error": str(err)},
            points=0.0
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
            },
            points=0.0
        ))

        # 2. Tracking structures for static features
        extracted_urls: Set[str] = set()
        extracted_page_texts: List[str] = []
        decompressed_stream_samples: List[str] = []
        js_snippets: List[str] = []
        launch_targets: List[str] = []

        # 3. Page-Level Inspection (Passive text & links ONLY, NEVER scores action findings)
        for page_idx in range(min(page_count, PDF_MAX_PAGES)):
            try:
                page = doc[page_idx]
                p_text = page.get_text() or ""
                if p_text.strip():
                    extracted_page_texts.append(p_text[:8192])
                    for m in RE_URL.finditer(p_text):
                        clean_uri = m.group(0).strip().rstrip(".,;:)>\"'")
                        if clean_uri.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                            extracted_urls.add(clean_uri)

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
            except Exception:
                pass

        # 4. Indirect Objects Dictionary Gathering (PyMuPDF xrefs + Incremental Appends)
        all_obj_strings: Dict[int, str] = {}
        for x in range(1, min(doc.xref_length(), 5000)):
            try:
                o_str = doc.xref_object(x) or ""
                if o_str:
                    all_obj_strings[x] = o_str
            except Exception:
                pass

        # Parse any incremental or appended indirect objects from raw byte stream
        raw_obj_pattern = re.compile(rb'(\d+)\s+(\d+)\s+obj\s*(<<.*?>>)', re.DOTALL)
        for m in raw_obj_pattern.finditer(raw_bytes):
            try:
                num = int(m.group(1))
                obj_dict_str = m.group(3).decode('latin1', errors='replace')
                if num not in all_obj_strings:
                    all_obj_strings[num] = obj_dict_str
            except Exception:
                pass

        # 5. Catalog-Level Inspection (True structural OpenAction / AA / Names)
        cat_xref = doc.pdf_catalog()
        cat_obj = doc.xref_object(cat_xref) if cat_xref else ""
        if not cat_obj and 1 in all_obj_strings:
            cat_obj = all_obj_strings[1]

        cat_keys = doc.xref_get_keys(cat_xref) if cat_xref else []
        
        has_open_action = False
        open_action_target_xref: Optional[int] = None
        open_action_chain: Optional[str] = None
        
        # Check /OpenAction in Catalog
        m_oa = re.search(r'/OpenAction\s+(\d+)\s+0\s+R', cat_obj)
        if m_oa:
            has_open_action = True
            open_action_target_xref = int(m_oa.group(1))
        elif "OpenAction" in cat_keys or "/OpenAction" in cat_obj:
            has_open_action = True
        else:
            for o_str in all_obj_strings.values():
                if "/OpenAction" in o_str:
                    has_open_action = True
                    m_oa_app = re.search(r'/OpenAction\s+(\d+)\s+0\s+R', o_str)
                    if m_oa_app:
                        open_action_target_xref = int(m_oa_app.group(1))
                    break

        # Check /AA (Additional Actions) in Catalog or any Page / Annotation object
        has_aa_action = bool("AA" in cat_keys or "/AA" in cat_obj or any("/AA" in o for o in all_obj_strings.values()))
        has_xfa = ("XFA" in cat_keys or "/XFA" in cat_obj)

        # 6. Structural Action Dictionaries Walk
        structural_launch: List[Dict[str, Any]] = []
        structural_js: List[Dict[str, Any]] = []
        has_gotor_action = False
        has_submit_form = False
        hex_obfuscation = False

        for xref_id, obj_str in all_obj_strings.items():
            # Check for hex-escaped name obfuscation (e.g. /#4A#53 or /#4F#70#65#6E#41#63#74#69#6F#6E)
            if re.search(r'/#4[A-Fa-f0-9]|/#5[A-Fa-f0-9]', obj_str):
                hex_obfuscation = True

            # Launch Action Detection
            if "/S /Launch" in obj_str or ("/Launch" in obj_str and ("/Type /Action" in obj_str or "/Action" in obj_str)):
                targets: List[str] = []
                for fm in re.findall(r'/F\s*(?:\(([^)]+)\)|<<.*?/F\s*\(([^)]+)\).*?>>)', obj_str):
                    tgt = (fm[0] or fm[1]).strip()
                    if tgt and tgt not in targets:
                        targets.append(tgt)
                for pm in re.findall(r'/P\s*\(([^)]+)\)', obj_str):
                    tgt = pm.strip()
                    if tgt and tgt not in targets:
                        targets.append(tgt)

                is_exe_target = any(
                    any(t.lower().endswith(ext) for ext in EXECUTABLE_EXTENSIONS)
                    or any(cmd in t.lower() for cmd in DANGEROUS_LAUNCH_COMMANDS)
                    for t in targets
                )
                for t in targets:
                    if t not in launch_targets:
                        launch_targets.append(t)

                structural_launch.append({
                    "xref": xref_id,
                    "targets": targets,
                    "is_executable": is_exe_target
                })

            # JavaScript Action Detection
            if "/S /JavaScript" in obj_str or ("/JavaScript" in obj_str or "/JS" in obj_str) and ("/Type /Action" in obj_str or "/Action" in obj_str):
                js_code = ""
                m_js = re.search(r'/JS\s*\((.*?)\)', obj_str, re.DOTALL)
                if m_js:
                    js_code = m_js.group(1).replace(r'\(', '(').replace(r'\)', ')')
                
                # Check for exploitation/obfuscation primitives in the actual JS object
                primitives: List[str] = []
                for prim in ["eval", "unescape", "String.fromCharCode", "app.launchURL", "app.alert", "util.printf", "exportDataObject"]:
                    if prim.lower() in (js_code or obj_str).lower():
                        primitives.append(prim)

                if js_code and len(js_snippets) < 10:
                    js_snippets.append(js_code[:PDF_MAX_JS_SNIPPET_LENGTH])

                structural_js.append({
                    "xref": xref_id,
                    "code_snippet": js_code[:PDF_MAX_JS_SNIPPET_LENGTH],
                    "primitives": primitives
                })

            # URI Action Detection
            if "/S /URI" in obj_str:
                for m_u in re.findall(r'/URI\s*\(([^)]+)\)', obj_str):
                    clean_u = m_u.strip()
                    if clean_u.startswith(("http://", "https://", "ftp://", "file://", "mailto:")):
                        extracted_urls.add(clean_u)

            if "/S /GoToR" in obj_str or "/GoToR" in obj_str and "/Action" in obj_str:
                has_gotor_action = True
            if "/S /SubmitForm" in obj_str or "/SubmitForm" in obj_str and "/Action" in obj_str:
                has_submit_form = True

        # 7. Check OpenAction Target Chain
        if has_open_action and open_action_target_xref:
            target_obj_str = all_obj_strings.get(open_action_target_xref, "")
            if "/S /JavaScript" in target_obj_str or "/JavaScript" in target_obj_str or "/JS" in target_obj_str:
                open_action_chain = "OpenAction -> /S /JavaScript"
            elif "/S /Launch" in target_obj_str or "/Launch" in target_obj_str:
                open_action_chain = "OpenAction -> /S /Launch"
            elif "/S /URI" in target_obj_str or "/URI" in target_obj_str:
                open_action_chain = "OpenAction -> /S /URI"
            else:
                open_action_chain = f"OpenAction -> Object {open_action_target_xref}"

        # 8. Embedded Files Inspection (Magic bytes and extensions)
        embfile_count = 0
        embfile_names: List[str] = []
        embedded_files: List[Dict[str, Any]] = []
        has_embedded_exe = False

        try:
            embfile_count = doc.embfile_count()
            embfile_names = doc.embfile_names() or []
            for name in embfile_names:
                data = doc.embfile_get(name) or b""
                is_mz = (data[:2] == b"MZ" or data[:4] == b"\x7fELF")
                ext = os.path.splitext(name)[1].lower()
                is_exe_ext = ext in EXECUTABLE_EXTENSIONS
                if is_mz or is_exe_ext:
                    has_embedded_exe = True
                embedded_files.append({
                    "name": name,
                    "size": len(data),
                    "is_executable": (is_mz or is_exe_ext)
                })
        except Exception:
            pass

        # Also inspect indirect EmbeddedFile stream objects
        for xref_id, obj_str in all_obj_strings.items():
            if "/Type /EmbeddedFile" in obj_str or "/Type/EmbeddedFile" in obj_str:
                try:
                    s_bytes = doc.xref_stream(xref_id) or b""
                    if s_bytes[:2] == b"MZ" or s_bytes[:4] == b"\x7fELF":
                        has_embedded_exe = True
                        if not embfile_count:
                            embfile_count = 1
                            embfile_names.append(f"embedded_payload_obj_{xref_id}.bin")
                except Exception:
                    pass

        # -----------------------------------------------------------------
        # 9. Tiered Findings Assembly
        # -----------------------------------------------------------------
        url_list = sorted(list(extracted_urls))[:PDF_MAX_EXTRACTED_URLS]
        if url_list:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="External URI Actions",
                status="INFO",
                severity="LOW",
                title=f"External URLs Extracted ({len(url_list)})",
                explanation=f"Document contains {len(url_list)} external URI link(s) or web destinations. Informational only.",
                evidence={"extracted_urls": url_list[:15]},
                points=0.0
            ))

        # A. STRONG: Auto-action execution chain
        if open_action_chain and ("/S /JavaScript" in open_action_chain or "/S /Launch" in open_action_chain):
            findings.append(Finding(
                category="PDF Analysis",
                check_name="OpenAction Auto-Execution Chain",
                status="HIGH_RISK",
                severity="HIGH",
                title=f"Automatic Action Execution Chain: {open_action_chain}",
                explanation=(
                    f"Catalog /OpenAction references action object {open_action_target_xref} configuring "
                    "automatic execution immediately upon document opening."
                ),
                evidence={"chain": open_action_chain, "target_xref": open_action_target_xref},
                points=35.0
            ))
        elif has_open_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="OpenAction Directive",
                status="INFO",
                severity="LOW",
                title="PDF OpenAction View Destination",
                explanation="Catalog contains an /OpenAction directive targeting a standard page view or coordinate.",
                evidence={"action_type": "/OpenAction"},
                points=0.0
            ))

        # B. STRONG / MEDIUM: Launch Action Directive
        if structural_launch:
            has_exe_launch = any(la["is_executable"] for la in structural_launch)
            if has_exe_launch:
                findings.append(Finding(
                    category="PDF Analysis",
                    check_name="Launch Action",
                    status="HIGH_RISK",
                    severity="HIGH",
                    title="Launch Action Directive Targeting Executable Command",
                    explanation=f"PDF defines /Launch action targeting operating system executable: {launch_targets[:3]}",
                    evidence={"targets": launch_targets[:5], "launch_objects": len(structural_launch)},
                    points=35.0
                ))
            else:
                findings.append(Finding(
                    category="PDF Analysis",
                    check_name="Launch Action",
                    status="SUSPICIOUS",
                    severity="MEDIUM",
                    title="Launch Action Directive Present",
                    explanation=f"Document contains a structural /Launch action directive.",
                    evidence={"targets": launch_targets[:5], "launch_objects": len(structural_launch)},
                    points=15.0
                ))

        # C. STRONG / MEDIUM: JavaScript Action
        if structural_js:
            has_chained_js = any(open_action_target_xref == js["xref"] for js in structural_js)
            has_primitives = any(len(js["primitives"]) >= 2 for js in structural_js)
            if has_chained_js or has_primitives:
                findings.append(Finding(
                    category="PDF Analysis",
                    check_name="JavaScript Detection",
                    status="HIGH_RISK",
                    severity="HIGH",
                    title="Active / Obfuscated JavaScript Execution Object",
                    explanation="PDF defines a structural /JavaScript action paired with auto-execution or dynamic primitives.",
                    evidence={
                        "js_objects_count": len(structural_js),
                        "primitives": structural_js[0]["primitives"] if structural_js else [],
                        "preview": js_snippets[0][:150] if js_snippets else "Obfuscated / Action Reference"
                    },
                    points=30.0
                ))
            else:
                findings.append(Finding(
                    category="PDF Analysis",
                    check_name="JavaScript Detection",
                    status="HIGH_RISK",
                    severity="HIGH",
                    title="Embedded JavaScript Action Object Present",
                    explanation="PDF object contains a structural /JavaScript action definition in its indirect object graph.",
                    evidence={
                        "js_objects_count": len(structural_js),
                        "preview": js_snippets[0][:150] if js_snippets else "Action Reference"
                    },
                    points=35.0
                ))

        # D. STRONG: Embedded Executable
        if has_embedded_exe:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Embedded Executable",
                status="HIGH_RISK",
                severity="HIGH",
                title=f"Embedded Executable Binary Inside PDF ({embfile_count} File(s))",
                explanation="PDF contains an embedded file attachment with executable magic bytes (MZ/ELF) or executable extension.",
                evidence={"embedded_files": [e["name"] for e in embedded_files if e.get("is_executable")]},
                points=40.0
            ))
        elif embfile_count > 0:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Embedded Files",
                status="INFO",
                severity="LOW",
                title=f"Embedded Document Attachments ({embfile_count})",
                explanation=f"PDF package contains {embfile_count} standard document attachment(s).",
                evidence={"embedded_files": [e["name"] for e in embedded_files]},
                points=0.0
            ))

        # E. MEDIUM: Hex Name Obfuscation
        if hex_obfuscation:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="PDF Obfuscation",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Hex-Escaped PDF Name Obfuscation Detected",
                explanation="PDF object names utilize hex-encoded escape sequences (e.g. /#4A#53) commonly used to evade static filters.",
                evidence={"obfuscation": "hex_escaped_names"},
                points=10.0
            ))

        # F. INFORMATIONAL: Other action types
        if has_aa_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Additional Actions (AA)",
                status="INFO",
                severity="LOW",
                title="Additional Actions (/AA) Handlers Present",
                explanation="Document contains event-driven action triggers tied to viewer interactions.",
                evidence={"action_type": "/AA"},
                points=0.0
            ))

        if has_gotor_action:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Remote GoTo Action",
                status="SUSPICIOUS",
                severity="LOW",
                title="Remote GoTo Action (GoToR) Detected",
                explanation="Document defines a /GoToR action targeting an external file destination.",
                evidence={"action_type": "/GoToR"},
                points=10.0
            ))

        if has_submit_form:
            findings.append(Finding(
                category="PDF Analysis",
                check_name="Form Submission Action",
                status="INFO",
                severity="LOW",
                title="SubmitForm Action Present",
                explanation="Document includes directives to transmit form field data.",
                evidence={"action_type": "/SubmitForm"},
                points=0.0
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
                points=0.0
            ))

        # 10. Assemble Result Dictionary (Preserves full backward compatibility)
        has_js_bool = bool(structural_js)
        has_launch_bool = bool(structural_launch)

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
            "has_javascript": has_js_bool,
            "javascript_detected": has_js_bool,
            "javascript_snippets_count": len(js_snippets),
            "javascript_snippets": js_snippets,
            "open_action_detected": has_open_action,
            "has_open_action": has_open_action,
            "open_action_chain": open_action_chain,
            "launch_action_detected": has_launch_bool,
            "launch_actions_detected": has_launch_bool,
            "has_launch_action": has_launch_bool,
            "launch_actions_count": len(launch_targets) if launch_targets else (1 if has_launch_bool else 0),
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

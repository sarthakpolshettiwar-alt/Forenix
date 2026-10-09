"""
Microsoft Office Static Analysis Service for Forenix Module 4.
Performs passive structural parsing of Office Open XML (DOCX, DOCM, XLSX, XLSM, PPTX, PPTM)
and legacy OLE Compound Document (DOC, XLS, PPT) files.
Extracts metadata, macros, VBA indicators, OLE objects, external relationships, and hyperlinks.
ZERO execution of VBA macros, embedded objects, or network resources.
"""

import os
import re
import zipfile
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set

from oletools.olevba import VBA_Parser
import olefile

from ..config import (
    MAX_ANALYSIS_FILE_SIZE,
    OFFICE_MAX_VBA_MODULES,
    OFFICE_MAX_RELATIONSHIPS,
    OFFICE_MAX_HYPERLINKS,
    EXECUTABLE_EXTENSIONS
)
from ..models.finding import Finding

logger = logging.getLogger(__name__)

# Patterns for DDE and command execution indicators in document XML
RE_DDE_PATTERN = re.compile(r'\b(?:DDEAUTO|DDE)\b', re.IGNORECASE)
RE_CMD_FORMULA = re.compile(r'(?:cmd(?:\.exe)?|powershell(?:\.exe)?)\s*\|', re.IGNORECASE)

# Standard Office XML Namespaces
NS_CORE = {
    'cp': 'http://schemas.openxmlformats.org/package/2006/metadata/core-properties',
    'dc': 'http://purl.org/dc/elements/1.1/',
    'dcterms': 'http://purl.org/dc/terms/'
}


def is_office_file(file_path: str, original_filename: str) -> bool:
    """Verifies whether the target file is an Office Open XML or legacy OLE document."""
    if not os.path.isfile(file_path) or os.path.getsize(file_path) < 4:
        return False

    ext = Path(original_filename).suffix.lower()
    office_exts = {'.docx', '.docm', '.xlsx', '.xlsm', '.pptx', '.pptm', '.doc', '.xls', '.ppt'}

    if ext in office_exts:
        return True

    try:
        with open(file_path, "rb") as f:
            header = f.read(8)
            # OLE2 Compound File Header
            if header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
                return True
            # ZIP header with OOXML structure check
            if header.startswith(b"PK\x03\x04"):
                if zipfile.is_zipfile(file_path):
                    with zipfile.ZipFile(file_path, 'r') as zf:
                        names = set(zf.namelist())
                        if "[Content_Types].xml" in names or "_rels/.rels" in names:
                            return True
    except Exception:
        return False

    return False


def analyze_office_file(file_path: str, original_filename: str) -> Tuple[Dict[str, Any], List[Finding]]:
    """
    Performs comprehensive static analysis of an Office document.
    Returns:
        Tuple of (office_data_dict, findings_list)
    """
    findings: List[Finding] = []
    file_size = os.path.getsize(file_path)

    if not is_office_file(file_path, original_filename):
        return {"is_office": False}, findings

    ext = Path(original_filename).suffix.lower()
    is_macro_format = ext in ('.docm', '.xlsm', '.pptm')
    is_ooxml = False

    # Check if file is a valid ZIP (OOXML)
    try:
        is_ooxml = zipfile.is_zipfile(file_path)
    except Exception:
        is_ooxml = False

    doc_format = ext.upper().lstrip('.') if ext else "OFFICE"
    if not doc_format or doc_format == "BIN":
        doc_format = "OOXML" if is_ooxml else "OLE"

    # General Document Identification Finding
    findings.append(Finding(
        category="Office Analysis",
        check_name="Document Identification",
        status="INFO",
        severity="INFO",
        title=f"Microsoft Office Document Verified ({doc_format})",
        explanation=(
            f"Verified document format: {doc_format}. "
            f"Container structure: {'Office Open XML (ZIP)' if is_ooxml else 'Compound File Binary (OLE)'}. "
            f"Macro-enabled declared format: {'Yes' if is_macro_format else 'No'}."
        ),
        evidence={
            "format": doc_format,
            "is_ooxml": is_ooxml,
            "declared_macro_enabled": is_macro_format,
            "file_size": file_size
        }
    ))

    if ext in ('.docx', '.docm', '.xlsx', '.xlsm', '.pptx', '.pptm') and not is_ooxml:
        findings.append(Finding(
            category="Office Analysis",
            check_name="Package Integrity",
            status="ERROR",
            severity="MEDIUM",
            title="Malformed Office Open XML Package",
            explanation="File has an Office Open XML extension but its container structure is corrupted or not a valid ZIP archive.",
            evidence={"filename": original_filename, "is_zipfile": False}
        ))

    # 1. Macro & VBA Static Analysis via oletools
    vba_detected = False
    vba_modules: List[str] = []
    auto_run_indicators: List[str] = []
    suspicious_keywords: List[str] = []
    obfuscation_indicators: List[str] = []

    vba_parser = None
    try:
        vba_parser = VBA_Parser(file_path)
        if vba_parser.detect_vba_macros():
            vba_detected = True
            try:
                # Extract macro metadata
                for (vba_subfilename, stream_path, vba_filename, vba_code) in vba_parser.extract_macros():
                    if vba_filename and vba_filename not in vba_modules:
                        vba_modules.append(vba_filename)

                # Run non-executing static analysis of VBA tokens
                results = vba_parser.analyze_macros(show_decoded_strings=False)
                for kw_type, keyword, description in results:
                    kw_clean = str(keyword)
                    if kw_type == 'AutoExec' and kw_clean not in auto_run_indicators:
                        auto_run_indicators.append(kw_clean)
                    elif kw_type == 'Suspicious' and kw_clean not in suspicious_keywords:
                        suspicious_keywords.append(kw_clean)
                    elif kw_type == 'IOC' and kw_clean not in suspicious_keywords:
                        suspicious_keywords.append(kw_clean)
                    elif kw_type == 'Hex String' and kw_clean not in obfuscation_indicators:
                        obfuscation_indicators.append(kw_clean[:40])
            except Exception as exc:
                logger.debug("VBA analysis detail extraction: %s", exc)

    except Exception as exc:
        logger.debug("VBA parser notice on %s: %s", original_filename, exc)
    finally:
        if vba_parser:
            try:
                vba_parser.close()
            except Exception:
                pass

    # 2. OOXML Package Inspection (Relationships, Embedded Objects, DDE)
    external_relationships: List[Dict[str, str]] = []
    hyperlinks: List[Dict[str, str]] = []
    embedded_objects: List[Dict[str, Any]] = []
    has_embedded_pe = False
    has_dde = False
    dde_snippets: List[str] = []
    doc_metadata: Dict[str, str] = {}

    if is_ooxml:
        try:
            with zipfile.ZipFile(file_path, 'r') as zf:
                namelist = zf.namelist()

                # A. Parse Core Properties (Metadata)
                for prop_name in ("docProps/core.xml", "docProps/app.xml"):
                    if prop_name in namelist:
                        try:
                            xml_bytes = zf.read(prop_name)
                            root = ET.fromstring(xml_bytes)
                            for elem in root.iter():
                                tag = elem.tag.split('}')[-1]
                                if elem.text and tag in ('title', 'creator', 'lastModifiedBy', 'revision', 'Application', 'Company'):
                                    doc_metadata[tag] = elem.text.strip()[:80]
                        except Exception:
                            pass

                # B. Parse Relationships (.rels) for External URLs & Hyperlinks
                for name in namelist:
                    if name.endswith('.rels'):
                        try:
                            rels_bytes = zf.read(name)
                            root = ET.fromstring(rels_bytes)
                            for rel in root.iter():
                                if rel.tag.endswith('Relationship'):
                                    target_mode = rel.attrib.get('TargetMode', '')
                                    target = rel.attrib.get('Target', '')
                                    rel_type = rel.attrib.get('Type', '')
                                    
                                    # External Relationships
                                    if target_mode == 'External' and target:
                                        external_relationships.append({
                                            "source_part": name,
                                            "target": target,
                                            "type": rel_type.split('/')[-1]
                                        })
                                    
                                    # Hyperlinks
                                    if 'hyperlink' in rel_type.lower() and target:
                                        if target.startswith(('http://', 'https://', 'ftp://', 'mailto:')):
                                            if not any(h["url"] == target for h in hyperlinks):
                                                hyperlinks.append({
                                                    "url": target,
                                                    "source_part": name
                                                })
                        except Exception:
                            pass

                # C. Inspect Embedded Objects (OLE Objects, Binaries)
                for name in namelist:
                    if 'embeddings/' in name or name.endswith(('.bin', '.exe', '.vbs', '.dll', '.scr', '.ps1')):
                        # Exclude standard XML or internal package files
                        if not name.endswith(('.xml', '.rels', '.png', '.jpeg', '.jpg', '.wmf', '.emf')):
                            try:
                                obj_info = zf.getinfo(name)
                                obj_bytes = zf.read(name)
                                is_pe = obj_bytes.startswith(b"MZ")
                                if is_pe:
                                    has_embedded_pe = True

                                embedded_objects.append({
                                    "path": name,
                                    "size": obj_info.file_size,
                                    "is_pe": is_pe
                                })
                            except Exception:
                                pass

                # D. Search for DDE / Command Injection Field Codes
                for name in namelist:
                    if name.endswith(('.xml',)) and any(p in name for p in ('document.xml', 'sheet', 'slide', 'workbook.xml')):
                        try:
                            content_sample = zf.read(name).decode('utf-8', errors='ignore')
                            if RE_DDE_PATTERN.search(content_sample) or RE_CMD_FORMULA.search(content_sample):
                                has_dde = True
                                match = RE_DDE_PATTERN.search(content_sample) or RE_CMD_FORMULA.search(content_sample)
                                if match:
                                    start = max(0, match.start() - 20)
                                    end = min(len(content_sample), match.end() + 20)
                                    dde_snippets.append(content_sample[start:end].strip())
                        except Exception:
                            pass

                # E. Check for macro streams or vbaProject.bin in package
                for name in namelist:
                    if 'vbaproject.bin' in name.lower() or 'vba' in name.lower():
                        vba_detected = True
                        if name not in vba_modules:
                            vba_modules.append(name)
                        try:
                            stream_bytes = zf.read(name)
                            stream_str = stream_bytes.decode('latin1', errors='ignore')
                            for trig in ['AutoOpen', 'Auto_Open', 'Document_Open', 'Workbook_Open', 'AutoExec']:
                                if re.search(r'\b' + trig + r'\b', stream_str, re.IGNORECASE):
                                    if trig not in auto_run_indicators:
                                        auto_run_indicators.append(trig)
                            for kw in ['PowerShell', 'cmd.exe', 'WScript.Shell', 'Shell', 'CreateObject', 'URLDownloadToFile', 'WinHttp']:
                                if re.search(r'\b' + re.escape(kw) + r'\b', stream_str, re.IGNORECASE):
                                    if kw not in suspicious_keywords:
                                        suspicious_keywords.append(kw)
                        except Exception:
                            pass

        except zipfile.BadZipFile as bzf:
            findings.append(Finding(
                category="Office Analysis",
                check_name="Package Integrity",
                status="ERROR",
                severity="MEDIUM",
                title="Malformed Office Open XML Package",
                explanation=f"Office package structure is corrupted or truncated: {str(bzf)}",
                evidence={"error": str(bzf)}
            ))
        except Exception as exc:
            logger.warning("Error inspecting OOXML package: %s", exc)

    # Generate Findings for Macros & VBA
    if vba_detected:
        if auto_run_indicators:
            findings.append(Finding(
                category="Office Analysis",
                check_name="Auto-Execution Macros",
                status="HIGH_RISK",
                severity="HIGH",
                title=f"VBA Auto-Run Macro Trigger Detected ({', '.join(auto_run_indicators[:3])})",
                explanation=(
                    f"Document contains VBA macros configured to execute automatically upon opening or closing "
                    f"({', '.join(auto_run_indicators)}). Auto-executing macros are heavily weaponized in initial "
                    "access phishing campaigns."
                ),
                evidence={
                    "auto_run_triggers": auto_run_indicators,
                    "modules": vba_modules[:OFFICE_MAX_VBA_MODULES],
                    "suspicious_apis": suspicious_keywords[:10]
                },
                points=40.0
            ))
        else:
            findings.append(Finding(
                category="Office Analysis",
                check_name="VBA Macros",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title=f"VBA Macros Present in Document ({len(vba_modules)} Module(s))",
                explanation=(
                    f"Document contains embedded VBA macro code across {len(vba_modules)} module(s). "
                    "Static inspection detected macro stream content; runtime execution was not performed."
                ),
                evidence={"modules": vba_modules[:OFFICE_MAX_VBA_MODULES], "keywords": suspicious_keywords[:10]},
                points=20.0
            ))

        if suspicious_keywords:
            findings.append(Finding(
                category="Office Analysis",
                check_name="Suspicious Macro APIs",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title=f"Suspicious System APIs Referenced in Macro Code ({len(suspicious_keywords)})",
                explanation=(
                    f"VBA code references suspicious system APIs and execution primitives: {', '.join(suspicious_keywords[:6])}. "
                    "These primitives enable process spawning, file writing, and network downloads."
                ),
                evidence={"suspicious_apis": suspicious_keywords[:15]},
                points=25.0
            ))

    # Generate Findings for External Relationships
    if external_relationships:
        has_template_injection = any("template" in r.get("type", "").lower() for r in external_relationships)
        findings.append(Finding(
            category="Office Analysis",
            check_name="External Relationship",
            status="HIGH_RISK" if has_template_injection else "SUSPICIOUS",
            severity="HIGH" if has_template_injection else "MEDIUM",
            title=f"External Relationships Detected ({len(external_relationships)} Link(s))",
            explanation=(
                f"Document package contains {len(external_relationships)} external relationship link(s). "
                + ("Notice: External template reference detected, indicating potential Remote Template Injection. " if has_template_injection else "")
                + "Targets are stored as static indicators only; no network requests were initiated."
            ),
            evidence={"external_relationships": external_relationships[:10]},
            points=35.0 if has_template_injection else 15.0
        ))

    # Generate Findings for Embedded Objects
    if embedded_objects:
        if has_embedded_pe:
            findings.append(Finding(
                category="Office Analysis",
                check_name="Embedded Executable",
                status="HIGH_RISK",
                severity="HIGH",
                title="Embedded Executable Binary Discovered in Document",
                explanation=(
                    "An embedded object inside the document package starts with the 'MZ' Portable Executable header. "
                    "Embedding raw binaries inside Office documents is a high-risk dropper/loader technique."
                ),
                evidence={"embedded_objects": [o["path"] for o in embedded_objects if o["is_pe"]]},
                points=45.0
            ))
        else:
            findings.append(Finding(
                category="Office Analysis",
                check_name="Embedded OLE Objects",
                status="SUSPICIOUS",
                severity="LOW",
                title=f"Embedded OLE Objects Discovered ({len(embedded_objects)})",
                explanation=f"Document package contains {len(embedded_objects)} embedded binary/OLE stream(s).",
                evidence={"embedded_objects": [o["path"] for o in embedded_objects[:5]]},
                points=10.0
            ))

    # Generate Findings for DDE
    if has_dde:
        findings.append(Finding(
            category="Office Analysis",
            check_name="DDE Command Execution",
            status="HIGH_RISK",
            severity="HIGH",
            title="Dynamic Data Exchange (DDE) Formula Detected",
            explanation=(
                "Document contains DDE or DDEAUTO command-execution directives capable of executing system commands "
                "without enabling standard VBA macros."
            ),
            evidence={"dde_snippets": dde_snippets[:3]},
            points=35.0
        ))

    # 3. Assemble Result Dictionary
    office_result: Dict[str, Any] = {
        "is_office": True,
        "format": doc_format,
        "is_ooxml": is_ooxml,
        "declared_macro_enabled": is_macro_format,
        "metadata": doc_metadata,
        "vba_detected": vba_detected,
        "vba_modules_count": len(vba_modules),
        "vba_modules": vba_modules[:OFFICE_MAX_VBA_MODULES],
        "auto_run_indicators": auto_run_indicators,
        "suspicious_keywords": suspicious_keywords[:15],
        "obfuscation_indicators": obfuscation_indicators[:5],
        "external_relationships_count": len(external_relationships),
        "external_relationships": external_relationships[:OFFICE_MAX_RELATIONSHIPS],
        "hyperlinks_count": len(hyperlinks),
        "hyperlinks": hyperlinks[:OFFICE_MAX_HYPERLINKS],
        "embedded_objects_count": len(embedded_objects),
        "embedded_objects": embedded_objects[:10],
        "has_embedded_pe": has_embedded_pe,
        "has_dde": has_dde
    }

    return office_result, findings

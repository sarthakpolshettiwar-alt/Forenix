"""
PE / EXE / DLL static binary analysis service for Forenix Module 4.
Extracts headers, architecture, entry points, sections, permissions, section entropy,
imports, suspicious APIs, capabilities, exports, resources, signatures, and overlays.
CRITICAL: NEVER EXECUTES THE EXECUTABLE.
"""

import os
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set

import pefile
from ..config import CHUNK_SIZE
from ..models.finding import Finding
from .entropy_service import calculate_byte_entropy

logger = logging.getLogger(__name__)

# Path to suspicious APIs knowledge base
RULES_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rules", "suspicious_apis.json")

# Standard known PE section names
STANDARD_SECTION_NAMES = {
    ".text", ".data", ".rdata", ".idata", ".edata", ".rsrc", ".reloc",
    ".pdata", ".tls", ".bss", ".textbss", ".cormeta", ".loadc", ".gfids"
}

# Machine architecture constants
MACHINE_NAMES = {
    0x14c: "x86 (32-bit)",
    0x8664: "x64 / AMD64 (64-bit)",
    0x1c0: "ARM (32-bit)",
    0xaa64: "ARM64 (64-bit)",
    0x200: "Intel Itanium (IA-64)"
}

# Subsystem constants
SUBSYSTEM_NAMES = {
    1: "Native / Device Driver",
    2: "Windows GUI (Graphical Interface)",
    3: "Windows CUI (Console / Command Line)",
    7: "POSIX Character Subsystem",
    9: "Windows CE Subsystem",
    10: "EFI Application",
    11: "EFI Boot Service Driver",
    12: "EFI Runtime Driver",
    14: "Xbox Subsystem"
}


def load_suspicious_api_rules() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Loads suspicious API definitions and capability correlation rules."""
    if os.path.isfile(RULES_PATH):
        try:
            with open(RULES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("apis", {}), data.get("correlations", [])
        except Exception as exc:
            logger.warning("Could not read suspicious_apis.json: %s", exc)
    return {}, []


def is_pe_file(file_path: str) -> bool:
    """Fast check for DOS 'MZ' header and PE signature offset."""
    if not os.path.isfile(file_path) or os.path.getsize(file_path) < 64:
        return False
    try:
        with open(file_path, "rb") as f:
            header = f.read(64)
            if not header.startswith(b"MZ"):
                return False
            # Read e_lfanew offset (at byte 60, 4 bytes unsigned int)
            if len(header) >= 64:
                pe_offset = int.from_bytes(header[60:64], byteorder="little")
                if pe_offset < 64 or pe_offset > os.path.getsize(file_path) - 4:
                    return False
                f.seek(pe_offset)
                pe_sig = f.read(4)
                return pe_sig == b"PE\x00\x00"
    except Exception:
        return False
    return False


def analyze_pe_file(file_path: str, original_filename: str) -> Tuple[Dict[str, Any], List[Finding]]:
    """
    Performs comprehensive static analysis of a PE binary.
    Returns:
        Tuple of (pe_data_dict, findings_list)
    """
    findings: List[Finding] = []
    file_size = os.path.getsize(file_path)

    if not is_pe_file(file_path):
        return {"is_pe": False}, findings

    try:
        # Load PE with pefile in safe mode (fast_load=False to parse directories)
        pe = pefile.PE(file_path, fast_load=False)
    except pefile.PEFormatError as err:
        findings.append(Finding(
            category="PE Analysis",
            check_name="PE Header Integrity",
            status="ERROR",
            severity="MEDIUM",
            title="Corrupted or Malformed PE Structure",
            explanation=f"Static parser encountered malformed PE structures: {str(err)}",
            evidence={"filename": original_filename, "error": str(err)}
        ))
        return {
            "is_pe": True,
            "format": "Malformed PE",
            "parsing_error": str(err)
        }, findings
    except Exception as exc:
        logger.warning("Unexpected error loading PE %s: %s", original_filename, exc)
        findings.append(Finding(
            category="PE Analysis",
            check_name="PE Parser Safety",
            status="ERROR",
            severity="LOW",
            title="PE Inspection Exception",
            explanation="Failed to parse binary directories cleanly.",
            evidence={"error": str(exc)}
        ))
        return {"is_pe": True, "format": "Unparsed PE"}, findings

    try:
        # 1. Architecture & Type
        is_dll = pe.is_dll()
        is_driver = pe.is_driver()
        is_exe = pe.is_exe()

        magic = pe.OPTIONAL_HEADER.Magic if hasattr(pe, "OPTIONAL_HEADER") else 0
        pe_type = "PE32+ (64-bit)" if magic == 0x20b else ("PE32 (32-bit)" if magic == 0x10b else "Unknown PE")

        machine_code = pe.FILE_HEADER.Machine
        architecture = MACHINE_NAMES.get(machine_code, f"Unknown (0x{machine_code:04x})")

        subsystem_code = pe.OPTIONAL_HEADER.Subsystem if hasattr(pe, "OPTIONAL_HEADER") else 0
        subsystem = SUBSYSTEM_NAMES.get(subsystem_code, f"Subsystem 0x{subsystem_code:x}")

        # 2. Header Metadata & Timestamp
        timestamp_raw = pe.FILE_HEADER.TimeDateStamp
        try:
            timestamp_utc = datetime.fromtimestamp(timestamp_raw, tz=timezone.utc).isoformat()
        except Exception:
            timestamp_utc = "Invalid Timestamp"

        entry_point_rva = pe.OPTIONAL_HEADER.AddressOfEntryPoint if hasattr(pe, "OPTIONAL_HEADER") else 0
        image_base = pe.OPTIONAL_HEADER.ImageBase if hasattr(pe, "OPTIONAL_HEADER") else 0
        size_of_image = pe.OPTIONAL_HEADER.SizeOfImage if hasattr(pe, "OPTIONAL_HEADER") else 0
        size_of_headers = pe.OPTIONAL_HEADER.SizeOfHeaders if hasattr(pe, "OPTIONAL_HEADER") else 0

        # General PE Identification Finding
        target_role = "Dynamic Link Library (DLL)" if is_dll else ("Device Driver" if is_driver else "Standalone Executable")
        findings.append(Finding(
            category="PE Analysis",
            check_name="PE Identification",
            status="INFO",
            severity="INFO",
            title=f"PE Binary Verified: {architecture} {target_role}",
            explanation=(
                f"Binary verified as {pe_type} for {architecture}. Subsystem: {subsystem}. "
                f"Contains {len(pe.sections)} section(s)."
            ),
            evidence={
                "architecture": architecture,
                "format": pe_type,
                "role": target_role,
                "subsystem": subsystem,
                "entry_point": hex(entry_point_rva),
                "image_base": hex(image_base),
                "sections_count": len(pe.sections),
                "header_timestamp": timestamp_utc
            }
        ))

        # 3. Sections & Permissions Analysis
        sections_data: List[Dict[str, Any]] = []
        entry_point_section_name: Optional[str] = None
        has_rwx = False
        highest_raw_end = size_of_headers

        for sec in pe.sections:
            sec_name_raw = sec.Name.decode("latin1", errors="replace").rstrip("\x00")
            sec_vsize = sec.Misc_VirtualSize
            sec_vaddr = sec.VirtualAddress
            sec_rsize = sec.SizeOfRawData
            sec_roffset = sec.PointerToRawData
            characteristics = sec.Characteristics

            # Track end of file for overlay detection
            if sec_roffset + sec_rsize > highest_raw_end:
                highest_raw_end = sec_roffset + sec_rsize

            # Permissions
            readable = bool(characteristics & 0x40000000)
            writable = bool(characteristics & 0x80000000)
            executable = bool(characteristics & 0x20000000)
            is_sec_rwx = writable and executable

            # Section Entropy
            sec_bytes = sec.get_data()
            sec_entropy = calculate_byte_entropy(sec_bytes) if sec_bytes else 0.0

            # Check if entry point falls in this section
            is_ep = sec_vaddr <= entry_point_rva < (sec_vaddr + max(sec_vsize, sec_rsize))
            if is_ep:
                entry_point_section_name = sec_name_raw

            sec_info = {
                "name": sec_name_raw,
                "virtual_size": sec_vsize,
                "virtual_address": hex(sec_vaddr),
                "raw_size": sec_rsize,
                "raw_offset": sec_roffset,
                "readable": readable,
                "writable": writable,
                "executable": executable,
                "permissions": ("R" if readable else "") + ("W" if writable else "") + ("X" if executable else ""),
                "is_rwx": is_sec_rwx,
                "entropy": sec_entropy,
                "is_entry_point": is_ep
            }
            sections_data.append(sec_info)

            # Check RWX permission anomaly
            if is_sec_rwx:
                has_rwx = True
                findings.append(Finding(
                    category="PE Analysis",
                    check_name="Section Permissions",
                    status="SUSPICIOUS",
                    severity="MEDIUM",
                    title=f"Executable and Writable Section: {sec_name_raw}",
                    explanation=(
                        f"Section '{sec_name_raw}' has RWX permissions (Read, Write, Execute). "
                        "While occasionally present in legitimate self-extractors, RWX sections frequently "
                        "indicate runtime code modification, unpacking stubs, or memory injection targets."
                    ),
                    evidence={"section": sec_name_raw, "permissions": "RWX", "entropy": sec_entropy},
                    points=20.0
                ))

            # Section entropy informational metric (Neutral forensic information, no points)
            if sec_entropy >= 7.2 and sec_name_raw != ".rsrc":
                findings.append(Finding(
                    category="PE Analysis",
                    check_name="Section Entropy Anomaly",
                    status="INFO",
                    severity="INFO",
                    title=f"Section Entropy Metric: '{sec_name_raw}' ({sec_entropy:.2f} bits/byte)",
                    explanation=(
                        f"Section '{sec_name_raw}' exhibits elevated byte randomness ({sec_entropy:.2f} bits/byte). "
                        "Neutral informational observation; does not contribute risk points."
                    ),
                    evidence={"section": sec_name_raw, "entropy": sec_entropy, "unscored_metric": sec_entropy},
                    points=0.0
                ))

            # Check unusual section name
            clean_name = sec_name_raw.lower()
            if clean_name not in STANDARD_SECTION_NAMES:
                findings.append(Finding(
                    category="PE Analysis",
                    check_name="Unusual Section Name",
                    status="INFO",
                    severity="LOW",
                    title=f"Non-Standard Section Name Detected: '{sec_name_raw}'",
                    explanation=f"Binary includes a non-standard section '{sec_name_raw}'.",
                    evidence={"section": sec_name_raw}
                ))

        # Check if entry point fell outside all sections (rare/anomalous)
        if entry_point_rva > 0 and entry_point_section_name is None:
            findings.append(Finding(
                category="PE Analysis",
                check_name="Entry Point Anomaly",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Entry Point Outside Defined Sections",
                explanation=f"AddressOfEntryPoint (0x{entry_point_rva:x}) does not reside within any mapped PE section.",
                evidence={"entry_point": hex(entry_point_rva)},
                points=15.0
            ))

        # 4. Import Table & Suspicious API Analysis
        api_rules, correlation_rules = load_suspicious_api_rules()
        imports_data: List[Dict[str, Any]] = []
        imported_api_names: Set[str] = set()
        suspicious_apis: List[Dict[str, Any]] = []

        if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                dll_name = entry.dll.decode("latin1", errors="replace") if entry.dll else "Unknown DLL"
                dll_imports = []
                for imp in entry.imports:
                    if imp.name:
                        func_name = imp.name.decode("latin1", errors="replace")
                        dll_imports.append(func_name)
                        imported_api_names.add(func_name)

                        # Match against suspicious rules
                        if func_name in api_rules:
                            rule = api_rules[func_name]
                            suspicious_apis.append({
                                "api": func_name,
                                "dll": dll_name,
                                "category": rule.get("category", "Suspicious API"),
                                "description": rule.get("description", ""),
                                "severity": rule.get("severity", "SUSPICIOUS"),
                                "points": rule.get("points", 5.0)
                            })
                    elif imp.ordinal is not None:
                        dll_imports.append(f"Ordinal_{imp.ordinal}")

                imports_data.append({
                    "dll": dll_name,
                    "count": len(dll_imports),
                    "functions": dll_imports[:50]  # Bound function list for memory/display safety
                })

        # Generate individual suspicious API findings (Neutral forensic observations, zero points)
        if suspicious_apis:
            for s_api in suspicious_apis:
                findings.append(Finding(
                    category="Suspicious APIs",
                    check_name=s_api["category"],
                    status="INFO",
                    severity="INFO",
                    title=f"API Import: {s_api['api']} ({s_api['dll']})",
                    explanation=f"{s_api['description']} (Static import observation; neutral informational telemetry).",
                    evidence={"api": s_api["api"], "dll": s_api["dll"], "category": s_api["category"]},
                    points=0.0
                ))

        # Check API Correlations (Combinations)
        correlated_capabilities: List[Dict[str, Any]] = []
        for corr in correlation_rules:
            corr_name = corr.get("name", "")
            req_groups = corr.get("required_any_groups", [])
            # Check if all required groups have at least one match
            satisfied = True
            matched_apis = []
            for group in req_groups:
                found_in_group = [api for api in group if api in imported_api_names]
                if not found_in_group:
                    satisfied = False
                    break
                matched_apis.extend(found_in_group)

            if satisfied:
                correlated_capabilities.append({
                    "name": corr_name,
                    "description": corr.get("description", ""),
                    "matched_apis": matched_apis,
                    "severity": corr.get("severity", "SUSPICIOUS")
                })
                # High-confidence capability requires structural weaponization (e.g. RWX memory section)
                if corr_name == "Potential Process Injection Capability" and has_rwx:
                    findings.append(Finding(
                        category="API Correlation",
                        check_name=corr_name,
                        status="HIGH_RISK",
                        severity="HIGH",
                        title=f"Process Injection Capability with RWX Section",
                        explanation=(
                            f"{corr.get('description')} "
                            f"Matched APIs: {', '.join(matched_apis)} combined with RWX section permissions. "
                            "Demonstrates high-confidence memory allocation and injection capability."
                        ),
                        evidence={"capability": corr_name, "apis": matched_apis, "has_rwx": True},
                        points=35.0
                    ))
                else:
                    findings.append(Finding(
                        category="API Correlation",
                        check_name=corr_name,
                        status="INFO",
                        severity="INFO",
                        title=f"Standard System Capability: {corr_name}",
                        explanation=(
                            f"{corr.get('description')} "
                            f"Matched APIs: {', '.join(matched_apis)}. "
                            "Common in legitimate system binaries and runtime frameworks without anomalous sections."
                        ),
                        evidence={"capability": corr_name, "apis": matched_apis, "has_rwx": False},
                        points=0.0
                    ))

        # 5. Export Table Analysis
        exports_data: List[str] = []
        if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
            for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
                if exp.name:
                    exports_data.append(exp.name.decode("latin1", errors="replace"))
                elif exp.ordinal:
                    exports_data.append(f"Ordinal_{exp.ordinal}")

        # 6. Resources Analysis
        resource_types: Dict[str, int] = {}
        total_resources = 0
        has_embedded_pe = False

        if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):
            for resource_type in pe.DIRECTORY_ENTRY_RESOURCE.entries:
                t_name = str(resource_type.name or pefile.RESOURCE_TYPE.get(resource_type.struct.Id, f"TYPE_{resource_type.struct.Id}"))
                cnt = len(resource_type.directory.entries) if hasattr(resource_type, "directory") else 0
                resource_types[t_name] = cnt
                total_resources += cnt

                # Check for embedded PE binaries in resources (e.g. RT_RCDATA)
                if hasattr(resource_type, "directory"):
                    for res_entry in resource_type.directory.entries:
                        if hasattr(res_entry, "directory"):
                            for data_entry in res_entry.directory.entries:
                                if hasattr(data_entry, "data"):
                                    rva = data_entry.data.struct.OffsetToData
                                    size = data_entry.data.struct.Size
                                    try:
                                        res_sample = pe.get_data(rva, min(size, 4))
                                        if res_sample.startswith(b"MZ"):
                                            has_embedded_pe = True
                                    except Exception:
                                        pass

        if has_embedded_pe:
            findings.append(Finding(
                category="PE Resources",
                check_name="Embedded PE Detection",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Embedded Executable Binary Discovered in Resources",
                explanation="One or more resource entries start with the 'MZ' executable header. Often utilized in droppers.",
                evidence={"resource_types": list(resource_types.keys())},
                points=25.0
            ))

        # 7. Digital Signature Information (Authenticode)
        # DataDirectory[4] is IMAGE_DIRECTORY_ENTRY_SECURITY
        is_signed = False
        sig_size = 0
        if len(pe.OPTIONAL_HEADER.DATA_DIRECTORY) > 4:
            sec_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[4]
            if sec_dir.VirtualAddress > 0 and sec_dir.Size > 0:
                is_signed = True
                sig_size = sec_dir.Size

        if is_signed:
            findings.append(Finding(
                category="Digital Signature",
                check_name="Authenticode Signature",
                status="INFO",
                severity="INFO",
                title="Authenticode Signature Data Directory Present",
                explanation=(
                    f"Signature directory present ({sig_size} bytes). "
                    "Notice: Static presence detected; full root trust-chain validation was not performed."
                ),
                evidence={"signature_size": sig_size, "is_signed": True}
            ))
        else:
            findings.append(Finding(
                category="Digital Signature",
                check_name="Signature Verification",
                status="INFO",
                severity="LOW",
                title="Unsigned Binary",
                explanation="The binary does not contain an Authenticode signature entry in its data directory.",
                evidence={"is_signed": False}
            ))

        # 8. Overlay Detection
        overlay_detected = False
        overlay_size = 0
        if file_size > highest_raw_end + 512:
            overlay_detected = True
            overlay_size = file_size - highest_raw_end
            findings.append(Finding(
                category="PE Analysis",
                check_name="Overlay Detection",
                status="SUSPICIOUS" if overlay_size > 1024 * 1024 else "INFO",
                severity="LOW",
                title=f"Overlay Data Detected ({overlay_size} bytes)",
                explanation=(
                    f"Data exists past the declared end of PE sections (Offset: 0x{highest_raw_end:x}, "
                    f"Length: {overlay_size} bytes). Overlays are commonly used for configuration storage, "
                    "appended installers, or steganographic payloads."
                ),
                evidence={"overlay_size": overlay_size, "offset": hex(highest_raw_end)},
                points=10.0 if overlay_size > 1024 * 1024 else 0.0
            ))

        # Clean PE Result Dictionary
        pe_result: Dict[str, Any] = {
            "is_pe": True,
            "format": pe_type,
            "architecture": architecture,
            "machine_code": hex(machine_code),
            "is_dll": is_dll,
            "is_driver": is_driver,
            "is_exe": is_exe,
            "subsystem": subsystem,
            "timestamp_raw": timestamp_raw,
            "timestamp_utc": timestamp_utc,
            "entry_point": hex(entry_point_rva),
            "entry_point_section": entry_point_section_name or "None",
            "image_base": hex(image_base),
            "size_of_image": size_of_image,
            "size_of_headers": size_of_headers,
            "sections_count": len(sections_data),
            "sections": sections_data,
            "imports_dll_count": len(imports_data),
            "imports_total_count": len(imported_api_names),
            "imports": imports_data,
            "suspicious_apis": suspicious_apis,
            "correlated_capabilities": correlated_capabilities,
            "exports_count": len(exports_data),
            "exports": exports_data[:50],
            "resources_total": total_resources,
            "resource_types": resource_types,
            "has_embedded_pe": has_embedded_pe,
            "is_signed": is_signed,
            "signature_size": sig_size,
            "overlay_detected": overlay_detected,
            "overlay_size": overlay_size
        }

        return pe_result, findings

    finally:
        # Cleanly close PE file handle
        try:
            pe.close()
        except Exception:
            pass

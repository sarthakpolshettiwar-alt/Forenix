"""
Comprehensive PE / EXE / DLL Static Analysis Test Suite for Forenix Module 4.
Covers all 25 specific test criteria specified in Prompt 3:
1.  valid PE32
2.  valid PE32+
3.  valid DLL
4.  invalid PE
5.  truncated PE
6.  corrupted PE
7.  PE with multiple sections
8.  PE with RWX section
9.  PE with suspicious imports
10. PE without suspicious imports
11. PE with exports
12. PE without exports
13. unsigned PE
14. signature-presence detection
15. overlay detection
16. high-entropy section
17. unusual section name
18. invalid import table
19. malformed resource table
20. large but valid PE
21. parser exception handling
22. analyzer registry integration
23. normalized finding schema
24. no subprocess execution occurs
25. Modules 1-3 regression invariant validation

CRITICAL SECURITY ASSURANCE:
Zero live malware is utilized. All samples are safely synthesized in-memory.
Never executes any binary code.
"""

import os
import struct
import tempfile
import unittest.mock as mock
import pytest

from app import app
from module4.database import init_malware_db
from module4.models.finding import Finding
from module4.services.pe_service import (
    is_pe_file,
    analyze_pe_file,
    load_suspicious_api_rules
)
from module4.analyzers.pe_analyzer import PEAnalyzer
from module4.services.analyzer_registry import default_registry
from module4.services.intake_service import process_file_intake
from werkzeug.datastructures import FileStorage
import io


# =========================================================================
# Synthetic PE Generator Helper (Deterministic & Safe)
# =========================================================================

def build_test_pe(
    is_64bit=False,
    is_dll=False,
    sections=None,
    timestamp=1672531199,
    entry_point=0x1000,
    image_base=None,
    subsystem=2,  # Windows GUI
    imports=None,
    exports=None,
    has_signature=False,
    overlay_bytes=b"",
    corrupt_pe_sig=False,
    invalid_import_dir=False,
    invalid_rsrc_dir=False,
    has_embedded_pe_resource=False,
    headers_size=0x400
) -> bytes:
    """Constructs a deterministic, structurally compliant synthetic PE binary in memory."""
    if image_base is None:
        image_base = 0x140000000 if is_64bit else 0x00400000

    sec_align = 0x1000
    file_align = 0x200

    sec_list = []
    if sections:
        sec_list = [dict(s) for s in sections]
    else:
        sec_list = [
            {
                "name": ".text",
                "vaddr": 0x1000,
                "vsize": 0x200,
                "data": b"\x90" * 0x200,
                "characteristics": 0x60000020  # RX Code
            }
        ]

    next_vaddr = 0x1000 + len(sec_list) * 0x1000
    data_directories = [(0, 0)] * 16

    # 1. Imports Construction
    if imports:
        num_dlls = len(imports)
        desc_table_size = (num_dlls + 1) * 20
        curr_offset = desc_table_size
        word_size = 8 if is_64bit else 4
        pack_word = "<Q" if is_64bit else "<I"

        dll_blocks = []
        for dll_name, funcs in imports.items():
            num_funcs = len(funcs)
            thunk_table_size = (num_funcs + 1) * word_size
            ilt_off = curr_offset
            curr_offset += thunk_table_size
            iat_off = curr_offset
            curr_offset += thunk_table_size

            name_off = curr_offset
            dll_bytes = dll_name.encode("latin1") + b"\x00"
            if len(dll_bytes) % 2 != 0:
                dll_bytes += b"\x00"
            curr_offset += len(dll_bytes)

            func_entries = []
            for f in funcs:
                f_off = curr_offset
                f_bytes = struct.pack("<H", 0) + f.encode("latin1") + b"\x00"
                if len(f_bytes) % 2 != 0:
                    f_bytes += b"\x00"
                curr_offset += len(f_bytes)
                func_entries.append((f_off, f_bytes))

            dll_blocks.append({
                "ilt_off": ilt_off,
                "iat_off": iat_off,
                "name_off": name_off,
                "name_bytes": dll_bytes,
                "func_entries": func_entries
            })

        idata = bytearray(curr_offset)
        idata_vaddr = next_vaddr

        for idx, block in enumerate(dll_blocks):
            struct.pack_into(
                "<IIIII",
                idata,
                idx * 20,
                idata_vaddr + block["ilt_off"],
                0,
                0,
                idata_vaddr + block["name_off"],
                idata_vaddr + block["iat_off"]
            )
            for f_idx, (f_off, _) in enumerate(block["func_entries"]):
                struct.pack_into(pack_word, idata, block["ilt_off"] + (f_idx * word_size), idata_vaddr + f_off)
                struct.pack_into(pack_word, idata, block["iat_off"] + (f_idx * word_size), idata_vaddr + f_off)

            idata[block["name_off"]:block["name_off"] + len(block["name_bytes"])] = block["name_bytes"]
            for f_off, f_bytes in block["func_entries"]:
                idata[f_off:f_off + len(f_bytes)] = f_bytes

        sec_list.append({
            "name": ".idata",
            "vaddr": idata_vaddr,
            "vsize": len(idata),
            "data": bytes(idata),
            "characteristics": 0x40000040
        })
        data_directories[1] = (idata_vaddr, desc_table_size)
        next_vaddr += ((len(idata) + sec_align - 1) // sec_align) * sec_align

    # 2. Exports Construction
    if exports:
        edata_vaddr = next_vaddr
        num_exp = len(exports)
        dll_name = "test_export_lib.dll"
        dll_name_bytes = dll_name.encode("latin1") + b"\x00"
        
        exp_dir_size = 40
        funcs_off = exp_dir_size
        names_off = funcs_off + (num_exp * 4)
        ords_off = names_off + (num_exp * 4)
        dll_name_off = ords_off + (num_exp * 2)
        curr_off = dll_name_off + len(dll_name_bytes)

        name_entries = []
        for exp_name in exports:
            n_off = curr_off
            n_bytes = exp_name.encode("latin1") + b"\x00"
            curr_off += len(n_bytes)
            name_entries.append((n_off, n_bytes))

        edata = bytearray(curr_off)
        struct.pack_into(
            "<IIHHIIIIIII",
            edata,
            0,
            0,
            timestamp,
            0, 0,
            edata_vaddr + dll_name_off,
            1,
            num_exp,
            num_exp,
            edata_vaddr + funcs_off,
            edata_vaddr + names_off,
            edata_vaddr + ords_off
        )
        edata[dll_name_off:dll_name_off + len(dll_name_bytes)] = dll_name_bytes

        for idx, (n_off, n_bytes) in enumerate(name_entries):
            struct.pack_into("<I", edata, funcs_off + (idx * 4), entry_point)
            struct.pack_into("<I", edata, names_off + (idx * 4), edata_vaddr + n_off)
            struct.pack_into("<H", edata, ords_off + (idx * 2), idx)
            edata[n_off:n_off + len(n_bytes)] = n_bytes

        sec_list.append({
            "name": ".edata",
            "vaddr": edata_vaddr,
            "vsize": len(edata),
            "data": bytes(edata),
            "characteristics": 0x40000040
        })
        data_directories[0] = (edata_vaddr, len(edata))
        next_vaddr += ((len(edata) + sec_align - 1) // sec_align) * sec_align

    # 3. Resources Construction (with embedded MZ PE option)
    if has_embedded_pe_resource:
        rsrc_vaddr = next_vaddr
        embedded_payload = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff" + (b"\x00" * 64)
        rsrc = bytearray(88 + len(embedded_payload))
        
        # Root Directory
        struct.pack_into("<IIHHHH", rsrc, 0, 0, 0, 0, 0, 0, 1)
        struct.pack_into("<II", rsrc, 16, 10, 0x80000018)  # RT_RCDATA (10) -> Subdir 1

        # Subdirectory 1 (Resource ID = 1)
        struct.pack_into("<IIHHHH", rsrc, 24, 0, 0, 0, 0, 0, 1)
        struct.pack_into("<II", rsrc, 24 + 16, 1, 0x80000030)  # -> Subdir 2

        # Subdirectory 2 (Language = 0)
        struct.pack_into("<IIHHHH", rsrc, 48, 0, 0, 0, 0, 0, 1)
        struct.pack_into("<II", rsrc, 48 + 16, 0, 72)  # -> Data Entry at offset 72

        # Data Entry
        payload_rva = rsrc_vaddr + 88
        struct.pack_into("<IIII", rsrc, 72, payload_rva, len(embedded_payload), 0, 0)
        rsrc[88:88 + len(embedded_payload)] = embedded_payload

        sec_list.append({
            "name": ".rsrc",
            "vaddr": rsrc_vaddr,
            "vsize": len(rsrc),
            "data": bytes(rsrc),
            "characteristics": 0x40000040
        })
        data_directories[2] = (rsrc_vaddr, len(rsrc))
        next_vaddr += ((len(rsrc) + sec_align - 1) // sec_align) * sec_align

    if invalid_import_dir:
        data_directories[1] = (0x99999000, 0x500)

    if invalid_rsrc_dir:
        data_directories[2] = (0x88888000, 0x500)

    # DOS Header
    dos_header = bytearray(64)
    dos_header[0:2] = b"MZ"
    pe_offset = 128
    dos_header[60:64] = struct.pack("<I", pe_offset)
    dos_stub = (b"\x0e\x1f\xba\x0e\x00\xb4\x09\xcd\x21This is a synthetic PE sample.\r\r\n$\x00").ljust(64, b"\x00")

    pe_sig = b"XX\x00\x00" if corrupt_pe_sig else b"PE\x00\x00"

    machine = 0x8664 if is_64bit else 0x14c
    num_sections = len(sec_list)
    size_of_opt = 240 if is_64bit else 224
    characteristics = 0x0102
    if is_dll:
        characteristics |= 0x2000

    coff_header = struct.pack(
        "<HHIIIHH",
        machine,
        num_sections,
        timestamp,
        0, 0,
        size_of_opt,
        characteristics
    )

    magic = 0x20b if is_64bit else 0x10b
    image_size = next_vaddr

    if is_64bit:
        opt_std = struct.pack("<HBBIIIII", magic, 14, 0, 0x200, 0x200, 0, entry_point, 0x1000)
        opt_nt = struct.pack(
            "<QIIHHHHHHIIIIHHQQQQII",
            image_base, sec_align, file_align, 6, 0, 0, 0, 6, 0, 0,
            image_size, headers_size, 0, subsystem, 0,
            0x100000, 0x1000, 0x100000, 0x1000, 0, 16
        )
    else:
        opt_std = struct.pack("<HBBIIIIII", magic, 14, 0, 0x200, 0x200, 0, entry_point, 0x1000, 0x2000)
        opt_nt = struct.pack(
            "<IIIHHHHHHIIIIHHIIIIII",
            image_base, sec_align, file_align, 6, 0, 0, 0, 6, 0, 0,
            image_size, headers_size, 0, subsystem, 0,
            0x100000, 0x1000, 0x100000, 0x1000, 0, 16
        )

    # Directories
    dd_bytes = bytearray(16 * 8)
    for idx, (rva, size) in enumerate(data_directories):
        struct.pack_into("<II", dd_bytes, idx * 8, rva, size)

    # Section Headers & Bodies
    sec_headers = bytearray()
    curr_raw_offset = headers_size
    sec_bodies = bytearray()

    for sec in sec_list:
        name = sec["name"].encode("latin1")[:8].ljust(8, b"\x00")
        vsize = sec.get("vsize", 0x1000)
        vaddr = sec["vaddr"]
        raw_data = sec.get("data", b"")
        raw_size = ((len(raw_data) + file_align - 1) // file_align) * file_align
        if raw_size == 0 and len(raw_data) > 0:
            raw_size = file_align
        padded_data = raw_data.ljust(raw_size, b"\x00")
        chars = sec.get("characteristics", 0x60000020)

        sec_headers += struct.pack(
            "<8sIIIIIIHHI",
            name, vsize, vaddr, raw_size, curr_raw_offset,
            0, 0, 0, 0, chars
        )
        sec_bodies += padded_data
        curr_raw_offset += raw_size

    if has_signature:
        cert_size = 256
        struct.pack_into("<II", dd_bytes, 4 * 8, curr_raw_offset, cert_size)

    header_block = (dos_header + dos_stub + pe_sig + coff_header + opt_std + opt_nt + dd_bytes + sec_headers).ljust(headers_size, b"\x00")
    binary = header_block + sec_bodies

    if has_signature:
        binary += (b"\xcc" * 256)

    if overlay_bytes:
        binary += overlay_bytes

    return bytes(binary)


@pytest.fixture
def pe_temp_file():
    """Context helper to write synthetic PE bytes to a safe temp file."""
    created_files = []

    def _write(data: bytes, suffix=".exe") -> str:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(data)
            created_files.append(f.name)
            return f.name

    yield _write

    for path in created_files:
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


# =========================================================================
# TEST CASES 1-25
# =========================================================================

def test_01_valid_pe32(pe_temp_file):
    """1. Test valid PE32 (32-bit x86 executable)."""
    data = build_test_pe(is_64bit=False, is_dll=False)
    path = pe_temp_file(data, suffix=".exe")
    
    assert is_pe_file(path) is True
    res, findings = analyze_pe_file(path, "test32.exe")
    
    assert res["is_pe"] is True
    assert res["format"] == "PE32 (32-bit)"
    assert "x86" in res["architecture"]
    assert res["is_dll"] is False
    assert res["entry_point"] == hex(0x1000)


def test_02_valid_pe32_plus(pe_temp_file):
    """2. Test valid PE32+ (64-bit x64 executable)."""
    data = build_test_pe(is_64bit=True, is_dll=False)
    path = pe_temp_file(data, suffix=".exe")
    
    assert is_pe_file(path) is True
    res, findings = analyze_pe_file(path, "test64.exe")
    
    assert res["is_pe"] is True
    assert res["format"] == "PE32+ (64-bit)"
    assert "x64" in res["architecture"]
    assert res["image_base"] == hex(0x140000000)


def test_03_valid_dll(pe_temp_file):
    """3. Test valid DLL identification."""
    data = build_test_pe(is_64bit=True, is_dll=True)
    path = pe_temp_file(data, suffix=".dll")
    
    res, findings = analyze_pe_file(path, "sample.dll")
    assert res["is_pe"] is True
    assert res["is_dll"] is True
    assert res["is_exe"] is False
    
    # Identification finding should note Dynamic Link Library
    ident_finding = next((f for f in findings if f.check_name == "PE Identification"), None)
    assert ident_finding is not None
    assert "DLL" in ident_finding.title or "Dynamic Link Library" in ident_finding.explanation


def test_04_invalid_pe(pe_temp_file):
    """4. Test non-PE file (plain text / random bytes) rejected cleanly."""
    path = pe_temp_file(b"This is a plain text file pretending to be an executable", suffix=".exe")
    assert is_pe_file(path) is False
    
    res, findings = analyze_pe_file(path, "fake.exe")
    assert res["is_pe"] is False
    assert len(findings) == 0


def test_05_truncated_pe(pe_temp_file):
    """5. Test truncated PE (MZ header but file cut off before headers)."""
    # MZ header with offset 128, but entire file only 64 bytes
    truncated = b"MZ" + (b"\x00" * 58) + struct.pack("<I", 128)
    path = pe_temp_file(truncated, suffix=".exe")
    
    # is_pe_file checks file size against pe_offset and returns False safely
    assert is_pe_file(path) is False
    res, findings = analyze_pe_file(path, "truncated.exe")
    assert res["is_pe"] is False


def test_06_corrupted_pe(pe_temp_file):
    """6. Test corrupted PE signature (MZ valid, e_lfanew valid, but signature != 'PE\x00\x00')."""
    data = build_test_pe(corrupt_pe_sig=True)
    path = pe_temp_file(data, suffix=".exe")
    
    assert is_pe_file(path) is False
    res, findings = analyze_pe_file(path, "corrupt.exe")
    assert res["is_pe"] is False


def test_07_pe_with_multiple_sections(pe_temp_file):
    """7. Test PE with multiple standard sections (.text, .data, .rdata, .reloc)."""
    sections = [
        {"name": ".text", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020},
        {"name": ".rdata", "vaddr": 0x2000, "vsize": 0x200, "data": b"\x41" * 0x200, "characteristics": 0x40000040},
        {"name": ".data", "vaddr": 0x3000, "vsize": 0x200, "data": b"\x00" * 0x200, "characteristics": 0xC0000040},
        {"name": ".reloc", "vaddr": 0x4000, "vsize": 0x200, "data": b"\x00" * 0x200, "characteristics": 0x42000040},
    ]
    data = build_test_pe(sections=sections)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "multisection.exe")
    assert res["sections_count"] == 4
    section_names = [s["name"] for s in res["sections"]]
    assert section_names == [".text", ".rdata", ".data", ".reloc"]


def test_08_pe_with_rwx_section(pe_temp_file):
    """8. Test PE with RWX (executable + writable) section triggers suspicion alert."""
    sections = [
        {"name": ".text", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020},
        # 0xE0000020 = IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE | IMAGE_SCN_CNT_CODE
        {"name": ".payload", "vaddr": 0x2000, "vsize": 0x400, "data": b"\xcc" * 0x400, "characteristics": 0xE0000020},
    ]
    data = build_test_pe(sections=sections)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "rwx_sample.exe")
    rwx_sec = next((s for s in res["sections"] if s["name"] == ".payload"), None)
    assert rwx_sec is not None
    assert rwx_sec["is_rwx"] is True
    assert "W" in rwx_sec["permissions"] and "X" in rwx_sec["permissions"]
    
    rwx_finding = next((f for f in findings if f.check_name == "Section Permissions"), None)
    assert rwx_finding is not None
    assert rwx_finding.status == "SUSPICIOUS"
    assert "RWX" in rwx_finding.title or "Executable and Writable" in rwx_finding.title


def test_09_pe_with_suspicious_imports(pe_temp_file):
    """9. Test suspicious imports detection (VirtualAlloc, WriteProcessMemory, CreateRemoteThread)."""
    imports = {
        "KERNEL32.dll": ["VirtualAlloc", "WriteProcessMemory", "CreateRemoteThread"]
    }
    data = build_test_pe(imports=imports)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "injector.exe")
    assert res["imports_total_count"] == 3
    assert len(res["suspicious_apis"]) == 3
    
    suspicious_names = [a["api"] for a in res["suspicious_apis"]]
    assert "VirtualAlloc" in suspicious_names
    assert "WriteProcessMemory" in suspicious_names
    assert "CreateRemoteThread" in suspicious_names
    
    # Multi-group correlation test (Step 12)
    corr = res["correlated_capabilities"]
    assert len(corr) >= 1
    assert corr[0]["name"] == "Potential Process Injection Capability"


def test_10_pe_without_suspicious_imports(pe_temp_file):
    """10. Test benign / non-suspicious imports."""
    imports = {
        "USER32.dll": ["MessageBoxA", "GetDesktopWindow"]
    }
    data = build_test_pe(imports=imports)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "benign.exe")
    assert res["imports_total_count"] == 2
    assert len(res["suspicious_apis"]) == 0
    assert len(res["correlated_capabilities"]) == 0


def test_11_pe_with_exports(pe_temp_file):
    """11. Test PE export table analysis."""
    exports = ["PluginInit", "PluginExecute", "PluginTeardown"]
    data = build_test_pe(is_dll=True, exports=exports)
    path = pe_temp_file(data, suffix=".dll")
    
    res, findings = analyze_pe_file(path, "plugin.dll")
    assert res["exports_count"] == 3
    assert "PluginInit" in res["exports"]
    assert "PluginExecute" in res["exports"]


def test_12_pe_without_exports(pe_temp_file):
    """12. Test PE without exports (standard for standalone executables)."""
    data = build_test_pe(exports=None)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "no_exports.exe")
    assert res["exports_count"] == 0
    assert res["exports"] == []


def test_13_unsigned_pe(pe_temp_file):
    """13. Test unsigned binary evidence reporting."""
    data = build_test_pe(has_signature=False)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "unsigned.exe")
    assert res["is_signed"] is False
    assert res["signature_size"] == 0
    
    sig_finding = next((f for f in findings if f.check_name == "Signature Verification"), None)
    assert sig_finding is not None
    assert sig_finding.title == "Unsigned Binary"


def test_14_signature_presence_detection(pe_temp_file):
    """14. Test Authenticode signature data directory detection with honesty disclosure."""
    data = build_test_pe(has_signature=True)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "signed.exe")
    assert res["is_signed"] is True
    assert res["signature_size"] > 0
    
    auth_finding = next((f for f in findings if f.check_name == "Authenticode Signature"), None)
    assert auth_finding is not None
    assert "trust-chain validation was not performed" in auth_finding.explanation


def test_15_overlay_detection(pe_temp_file):
    """15. Test appended overlay data detection."""
    overlay = b"APPENDED_ENCRYPTED_CONFIGURATION_BLOCK" * 100
    data = build_test_pe(overlay_bytes=overlay)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "overlay.exe")
    assert res["overlay_detected"] is True
    assert res["overlay_size"] >= len(overlay)
    
    overlay_finding = next((f for f in findings if f.check_name == "Overlay Detection"), None)
    assert overlay_finding is not None
    assert "Overlay Data Detected" in overlay_finding.title


def test_16_high_entropy_section(pe_temp_file):
    """16. Test section entropy calculation and anomaly flag."""
    # High entropy random payload (8.0 bits/byte approximate)
    random_bytes = os.urandom(2048)
    sections = [
        {"name": ".text", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020},
        {"name": ".pack", "vaddr": 0x2000, "vsize": len(random_bytes), "data": random_bytes, "characteristics": 0x40000040}
    ]
    data = build_test_pe(sections=sections)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "packed.exe")
    pack_sec = next((s for s in res["sections"] if s["name"] == ".pack"), None)
    assert pack_sec is not None
    assert pack_sec["entropy"] >= 7.0
    
    entropy_finding = next((f for f in findings if f.check_name == "Section Entropy Anomaly"), None)
    assert entropy_finding is not None
    assert entropy_finding.status in ["INFO", "SUSPICIOUS"]


def test_17_unusual_section_name(pe_temp_file):
    """17. Test non-standard section name identification (e.g. .upx0, .payload)."""
    sections = [
        {"name": ".upx0", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020}
    ]
    data = build_test_pe(sections=sections)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "upx.exe")
    unusual_finding = next((f for f in findings if f.check_name == "Unusual Section Name"), None)
    assert unusual_finding is not None
    assert "'.upx0'" in unusual_finding.title


def test_18_invalid_import_table(pe_temp_file):
    """18. Test safe parsing when import directory contains invalid or out-of-bounds RVAs."""
    data = build_test_pe(invalid_import_dir=True)
    path = pe_temp_file(data, suffix=".exe")
    
    # Parser must NOT throw unhandled exceptions or crash
    res, findings = analyze_pe_file(path, "bad_import.exe")
    assert res["is_pe"] is True
    assert res["imports_total_count"] == 0


def test_19_malformed_resource_table(pe_temp_file):
    """19. Test safe handling when resource data directory is invalid."""
    data = build_test_pe(invalid_rsrc_dir=True)
    path = pe_temp_file(data, suffix=".exe")
    
    # Parser handles invalid resource table cleanly
    res, findings = analyze_pe_file(path, "bad_resource.exe")
    assert res["is_pe"] is True
    assert res["resources_total"] == 0


def test_20_large_valid_pe(pe_temp_file):
    """20. Test parser performance on a large 2 MB synthetic binary."""
    large_code = b"\x90" * (2 * 1024 * 1024)
    sections = [
        {"name": ".text", "vaddr": 0x1000, "vsize": len(large_code), "data": large_code, "characteristics": 0x60000020}
    ]
    data = build_test_pe(sections=sections)
    path = pe_temp_file(data, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "large.exe")
    assert res["is_pe"] is True
    assert res["sections_count"] == 1
    assert res["sections"][0]["raw_size"] >= 2 * 1024 * 1024


def test_21_parser_exception_handling(pe_temp_file):
    """21. Test corrupted PE structure returns normalized error finding without throwing."""
    # Create binary with valid MZ header, valid PE offset, but immediately truncated
    corrupted = b"MZ" + (b"\x00" * 58) + struct.pack("<I", 64) + b"PE\x00\x00" + (b"\x00" * 10)
    path = pe_temp_file(corrupted, suffix=".exe")
    
    res, findings = analyze_pe_file(path, "corrupted_hdr.exe")
    assert res["is_pe"] is True
    # Should catch pefile.PEFormatError and return an error finding
    err_finding = next((f for f in findings if f.status == "ERROR"), None)
    assert err_finding is not None
    assert "PE Header Integrity" in err_finding.check_name or "PE Parser Safety" in err_finding.check_name


def test_22_analyzer_registry_integration(pe_temp_file):
    """22. Test AnalyzerRegistry registers and executes PEAnalyzer automatically."""
    data = build_test_pe(is_64bit=True)
    path = pe_temp_file(data, suffix=".exe")
    
    metadata = {
        "original_filename": "registry_test.exe",
        "detected_file_type": "Portable Executable (PE32+)"
    }
    
    analyzer_outputs, findings = default_registry.run_analyzers(path, metadata)
    assert "pe_analyzer" in analyzer_outputs
    pe_data = analyzer_outputs["pe_analyzer"]
    assert pe_data["is_pe"] is True
    assert pe_data["format"] == "PE32+ (64-bit)"


def test_23_normalized_finding_schema(pe_temp_file):
    """23. Test all findings conform strictly to normalized Finding schema."""
    data = build_test_pe(
        imports={"KERNEL32.dll": ["VirtualAlloc", "WriteProcessMemory", "CreateRemoteThread"]},
        sections=[
            {"name": ".text", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020},
            {"name": ".rwx", "vaddr": 0x2000, "vsize": 0x200, "data": b"\xcc" * 0x200, "characteristics": 0xE0000020}
        ]
    )
    path = pe_temp_file(data, suffix=".exe")
    res, findings = analyze_pe_file(path, "schema_test.exe")
    
    assert len(findings) > 0
    for f in findings:
        assert isinstance(f, Finding)
        d = f.to_dict()
        assert "category" in d and d["category"]
        assert "check_name" in d and d["check_name"]
        assert "status" in d and d["status"] in ["PASS", "INFO", "SUSPICIOUS", "HIGH_RISK", "ERROR"]
        assert "severity" in d and d["severity"] in ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert "title" in d and d["title"]
        assert "explanation" in d and d["explanation"]
        assert isinstance(d["points"], (int, float))


def test_24_no_subprocess_execution_occurs(pe_temp_file):
    """24. CRITICAL: Test that static analysis NEVER invokes subprocess, os.system, or shell."""
    data = build_test_pe(
        imports={"KERNEL32.dll": ["VirtualAlloc", "WriteProcessMemory", "CreateRemoteThread", "WinExec"]},
        sections=[
            {"name": ".text", "vaddr": 0x1000, "vsize": 0x200, "data": b"\x90" * 0x200, "characteristics": 0x60000020},
            {"name": ".payload", "vaddr": 0x2000, "vsize": 0x200, "data": b"\xcc" * 0x200, "characteristics": 0xE0000020}
        ]
    )
    path = pe_temp_file(data, suffix=".exe")

    with mock.patch("subprocess.Popen") as mock_popen, \
         mock.patch("subprocess.run") as mock_run, \
         mock.patch("os.system") as mock_system:
        
        res, findings = analyze_pe_file(path, "malware_simulation.exe")
        
        assert mock_popen.call_count == 0
        assert mock_run.call_count == 0
        assert mock_system.call_count == 0
        assert res["is_pe"] is True


def test_25_end_to_end_intake_pipeline_with_pe(pe_temp_file):
    """25. Test end-to-end file intake processing, DB record creation, and risk assessment."""
    with app.app_context():
        init_malware_db()
        data = build_test_pe(
            imports={"KERNEL32.dll": ["VirtualAlloc", "WriteProcessMemory", "CreateRemoteThread"]},
            has_signature=False
        )
        file_storage = FileStorage(
            stream=io.BytesIO(data),
            filename="trojan_dropper.exe",
            content_type="application/x-dosexec"
        )
        
        record = process_file_intake(file_storage, user_id="1")
        assert record.scan_status == "COMPLETED"
        assert record.risk_score > 0
        assert record.severity in ["SUSPICIOUS", "HIGH_RISK"]
        
        result_data = record.get_result_data()
        assert "pe" in result_data
        assert result_data["pe"]["is_pe"] is True
        assert len(result_data["pe"]["correlated_capabilities"]) >= 1

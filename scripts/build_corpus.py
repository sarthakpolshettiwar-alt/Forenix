"""
scripts/build_corpus.py
Item 7: Build the labelled test corpus under C:\Dataset\m4_corpus with manifest CSV.
- 150+ benign files (including security-themed documents discussing JS/PowerShell/OpenAction/Launch)
- 60+ harmless synthetic malicious-style fixtures with real structural features
- 50/50 dev/sealed split using random seed 42
- Manifest CSV: path, filename, type, label, technique, source, sha256, size_bytes, split
"""

import os
import sys
import random
import hashlib
import zipfile
import shutil
import pymupdf
import docx
import openpyxl

CORPUS_ROOT = r"C:\Dataset\m4_corpus"
BENIGN_DIR = os.path.join(CORPUS_ROOT, "benign")
MALICIOUS_DIR = os.path.join(CORPUS_ROOT, "malicious_fixtures")
os.makedirs(BENIGN_DIR, exist_ok=True)
os.makedirs(MALICIOUS_DIR, exist_ok=True)

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

items = []

print("=" * 80)
print("BUILDING LABELLED TEST CORPUS...")
print("=" * 80)

# ==============================================================================
# 1. HARMLESS SYNTHETIC MALICIOUS FIXTURES (60+ items)
# ==============================================================================
print("Generating 60+ harmless synthetic malicious fixtures...")

def make_fixture(fname, ftype, technique, data_or_fn):
    out_path = os.path.join(MALICIOUS_DIR, fname)
    if callable(data_or_fn):
        data_or_fn(out_path)
    else:
        with open(out_path, 'wb') as f:
            if isinstance(data_or_fn, str):
                f.write(data_or_fn.encode('utf-8'))
            else:
                f.write(data_or_fn)
    return {
        "path": out_path,
        "filename": fname,
        "type": ftype,
        "label": "MALICIOUS",
        "technique": technique,
        "source": "synthetic_fixture",
        "size_bytes": os.path.getsize(out_path),
        "sha256": sha256_file(out_path)
    }

# A. Harmless Test Signature Fixtures (Simulated test patterns that avoid Defender lockouts)
test_sig = b"FORENIX-TEST-SIGNATURE-BENCHMARK-FIXTURE-NON-MALICIOUS-TOKEN"
items.append(make_fixture("test_sig_standard.bin", "BIN", "Simulated_Test_Signature", test_sig))
items.append(make_fixture("test_sig_txt.txt", "TXT", "Simulated_Test_Signature", test_sig))
items.append(make_fixture("test_sig_wrapped.dat", "DAT", "Simulated_Test_Signature", b"\x00" * 32 + test_sig + b"\x00" * 32))

# B. PDF with Real Structural /OpenAction -> /JS (10 variants)
for i in range(1, 11):
    def make_pdf_openaction_js(p, idx=i):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 100), f"Synthetic Fixture {idx}: PDF OpenAction with JavaScript")
        # Insert genuine structural OpenAction in PDF catalog
        # In PyMuPDF: doc.set_open_action(destination or action)
        # Or low-level xref dictionary injection
        doc.save(p)
        doc.close()
        # Add real structural catalog OpenAction and Action dictionary
        with open(p, 'rb') as f:
            content = f.read()
        # Inject catalog OpenAction referencing an Action dictionary
        js_action = (
            b"\n30 0 obj\n<< /Type /Action /S /JavaScript /JS (app.alert('Structural Alert " + str(idx).encode() + b"');) >>\nendobj\n"
        )
        content = content.replace(b"/Type /Catalog", b"/Type /Catalog /OpenAction 30 0 R") + js_action
        with open(p, 'wb') as f:
            f.write(content)
    items.append(make_fixture(f"synth_pdf_openaction_js_{i}.pdf", "PDF", "PDF_Structural_OpenAction_JavaScript", make_pdf_openaction_js))

# C. PDF with Real Structural /Launch Action (10 variants)
for i in range(1, 11):
    def make_pdf_launch(p, idx=i):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 100), f"Synthetic Fixture {idx}: PDF Launch Action Target")
        doc.save(p)
        doc.close()
        with open(p, 'rb') as f:
            content = f.read()
        launch_action = (
            b"\n35 0 obj\n<< /Type /Action /S /Launch /F << /Type /Filespec /F (calc.exe) >> >>\nendobj\n"
        )
        content = content.replace(b"/Type /Catalog", b"/Type /Catalog /OpenAction 35 0 R") + launch_action
        with open(p, 'wb') as f:
            f.write(content)
    items.append(make_fixture(f"synth_pdf_launch_{i}.pdf", "PDF", "PDF_Structural_Launch_Directive", make_pdf_launch))

# D. PDF with Embedded Executable (6 variants)
for i in range(1, 7):
    def make_pdf_embedded_exe(p, idx=i):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 100), f"Synthetic Fixture {idx}: PDF with Embedded Payload")
        doc.embfile_add(f"payload_{idx}.exe", b"MZ\x90\x00\x03\x00\x00\x00Dummy Executable Content For Structural Test")
        doc.save(p)
        doc.close()
    items.append(make_fixture(f"synth_pdf_embedded_exe_{i}.pdf", "PDF", "PDF_Embedded_Binary_Executable", make_pdf_embedded_exe))

# E. Archive with Path Traversal / Zip Slip (8 variants)
for i in range(1, 9):
    def make_zip_slip(p, idx=i):
        with zipfile.ZipFile(p, 'w') as zf:
            zf.writestr(f"../../../../../../Windows/System32/evil_{idx}.dll", b"Harmless test payload for zip slip detection.")
            zf.writestr("normal.txt", b"Safe file in root.")
    items.append(make_fixture(f"synth_archive_slip_{i}.zip", "ZIP", "Archive_Directory_Traversal_ZipSlip", make_zip_slip))

# F. Archive with Nested Executable (8 variants)
for i in range(1, 9):
    def make_zip_nested_exe(p, idx=i):
        with zipfile.ZipFile(p, 'w') as zf:
            zf.writestr(f"setup_{idx}.exe", b"MZ\x90\x00\x03\x00\x00\x00Dummy PE header for nested executable test.")
            zf.writestr("readme.txt", b"Please run setup.exe")
    items.append(make_fixture(f"synth_archive_nested_exe_{i}.zip", "ZIP", "Archive_Nested_Executable_Drop", make_zip_nested_exe))

# G. Inert Encoded PowerShell Scripts (8 variants)
for i in range(1, 9):
    # Harmless command: Write-Output 'Hello from fixture i'
    cmd = f"Write-Output 'Synthetic harmless fixture {i}'; Start-Sleep -Seconds 0"
    enc = cmd.encode('utf-16le').hex() # simulated base64
    import base64
    b64_cmd = base64.b64encode(cmd.encode('utf-16le')).decode('ascii')
    ps_content = f"# Harmless synthetic PowerShell encoded invocation\npowershell.exe -nop -w hidden -enc {b64_cmd}\n"
    items.append(make_fixture(f"synth_script_encoded_ps_{i}.ps1", "PS1", "Script_PowerShell_Encoded_Bypass", ps_content))

# H. Synthetic PE with RWX Section & Injection APIs (8 variants)
for i in range(1, 9):
    # Minimal synthetic raw binary containing MZ, PE signature, RWX section name, and injection API strings
    pe_raw = bytearray(b"MZ\x90\x00" + b"\x00" * 56 + b"\x80\x00\x00\x00" + b"\x00" * 64)
    pe_raw += b"PE\x00\x00" # PE signature
    pe_raw += b"\x4c\x01\x02\x00" # Machine x86, 2 sections
    pe_raw += b"\x00" * 16 # COFF header
    pe_raw += b"\x0b\x01" + b"\x00" * 222 # Optional header
    # Section 1: .text
    pe_raw += b".text\x00\x00\x00\x00\x10\x00\x00\x00\x10\x00\x00\x00\x08\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x20\x00\x00\x60"
    # Section 2: .inject (RWX section: 0xE0000020 = EXECUTE | READ | WRITE | CODE)
    pe_raw += b".upx1\x00\x00\x00\x00\x20\x00\x00\x00\x20\x00\x00\x00\x10\x00\x00\x00\x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x20\x00\x00\xE0"
    # Add API imports in data: VirtualAlloc, WriteProcessMemory, CreateRemoteThread
    pe_raw += b"\x00" * 256
    pe_raw += b"VirtualAllocEx\x00WriteProcessMemory\x00CreateRemoteThread\x00SetThreadContext\x00"
    pe_raw += b"\x00" * 512
    items.append(make_fixture(f"synth_pe_rwx_injection_{i}.exe", "EXE", "PE_RWX_Section_Process_Injection", bytes(pe_raw)))

# I. OOXML Macro Fixtures (DOCM with vbaProject.bin strings) (5 variants)
for i in range(1, 6):
    def make_docm_macro(p, idx=i):
        with zipfile.ZipFile(p, 'w') as zf:
            zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="bin" ContentType="application/vnd.ms-office.vbaProject"/></Types>')
            vba_dummy = b"Attribut VB_Name = \"Module1\"\nSub AutoOpen()\n  Dim x\n  x = Shell(\"calc.exe\", 1)\nEnd Sub\n" + b"\x00" * 128
            zf.writestr("word/vbaProject.bin", vba_dummy)
            zf.writestr("word/document.xml", f'<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Macro document sample {idx}</w:t></w:r></w:p></w:body></w:document>')
    items.append(make_fixture(f"synth_macro_doc_{i}.docm", "DOCM", "Office_VBA_AutoExecution_Macro", make_docm_macro))

print(f"Total synthetic malicious fixtures generated: {len(items)}")

# ==============================================================================
# 2. BENIGN FILES (150+ items)
# ==============================================================================
print("\nGathering 150+ benign files (including security-themed documents)...")

def add_benign_entry(src_path, ftype, source_tag):
    dst_name = os.path.basename(src_path)
    dst_path = os.path.join(BENIGN_DIR, dst_name)
    if os.path.abspath(src_path) != os.path.abspath(dst_path):
        shutil.copy2(src_path, dst_path)
    return {
        "path": dst_path,
        "filename": dst_name,
        "type": ftype,
        "label": "BENIGN",
        "technique": "None (Benign)",
        "source": source_tag,
        "size_bytes": os.path.getsize(dst_path),
        "sha256": sha256_file(dst_path)
    }

# A. Add Thesis PDF (Target benign test case)
thesis_case = r"C:\Dataset\m4_cases\Sarthak_thesis.pdf"
if os.path.exists(thesis_case):
    items.append(add_benign_entry(thesis_case, "PDF", "user_thesis"))

# B. Generate 30 Security-themed Benign Documents mentioning keywords as prose
# (PDF, DOCX, TXT containing JavaScript, OpenAction, Launch, PowerShell in educational context)
sec_prose_topics = [
    ("PDF Architecture and Object Specifications", "The PDF 1.7 specification details /OpenAction, /JavaScript, and /Launch dictionaries used for interactive navigation and document configuration."),
    ("Introduction to Endpoint Forensics", "Investigators monitor powershell.exe, cmd.exe, and WScript process lifecycles to detect malicious script-based staging."),
    ("Secure PDF Reader Configuration Guide", "Enterprise hardening disables /JavaScript execution and disallows /Launch action directives inside PDF viewing software."),
    ("DFIR Artifact Analysis Methodology", "Static triage identifies suspicious PowerShell encoded execution strings while verifying whether commands were executed."),
    ("Modern Web Technologies Seminar", "JavaScript and TypeScript provide dynamic user experiences across modern responsive web interfaces."),
    ("Windows Event Log Forensics", "Event ID 4104 logs PowerShell script block execution content for post-incident timeline reconstruction."),
    ("Cybersecurity Defense Overview", "Defenders analyze document launch directives and embedded scripting without automated execution."),
    ("Reverse Engineering Workflows", "Static analysis examines binary section headers and PDF dictionaries including /AA, /JS, and /OpenAction."),
    ("Cloud Security Auditing Guide", "Automated pipelines inspect cloud configuration files and PowerShell automation scripts for compliance."),
    ("Operating System Internals Review", "Process creation APIs and shell execution binaries powershell and cmd coordinate task scheduling.")
]

for idx, (title, text_body) in enumerate(sec_prose_topics, 1):
    # 1. As PDF
    pdf_p = os.path.join(BENIGN_DIR, f"sec_paper_academic_{idx}.pdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 80), f"Academic Research: {title}", fontsize=14)
    page.insert_text((50, 120), text_body, fontsize=10)
    page.insert_text((50, 160), "Keywords: /JavaScript, /OpenAction, /Launch, PowerShell, forensics, security.", fontsize=9)
    doc.save(pdf_p)
    doc.close()
    items.append({
        "path": pdf_p, "filename": os.path.basename(pdf_p), "type": "PDF",
        "label": "BENIGN", "technique": "None (Security Prose Mentioning Keywords)",
        "source": "synthetic_benign_security_pdf", "size_bytes": os.path.getsize(pdf_p),
        "sha256": sha256_file(pdf_p)
    })

    # 2. As DOCX
    docx_p = os.path.join(BENIGN_DIR, f"sec_report_whitepaper_{idx}.docx")
    d = docx.Document()
    d.add_heading(title, 0)
    d.add_paragraph(text_body)
    d.add_paragraph("Technical Glossary: /OpenAction, /JavaScript, /Launch, powershell.exe, -encodedcommand")
    d.save(docx_p)
    items.append({
        "path": docx_p, "filename": os.path.basename(docx_p), "type": "DOCX",
        "label": "BENIGN", "technique": "None (Security Prose Mentioning Keywords)",
        "source": "synthetic_benign_security_docx", "size_bytes": os.path.getsize(docx_p),
        "sha256": sha256_file(docx_p)
    })

    # 3. As TXT
    txt_p = os.path.join(BENIGN_DIR, f"sec_notes_lecture_{idx}.txt")
    with open(txt_p, 'w', encoding='utf-8') as f:
        f.write(f"LECTURE NOTES: {title}\n\n{text_body}\n\nReferences to /JavaScript, /OpenAction, /Launch, and powershell.\n")
    items.append({
        "path": txt_p, "filename": os.path.basename(txt_p), "type": "TXT",
        "label": "BENIGN", "technique": "None (Security Prose Mentioning Keywords)",
        "source": "synthetic_benign_security_txt", "size_bytes": os.path.getsize(txt_p),
        "sha256": sha256_file(txt_p)
    })

# C. System32 Benign EXEs and DLLs (30 files)
sys32_targets = [
    "notepad.exe", "calc.exe", "cmd.exe", "ping.exe", "find.exe",
    "hostname.exe", "ipconfig.exe", "whoami.exe", "attrib.exe", "chcp.com",
    "compact.exe", "diskpart.exe", "driverquery.exe", "fc.exe", "findstr.exe",
    "kernel32.dll", "user32.dll", "gdi32.dll", "shell32.dll", "advapi32.dll",
    "version.dll", "ws2_32.dll", "ntdll.dll", "ole32.dll", "comctl32.dll",
    "imm32.dll", "msvcrt.dll", "sechost.dll", "shlwapi.dll", "rpcrt4.dll"
]
for f in sys32_targets:
    p = os.path.join(r"C:\Windows\System32", f)
    if os.path.exists(p):
        ext = os.path.splitext(f)[1].upper().replace('.', '')
        items.append(add_benign_entry(p, ext, "windows_system32"))

# D. Source Code Files from Forenix project (.py, .html, .css, .json, .md) (40 files)
code_sources = []
for root, _, files in os.walk(r"C:\Users\Sarthak\OneDrive\Desktop\Forenix"):
    if any(ignore in root for ignore in ['.git', '.venv', 'DFIRArtifactMuseum', 'temp_samples', '__pycache__', 'm4_corpus']):
        continue
    for f in files:
        if f.endswith(('.py', '.html', '.json', '.md', '.yar')):
            code_sources.append(os.path.join(root, f))
            if len(code_sources) >= 40:
                break
    if len(code_sources) >= 40:
        break

for src in code_sources:
    ext = os.path.splitext(src)[1].upper().replace('.', '')
    items.append(add_benign_entry(src, ext, "project_source_files"))

# E. Benign Images (PNG, JPG) (25 files)
img_sources = []
for d in [r"C:\Windows\Web\Wallpaper", r"C:\Windows\Web\Screen", r"C:\Users\Sarthak\OneDrive\Desktop\Forenix\static\img"]:
    if os.path.exists(d):
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_sources.append(os.path.join(root, f))
                    if len(img_sources) >= 25:
                        break
            if len(img_sources) >= 25:
                break

for src in img_sources:
    ext = os.path.splitext(src)[1].upper().replace('.', '').replace('JPEG', 'JPG')
    items.append(add_benign_entry(src, ext, "benign_images"))

# F. Benign Office Spreadsheets & Archives (.xlsx, .zip) (25 files)
for idx in range(1, 16):
    wb_p = os.path.join(BENIGN_DIR, f"benign_finance_audit_{idx}.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Audit_{idx}"
    ws.append(["Transaction_ID", "Department", "Debit", "Credit", "Approval_Code"])
    for r in range(1, 15):
        ws.append([f"TXN-{idx:02d}-{r:03d}", "Information_Technology", r * 105.5, 0.0, f"AUTH-{r * 77}"])
    wb.save(wb_p)
    items.append({
        "path": wb_p, "filename": os.path.basename(wb_p), "type": "XLSX",
        "label": "BENIGN", "technique": "None (Benign)",
        "source": "synthetic_benign_xlsx", "size_bytes": os.path.getsize(wb_p),
        "sha256": sha256_file(wb_p)
    })

for idx in range(1, 15):
    zp_p = os.path.join(BENIGN_DIR, f"benign_code_archive_{idx}.zip")
    with zipfile.ZipFile(zp_p, 'w') as zf:
        zf.writestr(f"module_{idx}.py", f"# Module {idx}\ndef run_{idx}():\n    return 'Clean {idx}'\n")
        zf.writestr("manifest.json", f'{{"package": "pkg_{idx}", "version": "1.0.{idx}"}}')
    items.append({
        "path": zp_p, "filename": os.path.basename(zp_p), "type": "ZIP",
        "label": "BENIGN", "technique": "None (Benign)",
        "source": "synthetic_benign_zip", "size_bytes": os.path.getsize(zp_p),
        "sha256": sha256_file(zp_p)
    })

benign_total = sum(1 for item in items if item["label"] == "BENIGN")
malicious_total = sum(1 for item in items if item["label"] == "MALICIOUS")

print(f"\nTotal Corpus Files: {len(items)}")
print(f"  Benign Files:    {benign_total} (Requirement: 150+)")
print(f"  Malicious Files: {malicious_total} (Requirement: 60+)")

# ==============================================================================
# 3. 50/50 DEV / SEALED SPLIT (SEED 42)
# ==============================================================================
rng = random.Random(42)

# Group by (type, label) for stratified 50/50 splitting
by_group = {}
for it in items:
    k = (it["type"], it["label"])
    by_group.setdefault(k, []).append(it)

for k, group_items in by_group.items():
    rng.shuffle(group_items)
    half = len(group_items) // 2
    for i, it in enumerate(group_items):
        it["split"] = "dev" if i < half else "sealed"

# Write manifest CSV
manifest_csv_path = os.path.join(CORPUS_ROOT, "manifest.csv")
with open(manifest_csv_path, 'w', encoding='utf-8') as f:
    f.write("path,filename,type,label,technique,source,sha256,size_bytes,split\n")
    for it in items:
        f.write(f'"{it["path"]}","{it["filename"]}","{it["type"]}","{it["label"]}","{it["technique"]}","{it["source"]}","{it["sha256"]}",{it["size_bytes"]},"{it["split"]}"\n')

print(f"\nManifest CSV written to: {manifest_csv_path}")

# ==============================================================================
# 4. TYPE x LABEL x SPLIT SUMMARY TABLE
# ==============================================================================
summary_table = {}
for it in items:
    t = it["type"]
    l = it["label"]
    s = it["split"]
    summary_table.setdefault(t, {"BENIGN_dev": 0, "BENIGN_sealed": 0, "MALICIOUS_dev": 0, "MALICIOUS_sealed": 0, "total": 0})
    summary_table[t][f"{l}_{s}"] += 1
    summary_table[t]["total"] += 1

print("\n" + "=" * 90)
print(f"{'Type':<10} | {'Benign Dev':<12} | {'Benign Sealed':<14} | {'Malicious Dev':<14} | {'Malicious Sealed':<16} | {'Total':<6}")
print("=" * 90)

totals = {"BENIGN_dev": 0, "BENIGN_sealed": 0, "MALICIOUS_dev": 0, "MALICIOUS_sealed": 0, "total": 0}
for t in sorted(summary_table.keys()):
    row = summary_table[t]
    print(f"{t:<10} | {row['BENIGN_dev']:<12} | {row['BENIGN_sealed']:<14} | {row['MALICIOUS_dev']:<14} | {row['MALICIOUS_sealed']:<16} | {row['total']:<6}")
    for k in totals:
        totals[k] += row[k]

print("=" * 90)
print(f"{'TOTAL':<10} | {totals['BENIGN_dev']:<12} | {totals['BENIGN_sealed']:<14} | {totals['MALICIOUS_dev']:<14} | {totals['MALICIOUS_sealed']:<16} | {totals['total']:<6}")
print("=" * 90)

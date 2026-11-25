"""
scripts/benchmark_entropy.py
Item 4: Benchmark whole-file Shannon entropy for 30 benign local files of varied types
(PDF, DOCX, XLSX, PNG, JPG, ZIP, PY, TXT, EXE/DLL from System32).
"""

import os
import sys
import math
from collections import Counter

def calculate_shannon_entropy(filepath):
    with open(filepath, 'rb') as f:
        data = f.read()
    if not data:
        return 0.0
    length = len(data)
    counts = Counter(data)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 4)

# Candidate sources
candidates = [
    # PDFs
    r"C:\Dataset\m4_cases\Sarthak_thesis.pdf",
    r"C:\Windows\System32\license.rtf", # fallback
]

# Search for benign files on the system
search_specs = {
    '.pdf': [r"C:\Dataset\m4_cases", r"C:\Users\Sarthak\OneDrive\Desktop", r"C:\Users\Sarthak\Downloads"],
    '.docx': [r"C:\Users\Sarthak\OneDrive\Desktop", r"C:\Users\Sarthak\Documents", r"C:\Users\Sarthak\Downloads"],
    '.xlsx': [r"C:\Users\Sarthak\OneDrive\Desktop", r"C:\Users\Sarthak\Documents", r"C:\Users\Sarthak\Downloads"],
    '.png': [r"C:\Windows\Web\Screen", r"C:\Users\Sarthak\OneDrive\Desktop\Forenix\static\img", r"C:\Windows\System32"],
    '.jpg': [r"C:\Windows\Web\Wallpaper", r"C:\Users\Sarthak\OneDrive\Desktop\Forenix\static\img"],
    '.zip': [r"C:\Windows\System32", r"C:\envs\forenix_gpu", r"C:\Users\Sarthak\Downloads"],
    '.py': [r"C:\Users\Sarthak\OneDrive\Desktop\Forenix", r"C:\Users\Sarthak\OneDrive\Desktop\Forenix\module4"],
    '.txt': [r"C:\Users\Sarthak\OneDrive\Desktop\Forenix", r"C:\Windows"],
    '.exe': [r"C:\Windows\System32"],
    '.dll': [r"C:\Windows\System32"]
}

selected_files = []

# Helper to find files by extension
def find_files(ext, dirs, limit=4):
    found = []
    for d in dirs:
        if not os.path.exists(d):
            continue
        try:
            for root, _, files in os.walk(d):
                for f in files:
                    if f.lower().endswith(ext):
                        full_p = os.path.join(root, f)
                        try:
                            size = os.path.getsize(full_p)
                            if 50 < size < 100_000_000: # reasonable size
                                found.append(full_p)
                                if len(found) >= limit:
                                    return found
                        except Exception:
                            pass
        except Exception:
            pass
    return found

# If not enough DOCX/XLSX/ZIP/PDF exist, create benign ones with standard Python libraries
def ensure_sample_files():
    temp_dir = r"C:\Dataset\m4_corpus\benign_synth"
    os.makedirs(temp_dir, exist_ok=True)
    
    # Benign docx
    try:
        import docx
        doc_p = os.path.join(temp_dir, "benign_sample_report.docx")
        if not os.path.exists(doc_p):
            d = docx.Document()
            d.add_heading("Annual Performance Report 2026", 0)
            d.add_paragraph("This document contains legitimate corporate quarterly statistics.")
            d.save(doc_p)
    except Exception as e:
        pass

    # Benign xlsx
    try:
        import openpyxl
        for name in ["benign_expenses.xlsx", "benign_inventory.xlsx", "benign_grades.xlsx"]:
            xlsx_p = os.path.join(temp_dir, name)
            if not os.path.exists(xlsx_p):
                wb = openpyxl.Workbook()
                ws = wb.active
                ws.title = "Data"
                ws.append(["Item", "Value", "Notes"])
                for i in range(20):
                    ws.append([f"Entry_{i}", i * 15.5, "Standard audit entry"])
                wb.save(xlsx_p)
    except Exception as e:
        pass

    # Benign zip
    import zipfile
    zip_p = os.path.join(temp_dir, "benign_archive.zip")
    if not os.path.exists(zip_p):
        with zipfile.ZipFile(zip_p, 'w') as zf:
            zf.writestr("notes.txt", "Legitimate research project notes.\nMeeting on Tuesday.\n")
            zf.writestr("config.json", '{"theme": "dark", "version": "1.0"}')

    # Benign text
    txt_p = os.path.join(temp_dir, "benign_readme.txt")
    if not os.path.exists(txt_p):
        with open(txt_p, 'w') as f:
            f.write("Forenix documentation and user guide.\nSystem requirements:\nPython 3.12, 16GB RAM.\n")

ensure_sample_files()

# Gather files for each category
categories = [
    ('.pdf', 3),
    ('.docx', 3),
    ('.xlsx', 3),
    ('.png', 4),
    ('.jpg', 3),
    ('.zip', 3),
    ('.py', 4),
    ('.txt', 3),
    ('.exe', 2),
    ('.dll', 2)
]

pool = []
for ext, count in categories:
    extra_dirs = [r"C:\Dataset\m4_corpus\benign_synth"]
    all_dirs = extra_dirs + search_specs.get(ext, [])
    res = find_files(ext, all_dirs, limit=count)
    pool.extend([(ext.upper().replace('.', ''), p) for p in res])

# Truncate or select exactly 30 files
final_selection = pool[:30]

print("=" * 100)
print(f"{'Idx':<4} | {'Category':<8} | {'Size (B)':<10} | {'Entropy':<8} | {'Flagged?':<9} | {'File Name'}")
print("=" * 100)

flagged_count = 0
for idx, (cat, fpath) in enumerate(final_selection, 1):
    size = os.path.getsize(fpath)
    ent = calculate_shannon_entropy(fpath)
    flagged = "YES (>=7.2)" if ent >= 7.2 else "No (<7.2)"
    if ent >= 7.2:
        flagged_count += 1
    fname = os.path.basename(fpath)
    print(f"{idx:<4} | {cat:<8} | {size:<10} | {ent:<8.4f} | {flagged:<9} | {fname}")

print("=" * 100)
print(f"Total Benign Files: {len(final_selection)}")
print(f"Benign Files Flagged as SUSPICIOUS by current entropy threshold (>= 7.2): {flagged_count} / {len(final_selection)} ({flagged_count/len(final_selection)*100:.1f}%)")

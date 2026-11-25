"""
scripts/diagnose_root_cause.py
Item 2: Root cause analysis of the 5 score drivers on C:\Dataset\m4_cases\Sarthak_thesis.pdf
"""

import os
import sys
import re
import json
import pymupdf

THESIS_PATH = r"C:\Dataset\m4_cases\Sarthak_thesis.pdf"
if not os.path.exists(THESIS_PATH):
    print("Error: thesis file not found at", THESIS_PATH)
    sys.exit(1)

print("=" * 80)
print("ROOT CAUSE DIAGNOSIS: 5 SCORE DRIVERS ON THESIS")
print("=" * 80)

# 1. Inspect exact regexes and functions from source
print("\n--- 1. FUNCTIONS & TRIGGER LOGIC IN SOURCE ---")
print("""
[Driver 1: Embedded JavaScript (+25 pts)]
  Function: module4/services/pdf_service.py -> analyze_pdf()
  Lines:
    161: if RE_JS_ACTION.search(p_text): js_detected = True
    280: if RE_JS_ACTION.search(s_sample): js_detected = True
    307: if RE_JS_ACTION.search(raw_str): js_detected = True
  Regex: RE_JS_ACTION = re.compile(r'/JavaScript|/JS\\b|\\bjavascript:', re.IGNORECASE)

[Driver 2: Automatic OpenAction (+15 pts)]
  Function: module4/services/pdf_service.py -> analyze_pdf()
  Lines:
    166: if RE_OPEN_ACTION.search(p_text): has_open_action = True
    286: if RE_OPEN_ACTION.search(s_sample): has_open_action = True
    311: if RE_OPEN_ACTION.search(raw_str): has_open_action = True
  Regex: RE_OPEN_ACTION = re.compile(r'/OpenAction\\b|\\bOpenAction\\b', re.IGNORECASE)

[Driver 3: Launch Action Directive (+15 pts)]
  Function: module4/services/pdf_service.py -> analyze_pdf()
  Lines:
    164: if RE_LAUNCH_ACTION.search(p_text): has_launch_action = True; launch_actions_count += 1
    283: if RE_LAUNCH_ACTION.search(s_sample): has_launch_action = True; launch_actions_count += 1
    309: if RE_LAUNCH_ACTION.search(raw_str): has_launch_action = True; launch_actions_count += 1
  Regex: RE_LAUNCH_ACTION = re.compile(r'/Launch\\b|\\bLaunch\\b', re.IGNORECASE)

[Driver 4: Suspicious PowerShell IOC (+25 pts)]
  Function: module4/services/ioc_service.py -> extract_iocs()
  Lines:
    40-41: RE_POWERSHELL = re.compile(r'(?:powershell(?:\\.exe)?|pwsh(?:\\.exe)?).*?(?:-enc|-encodedcommand|-e\\s|-w\\s+hidden|-windowstyle\\s+hidden|-nop|-noprofile|-noni|-exec\\s+bypass|-ep\\s+bypass)', re.IGNORECASE)
  Scored at:
    risk_engine.py: Rule 'IOC Intelligence::Suspicious PowerShell Indicator' -> +25.0 pts

[Driver 5: YARA Match FORENIX_SUSPICIOUS_POWERSHELL (+20 pts)]
  Function: module4/services/yara_service.py -> analyze_with_yara()
  Rule: module4/services/rules/commands.yar -> FORENIX_SUSPICIOUS_POWERSHELL
  Condition: ($ps1 or $ps2 or $ps3) and (any of ($enc*) or any of ($dl*) or any of ($exec*) or any of ($flag*))
  Matches on:
    $ps1 = "powershell" ascii wide nocase
    $enc3 = "-e " ascii wide nocase
  Scored at:
    risk_engine.py: Rule 'YARA::Script / Command' -> +20.0 pts
""")

# 2. Open thesis and check matches in page text, streams, and raw bytes
doc = pymupdf.open(THESIS_PATH)

RE_JS = re.compile(r'/JavaScript|/JS\b|\bjavascript:', re.IGNORECASE)
RE_OPEN = re.compile(r'/OpenAction\b|\bOpenAction\b', re.IGNORECASE)
RE_LAUNCH = re.compile(r'/Launch\b|\bLaunch\b', re.IGNORECASE)
RE_PS_IOC = re.compile(r'(?:powershell(?:\.exe)?|pwsh(?:\.exe)?).*?(?:-enc|-encodedcommand|-e\s|-w\s+hidden|-windowstyle\s+hidden|-nop|-noprofile|-noni|-exec\s+bypass|-ep\s+bypass)', re.IGNORECASE | re.DOTALL)

print("\n--- 2. MATCHED STRINGS, OFFSETS, AND 60-CHAR CONTEXT IN PAGE TEXT ---")
page_texts = {}
for p_num in range(len(doc)):
    txt = doc[p_num].get_text()
    page_texts[p_num + 1] = txt
    
    for m in RE_JS.finditer(txt):
        start = max(0, m.start() - 25)
        end = min(len(txt), m.end() + 25)
        ctx = txt[start:end].replace('\n', ' ')
        print(f"  [Driver 1: JS] Page {p_num+1} offset {m.start()}-{m.end()}: matched '{m.group()}' | Context: \"...{ctx}...\"")

    for m in RE_OPEN.finditer(txt):
        start = max(0, m.start() - 25)
        end = min(len(txt), m.end() + 25)
        ctx = txt[start:end].replace('\n', ' ')
        print(f"  [Driver 2: OpenAction] Page {p_num+1} offset {m.start()}-{m.end()}: matched '{m.group()}' | Context: \"...{ctx}...\"")

    for m in RE_LAUNCH.finditer(txt):
        start = max(0, m.start() - 25)
        end = min(len(txt), m.end() + 25)
        ctx = txt[start:end].replace('\n', ' ')
        print(f"  [Driver 3: Launch] Page {p_num+1} offset {m.start()}-{m.end()}: matched '{m.group()}' | Context: \"...{ctx}...\"")

    for m in RE_PS_IOC.finditer(txt):
        start = max(0, m.start() - 15)
        end = min(len(txt), m.end() + 15)
        ctx = txt[start:end].replace('\n', ' ')
        print(f"  [Driver 4: PS IOC] Page {p_num+1} offset {m.start()}-{m.end()}: matched '{m.group()}' | Context: \"...{ctx}...\"")

# Check in decompressed streams
print("\n--- 3. MATCHES IN DECOMPRESSED STREAMS ---")
all_stream_text = []
for xref in range(1, doc.xref_length()):
    if doc.xref_is_stream(xref):
        try:
            stream_bytes = doc.xref_stream(xref)
            s_text = stream_bytes.decode('latin-1', errors='ignore')
            all_stream_text.append((xref, s_text))
            for m in RE_JS.finditer(s_text):
                start = max(0, m.start() - 25)
                end = min(len(s_text), m.end() + 25)
                ctx = s_text[start:end].replace('\n', ' ')
                print(f"  [Stream JS] xref {xref} offset {m.start()}: matched '{m.group()}' | Context: \"...{ctx}...\"")
            for m in RE_OPEN.finditer(s_text):
                start = max(0, m.start() - 25)
                end = min(len(s_text), m.end() + 25)
                ctx = s_text[start:end].replace('\n', ' ')
                print(f"  [Stream OpenAction] xref {xref} offset {m.start()}: matched '{m.group()}' | Context: \"...{ctx}...\"")
            for m in RE_LAUNCH.finditer(s_text):
                start = max(0, m.start() - 25)
                end = min(len(s_text), m.end() + 25)
                ctx = s_text[start:end].replace('\n', ' ')
                print(f"  [Stream Launch] xref {xref} offset {m.start()}: matched '{m.group()}' | Context: \"...{ctx}...\"")
        except Exception as e:
            pass

# Check YARA matches on the synthetic combined text buffer used by yara_service.py
print("\n--- 4. YARA MATCH OFFSETS ON RAW STREAM & TEXT BUFFER ---")
# yara_service builds a combined buffer for PDFs:
# decompressed stream text + extracted page text
combined_pdf_text = "\n".join([st for _, st in all_stream_text]) + "\n" + "\n".join(page_texts.values())
for m in re.finditer(r'powershell', combined_pdf_text, re.IGNORECASE):
    ctx = combined_pdf_text[max(0, m.start()-20):min(len(combined_pdf_text), m.end()+20)].replace('\n', ' ')
    print(f"  [YARA $ps1 candidate] offset {m.start()}: matched '{m.group()}' | Context: \"...{ctx}...\"")
for m in re.finditer(r'-e\s', combined_pdf_text, re.IGNORECASE):
    ctx = combined_pdf_text[max(0, m.start()-20):min(len(combined_pdf_text), m.end()+20)].replace('\n', ' ')
    print(f"  [YARA $enc3 candidate] offset {m.start()}: matched '{m.group()}' | Context: \"...{ctx}...\"")

# 5. Parse REAL PDF object graph
print("\n" + "=" * 80)
print("REAL PDF OBJECT GRAPH WALK (PyMuPDF xref table)")
print("=" * 80)

catalog_xref = doc.pdf_catalog()
trailer = doc.pdf_trailer()
print(f"Catalog xref: {catalog_xref}")
print(f"Catalog object:\n{doc.xref_object(catalog_xref)}")

# Check keys in catalog
catalog_keys = doc.xref_get_keys(catalog_xref)
print(f"Catalog dictionary keys: {catalog_keys}")

target_names = [
    "/OpenAction", "/JS", "/JavaScript", "/Launch", "/URI",
    "/EmbeddedFile", "/EmbeddedFiles", "/AA", "/AcroForm", "/XFA", "/RichMedia"
]

object_matches = {name: [] for name in target_names}

for xref in range(1, doc.xref_length()):
    obj_str = doc.xref_object(xref)
    for name in target_names:
        # Check if name is an actual PDF dictionary key or direct value in object definition
        # (not inside stream data)
        if re.search(r'(?<![A-Za-z0-9])' + re.escape(name) + r'(?![A-Za-z0-9])', obj_str):
            object_matches[name].append((xref, obj_str.strip()[:180]))

print("\n--- STRUCTURAL OBJECT OCCURRENCES BY KEY ---")
for name, matches in object_matches.items():
    print(f"\nTarget Key: {name} (Total actual objects: {len(matches)})")
    if matches:
        for x, snippet in matches[:5]:
            snippet_clean = snippet.replace('\n', ' ')
            print(f"    xref {x}: {snippet_clean}")
    else:
        print(f"    NONE. (Zero structural objects exist in the PDF object graph!)")

# 6. Word count in extracted page text
print("\n" + "=" * 80)
print("WORD FREQUENCY IN EXTRACTED PAGE TEXT")
print("=" * 80)
full_text = " ".join(page_texts.values())

words_to_count = {
    "JavaScript": len(re.findall(r'\bjavascript\b', full_text, re.IGNORECASE)),
    "OpenAction": len(re.findall(r'\bopenaction\b', full_text, re.IGNORECASE)),
    "Launch": len(re.findall(r'\blaunch\b', full_text, re.IGNORECASE)),
    "powershell": len(re.findall(r'\bpowershell\b', full_text, re.IGNORECASE)),
    "/JavaScript": len(re.findall(r'/javascript\b', full_text, re.IGNORECASE)),
    "/OpenAction": len(re.findall(r'/openaction\b', full_text, re.IGNORECASE)),
    "/Launch": len(re.findall(r'/launch\b', full_text, re.IGNORECASE)),
}

for w, count in words_to_count.items():
    print(f"  '{w}': {count} occurrences in thesis page text")

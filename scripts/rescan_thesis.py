"""
scripts/rescan_thesis.py
Item 1: Re-scan the thesis PDF through the existing pipeline in a script (not the web UI)
and print every analyzer's raw output, findings, threat intel, and risk score.
"""

import os
import sys
import json

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module4.services.fingerprint_service import compute_file_hashes
from module4.services.file_type_service import identify_file_type
from module4.services.analyzer_registry import default_registry
from module4.services.threat_intel import ThreatIntelManager
from module4.services.risk_engine import evaluate_risk

CANDIDATES = [
    r"C:\Dataset\m4_cases\Sarthak_thesis.pdf",
    r"D:\Sarthak thesis.pdf",
    r"D:\Sarthak_thesis.pdf"
]

THESIS_PATH = None
for c in CANDIDATES:
    if os.path.exists(c):
        THESIS_PATH = c
        break

if not THESIS_PATH:
    print("Error: Thesis not found in candidate paths.")
    sys.exit(1)

file_size = os.path.getsize(THESIS_PATH)
original_filename = os.path.basename(THESIS_PATH)

print("=" * 80)
print(f"PIPELINE SCAN FOR: {original_filename} ({file_size} bytes)")
print(f"PATH: {THESIS_PATH}")
print("=" * 80)

# 1. Hashes
hashes = compute_file_hashes(THESIS_PATH)
print(f"\nHASHES:")
print(f"  SHA-256: {hashes.get('sha256')}")
print(f"  SHA-1:   {hashes.get('sha1')}")
print(f"  MD5:     {hashes.get('md5')}")

# 2. File Type
type_info = identify_file_type(THESIS_PATH, original_filename)
print(f"\nFILE TYPE:")
print(f"  Format:   {type_info.get('detected_format')}")
print(f"  MIME:     {type_info.get('detected_mime')}")
print(f"  Extension:{type_info.get('detected_extension')}")
print(f"  Archive:  {type_info.get('is_archive')}")

metadata = {
    "original_filename": original_filename,
    "safe_filename": "sample_thesis.pdf",
    "file_size": file_size,
    "extension": ".pdf",
    "detected_mime_type": type_info["detected_mime"],
    "detected_file_type": type_info["detected_format"],
    "is_archive": type_info["is_archive"],
    "hashes": hashes
}

# 3. Analyzers
print("\n" + "=" * 80)
print("RUNNING ANALYZERS VIA REGISTRY...")
print("=" * 80)
analyzers_data, findings = default_registry.run_analyzers(THESIS_PATH, metadata)

print("\n--- ANALYZERS EXECUTED & DATA KEYS ---")
for aname, adata in analyzers_data.items():
    print(f"\n>>> Analyzer: {aname}")
    if isinstance(adata, dict):
        for k, v in adata.items():
            if k in ["extracted_page_texts", "decompressed_stream_samples", "js_snippets", "extracted_urls"]:
                if isinstance(v, (list, set)):
                    print(f"    {k}: count={len(v)}")
                else:
                    print(f"    {k}: {type(v)}")
            else:
                print(f"    {k}: {v}")
    else:
        print(f"    Raw data: {adata}")

print("\n" + "=" * 80)
print(f"TOTAL FINDINGS PRODUCED: {len(findings)}")
print("=" * 80)
for idx, f in enumerate(findings, 1):
    print(f"\n[{idx}] Category: {f.category} | Check: {f.check_name} | Status: {f.status} | Severity: {f.severity} | Points: {f.points}")
    print(f"    Title: {f.title}")
    print(f"    Explanation: {f.explanation}")
    print(f"    Evidence: {json.dumps(f.evidence, default=str)}")

# 4. Threat Intel
print("\n" + "=" * 80)
print("THREAT INTEL LOOKUP...")
print("=" * 80)
ti_manager = ThreatIntelManager()
iocs_data = analyzers_data.get("ioc_analyzer", {})
ti_data = ti_manager.enrich_iocs(iocs_data=iocs_data, file_hashes=hashes)
print(f"TI Verdict: {ti_data.get('verdict')}")
print(f"TI Malicious Count: {ti_data.get('malicious_count')}")
print(f"TI Suspicious Count: {ti_data.get('suspicious_count')}")
print(f"TI Total Providers: {ti_data.get('total_providers')}")
print(f"TI Conflict Detected: {ti_data.get('conflict_detected')}")
print(f"TI Provider Reports: {list(ti_data.get('providers', {}).keys())}")
for p_name, p_res in ti_data.get("providers", {}).items():
    print(f"    {p_name}: status={p_res.get('status')} verdict={p_res.get('verdict')} positives={p_res.get('positives')}")

# 5. Risk Assessment
print("\n" + "=" * 80)
print("EVALUATE RISK...")
print("=" * 80)
risk_assessment = evaluate_risk(findings=findings, iocs_data=iocs_data, ti_data=ti_data)
risk_dict = risk_assessment.to_dict()

print(f"\nFINAL RISK SCORE: {risk_dict['score']} / 100")
print(f"SEVERITY:         {risk_dict['severity']}")
print(f"CONFIDENCE:       {risk_dict['confidence']}")
print(f"SUMMARY:          {risk_dict['summary']}")

print("\nPRIMARY REASONS:")
for pr in risk_dict["primary_reasons"]:
    print(f"  - {pr}")

print("\nCORRELATED EVIDENCE:")
for ce in risk_dict["correlated_evidence"]:
    print(f"  - {ce}")

print("\nSCORING BREAKDOWN (Points added):")
total_breakdown_pts = 0
for b in risk_dict["breakdown"]:
    print(f"  Category: {b['category']:<15} | Pts: {b['points']:>5.1f} | Severity: {b['severity']:<10} | Title: {b['title']}")
    total_breakdown_pts += b['points']
print(f"Total calculated points before clamp: {total_breakdown_pts:.1f}")

print("\nSCORING TRAIL:")
for tr in risk_dict["scoring_trail"]:
    print(f"  Source: {tr['source']} | Rule: {tr['rule']} | Pts: {tr['points']} | Finding: {tr['finding']}")

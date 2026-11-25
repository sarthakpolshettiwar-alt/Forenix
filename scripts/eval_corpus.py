"""
scripts/eval_corpus.py
Evaluates Forenix Module 4 pipeline against the labelled corpus manifest.
By default runs on DEV split ONLY.
Only pass --split sealed when performing the final sealed evaluation.
"""

import os
import sys
import csv
import json
import argparse
from typing import Dict, Any, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module4.services.fingerprint_service import compute_file_hashes
from module4.services.file_type_service import identify_file_type
from module4.services.analyzer_registry import default_registry
from module4.services.risk_engine import evaluate_risk

MANIFEST_PATH = r"C:\Dataset\m4_corpus\manifest.csv"

def evaluate_split(split_name: str, verbose: bool = False):
    if not os.path.exists(MANIFEST_PATH):
        print(f"Error: manifest not found at {MANIFEST_PATH}")
        sys.exit(1)

    samples = []
    with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r['split'] == split_name:
                samples.append(r)

    print("=" * 80)
    print(f"EVALUATING SPLIT: {split_name.upper()} ({len(samples)} samples)")
    print("=" * 80)

    results = []
    # Checkpoint statistics: check_name -> {tp: 0, fp: 0, tn: 0, fn: 0}
    checkpoint_stats: Dict[str, Dict[str, int]] = {}

    tp, fp, tn, fn = 0, 0, 0, 0
    high_on_benign = []
    susp_on_benign = []
    low_on_malicious = []

    for idx, s in enumerate(samples, 1):
        fpath = s['path']
        fname = s['filename']
        ftype = s['type']
        label = s['label']
        technique = s['technique']

        if not os.path.exists(fpath):
            print(f"Warning: file missing {fpath}")
            continue

        size = os.path.getsize(fpath)
        type_info = identify_file_type(fpath, fname)
        hashes = compute_file_hashes(fpath)

        metadata = {
            "original_filename": fname,
            "safe_filename": fname,
            "file_size": size,
            "extension": os.path.splitext(fname)[1].lower(),
            "detected_mime_type": type_info["detected_mime"],
            "detected_file_type": type_info["detected_format"],
            "is_archive": type_info["is_archive"],
            "hashes": hashes
        }

        analyzers_data, findings = default_registry.run_analyzers(fpath, metadata)
        iocs_data = analyzers_data.get("ioc_analyzer", {})
        # Dev evaluation tests local static engine without external network dependencies
        ti_data = {"status": "NOT_CONFIGURED", "verdict": "NOT_CONFIGURED", "results": []}

        risk_assessment = evaluate_risk(findings=findings, iocs_data=iocs_data, ti_data=ti_data)
        r_dict = risk_assessment.to_dict()

        score = r_dict['score']
        severity = r_dict['severity']
        fired_checks = {f.check_name for f in findings if f.points > 0}

        # Track checkpoints
        for f in findings:
            cname = f"{f.category}::{f.check_name}"
            if cname not in checkpoint_stats:
                checkpoint_stats[cname] = {"tp": 0, "fp": 0, "fired_malicious": 0, "fired_benign": 0}
            if f.points > 0:
                if label == "MALICIOUS":
                    checkpoint_stats[cname]["tp"] += 1
                    checkpoint_stats[cname]["fired_malicious"] += 1
                else:
                    checkpoint_stats[cname]["fp"] += 1
                    checkpoint_stats[cname]["fired_benign"] += 1

        is_predicted_malicious = (score >= 40) # SUSPICIOUS or HIGH_RISK

        if label == "MALICIOUS":
            if is_predicted_malicious:
                tp += 1
            else:
                fn += 1
                low_on_malicious.append((fname, ftype, technique, score, severity))
        else: # BENIGN
            if is_predicted_malicious:
                fp += 1
                if severity == "HIGH_RISK":
                    high_on_benign.append((fname, ftype, technique, score, severity, [f.title for f in findings if f.points > 0]))
                else:
                    susp_on_benign.append((fname, ftype, technique, score, severity, [f.title for f in findings if f.points > 0]))
            else:
                tn += 1

        results.append({
            "filename": fname,
            "type": ftype,
            "label": label,
            "score": score,
            "severity": severity,
            "findings_count": len([f for f in findings if f.points > 0]),
            "primary_reasons": r_dict.get("primary_reasons", [])
        })

    total = len(results)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print("\n--- CONFUSION MATRIX ---")
    print(f"True Positives (TP):  {tp:<4} | False Positives (FP): {fp:<4}")
    print(f"False Negatives (FN): {fn:<4} | True Negatives (TN):  {tn:<4}")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Benign FP Rate: {fp_rate * 100:.2f}% ({fp} / {fp + tn})")
    print(f"HIGH_RISK on Benign (Must be 0 for Gate G1): {len(high_on_benign)}")

    if high_on_benign:
        print("\n[!] CRITICAL: HIGH_RISK on Benign Samples:")
        for fname, ftype, tech, sc, sev, f_titles in high_on_benign[:10]:
            print(f"    - {fname} ({ftype}) -> Score: {sc} ({sev}) | Findings: {f_titles}")

    if susp_on_benign:
        print("\n[!] SUSPICIOUS on Benign Samples:")
        for fname, ftype, tech, sc, sev, f_titles in susp_on_benign[:10]:
            print(f"    - {fname} ({ftype}) -> Score: {sc} ({sev}) | Findings: {f_titles}")

    if low_on_malicious:
        print("\n[!] False Negatives (LOW on Malicious Fixtures):")
        for fname, ftype, tech, sc, sev in low_on_malicious[:10]:
            print(f"    - {fname} ({ftype}, {tech}) -> Score: {sc} ({sev})")

    print("\n--- CHECKPOINT PRECISION / RECALL ON DEV ---")
    print(f"{'Checkpoint Name':<50} | {'TP':<4} | {'FP':<4} | {'Precision':<9} | {'Fires'}")
    print("-" * 80)
    for cname, st in sorted(checkpoint_stats.items()):
        c_tp = st["tp"]
        c_fp = st["fp"]
        c_prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        total_fires = c_tp + c_fp
        print(f"{cname:<50} | {c_tp:<4} | {c_fp:<4} | {c_prec * 100:>7.1f}% | {total_fires}")

    return {
        "split": split_name,
        "total": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "accuracy": accuracy, "f1": f1,
        "high_on_benign_count": len(high_on_benign),
        "checkpoint_stats": checkpoint_stats
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "sealed"])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    evaluate_split(args.split, args.verbose)

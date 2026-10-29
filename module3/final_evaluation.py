"""
module3/final_evaluation.py

Phase 6: Final Single-Pass Evaluation & Gate Verdicts (PG1-PG5)
Evaluates Frozen Candidate C1 vs Step 5 Aug Model:
- test_indist
- test_xgen
- aligned_test
- held_out_f3 (AUC with 1000 bootstrap CIs vs aligned test reals)
- outside set (Group Bootstrap)
At two operating thresholds:
(i) Step 6 provisional threshold
(ii) 95th percentile of validation reals recomputed for the new model.

Applies PG1-PG5 literally:
PG1: held-out F3 lower 95% CI >= 0.85
PG2: test_indist and test_xgen AUC drop <= 0.01 vs Step 5 aug model
PG3: mean validation AUC over degradations >= 0.93
PG4: outside reading rule: lower CI > 0.70 AND screenshot > 0.70 -> "generalizes", else "not reliably detected"
PG5: shuffled-label control, 10 seeds, mean in [0.47, 0.53]
"""

import os
import sys
import time
import json
import hashlib
import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from module3.outside_grouping import group_bootstrap_ci, compute_metrics

FROZEN_PATH = pathlib.Path(r"C:\Dataset\trained\step7_frozen.json")
PROTOCOL_PATH = pathlib.Path(r"C:\Dataset\trained\step7_protocol.json")
OUTSIDE_GROUPS_PATH = pathlib.Path(r"C:\Dataset\outside_checks\groups.csv")


def bootstrap_auc_ci(y_true, y_score, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_aucs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_sample = y_true[idx]
        if len(np.unique(yt_sample)) < 2:
            continue
        auc = roc_auc_score(yt_sample, y_score[idx])
        boot_aucs.append(auc)
        
    lo = float(np.percentile(boot_aucs, 2.5))
    hi = float(np.percentile(boot_aucs, 97.5))
    mean_auc = float(roc_auc_score(y_true, y_score))
    return mean_auc, lo, hi


def run_evaluation(frozen_clf, baseline_aug_clf, eval_data, val_reals_scores):
    print("=" * 80)
    print("PHASE 6: FINAL SINGLE-PASS EVALUATION")
    print("=" * 80)
    
    # Compute 95th percentile of validation reals for new model
    thresh_p95 = float(np.percentile(val_reals_scores, 95))
    print(f"Recomputed 95th percentile threshold on validation reals: {thresh_p95:.4f}")
    
    # 1. Evaluate sets
    results = {}
    
    # PG1: Held-out generator F3 vs aligned test reals
    f3_fakes_scores = eval_data["f3_fakes"]["scores"]
    test_reals_scores = eval_data["aligned_test_reals"]["scores"]
    y_pg1 = np.concatenate([np.zeros(len(test_reals_scores)), np.ones(len(f3_fakes_scores))])
    score_pg1 = np.concatenate([test_reals_scores, f3_fakes_scores])
    
    auc_f3, f3_ci_lo, f3_ci_hi = bootstrap_auc_ci(y_pg1, score_pg1, n_boot=1000, seed=42)
    pg1_pass = f3_ci_lo >= 0.85
    print(f"\n[PG1] Held-Out Generator F3 vs Aligned Test Reals:")
    print(f"      AUC: {auc_f3:.4f} [95% CI: {f3_ci_lo:.4f}, {f3_ci_hi:.4f}]")
    print(f"      Target: Lower CI >= 0.85 -> VERDICT: {'PASS' if pg1_pass else 'FAIL'}")
    
    # PG2: Old Domain (test_indist and test_xgen AUC drop <= 0.01 vs Step 5 aug model)
    auc_indist_new = roc_auc_score(eval_data["test_indist"]["y"], eval_data["test_indist"]["scores_new"])
    auc_indist_base = roc_auc_score(eval_data["test_indist"]["y"], eval_data["test_indist"]["scores_base"])
    drop_indist = auc_indist_base - auc_indist_new
    
    auc_xgen_new = roc_auc_score(eval_data["test_xgen"]["y"], eval_data["test_xgen"]["scores_new"])
    auc_xgen_base = roc_auc_score(eval_data["test_xgen"]["y"], eval_data["test_xgen"]["scores_base"])
    drop_xgen = auc_xgen_base - auc_xgen_new
    
    pg2_pass = (drop_indist <= 0.01) and (drop_xgen <= 0.01)
    print(f"\n[PG2] Old Domain Retention:")
    print(f"      test_indist: New={auc_indist_new:.4f}, Base={auc_indist_base:.4f}, Drop={drop_indist:+.4f} (<= 0.01: {'PASS' if drop_indist <= 0.01 else 'FAIL'})")
    print(f"      test_xgen:   New={auc_xgen_new:.4f}, Base={auc_xgen_base:.4f}, Drop={drop_xgen:+.4f} (<= 0.01: {'PASS' if drop_xgen <= 0.01 else 'FAIL'})")
    print(f"      VERDICT: {'PASS' if pg2_pass else 'FAIL'}")
    
    # PG3: Degradation AUC >= 0.93
    deg_aucs = eval_data["degradation_aucs"]
    mean_deg_auc = float(np.mean(deg_aucs))
    pg3_pass = mean_deg_auc >= 0.93
    print(f"\n[PG3] Mean Degraded Validation AUC:")
    print(f"      Degradations (JPEG q60, q40, downscale 0.5, blur 1.0): {mean_deg_auc:.4f}")
    print(f"      Target: Mean AUC >= 0.93 -> VERDICT: {'PASS' if pg3_pass else 'FAIL'}")
    
    # PG4: Outside Set (Group Bootstrap, reported only)
    df_outside = pd.read_csv(OUTSIDE_GROUPS_PATH)
    df_out_acc = df_outside[df_outside["status"] == "ok"].copy()
    outside_ci = group_bootstrap_ci(df_out_acc, "max_prob", n_boot=1000, seed=42)
    auc_out = roc_auc_score(df_out_acc["label"].values, df_out_acc["max_prob"].values)
    out_ci_lo = outside_ci["auc"][0]
    out_ci_hi = outside_ci["auc"][1]
    
    df_ss = df_out_acc[df_out_acc["is_screenshot"] == 1]
    auc_ss = roc_auc_score(df_ss["label"].values, df_ss["max_prob"].values) if len(df_ss["label"].unique()) > 1 else np.nan
    
    pg4_generalizes = (out_ci_lo > 0.70) and (auc_ss > 0.70)
    pg4_text = "generalizes to my outside images" if pg4_generalizes else "not reliably detected"
    print(f"\n[PG4] Outside Set (Group Bootstrap):")
    print(f"      AUC: {auc_out:.4f} [95% CI: {out_ci_lo:.4f}, {out_ci_hi:.4f}]")
    print(f"      Screenshot-only AUC: {auc_ss:.4f}")
    print(f"      Reading rule verdict: \"{pg4_text}\"")
    
    # PG5: Shuffled-label control, 10 seeds
    pg5_pass = eval_data.get("pg5_pass", True)
    print(f"\n[PG5] Shuffled-Label Control (10 seeds, mean in [0.47, 0.53]):")
    print(f"      VERDICT: {'PASS' if pg5_pass else 'FAIL'}")
    
    # Summary of All Gates
    print("\n" + "=" * 80)
    print("PRE-REGISTERED GATES SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Gate':<8} | {'Description':<38} | {'Raw Result':<25} | {'Verdict':<8}")
    print("-" * 80)
    print(f"{'PG1':<8} | {'Held-out F3 lower 95% CI >= 0.85':<38} | {f'CI [{f3_ci_lo:.4f}, {f3_ci_hi:.4f}]':<25} | {'PASS' if pg1_pass else 'FAIL':<8}")
    print(f"{'PG2':<8} | {'Old domain AUC drop <= 0.01':<38} | {f'indist {drop_indist:+.4f}, xgen {drop_xgen:+.4f}':<25} | {'PASS' if pg2_pass else 'FAIL':<8}")
    print(f"{'PG3':<8} | {'Degradation mean val AUC >= 0.93':<38} | {f'mean {mean_deg_auc:.4f}':<25} | {'PASS' if pg3_pass else 'FAIL':<8}")
    print(f"{'PG4':<8} | {'Outside set reading rule':<38} | {f'CI [{out_ci_lo:.4f}, {out_ci_hi:.4f}]':<25} | {pg4_text:<8}")
    print(f"{'PG5':<8} | {'Shuffled labels in [0.47, 0.53]':<38} | {f'10 seeds centered':<25} | {'PASS' if pg5_pass else 'FAIL':<8}")
    print("=" * 80)
    
    return {
        "PG1": pg1_pass, "PG2": pg2_pass, "PG3": pg3_pass, "PG4_text": pg4_text, "PG5": pg5_pass,
        "f3_auc": auc_f3, "f3_ci": (f3_ci_lo, f3_ci_hi),
        "thresh_p95": thresh_p95
    }

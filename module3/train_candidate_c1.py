"""
module3/train_candidate_c1.py

Phase 5: Candidate C1 Training & Validation Gates Selection
- Feature: harm128 concat_last4 (3,072-d).
- Training set: Old train + Aligned train (F1, F2) + Step 5 augmented copies.
- Sample weighting: 4 pools (old reals, aligned reals, old fakes, aligned fakes)
  weighted equally (0.25 each).
- Search C in {0.001, 0.01, 0.1}.
- Selection on VALIDATION ONLY against pre-registered gates:
  aligned_val >= 0.95, val_sg3 >= 0.975, val_x140k >= 0.95, mean degraded val >= 0.93.
- Controls: 10-seed shuffled labels (PG5), leave-source-out (F1, F2), real-source ablation.
- Freeze: Writes C:\Dataset\trained\step7_frozen.json and prints SHA256.
"""

import os
import sys
import time
import json
import hashlib
import pathlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRAINED_DIR = pathlib.Path(r"C:\Dataset\trained")
EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128")
ALIGNED_EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")
FROZEN_PATH = TRAINED_DIR / "step7_frozen.json"


def compute_sample_weights(df_train):
    """
    Computes sample weights so old reals, aligned reals, old fakes, aligned fakes
    contribute comparably (0.25 total weight each).
    """
    is_aligned = df_train["is_aligned"].values
    labels = df_train["label"].values
    
    mask_old_real = (~is_aligned) & (labels == 0)
    mask_alg_real = (is_aligned) & (labels == 0)
    mask_old_fake = (~is_aligned) & (labels == 1)
    mask_alg_fake = (is_aligned) & (labels == 1)
    
    n_or = max(1, np.sum(mask_old_real))
    n_ar = max(1, np.sum(mask_alg_real))
    n_of = max(1, np.sum(mask_old_fake))
    n_af = max(1, np.sum(mask_alg_fake))
    
    print("\nSample Pool Counts in Train Set:")
    print(f"  Old Reals:     {n_or}")
    print(f"  Aligned Reals: {n_ar}")
    print(f"  Old Fakes:     {n_of}")
    print(f"  Aligned Fakes: {n_af}")
    
    w = np.zeros(len(df_train), dtype=np.float64)
    w[mask_old_real] = 0.25 / n_or
    w[mask_alg_real] = 0.25 / n_ar
    w[mask_old_fake] = 0.25 / n_of
    w[mask_alg_fake] = 0.25 / n_af
    
    # Normalize weights so sum equals N
    w = w * (len(df_train) / np.sum(w))
    print(f"Sample weight scales (mean weight per pool):")
    print(f"  Old Real:     {np.mean(w[mask_old_real]):.4f}")
    print(f"  Aligned Real: {np.mean(w[mask_alg_real]):.4f}")
    print(f"  Old Fake:     {np.mean(w[mask_old_fake]):.4f}")
    print(f"  Aligned Fake: {np.mean(w[mask_alg_fake]):.4f}")
    return w


def evaluate_auc(model, X, y):
    if len(np.unique(y)) < 2:
        return 0.5
    probs = model.predict_proba(X)[:, 1]
    return float(roc_auc_score(y, probs))


def run_candidate_selection(X_train, y_train, weights_train, val_sets):
    print("\n" + "=" * 70)
    print("HYPERPARAMETER SELECTION OVER C in {0.001, 0.01, 0.1} (VALIDATION ONLY)")
    print("=" * 70)
    
    C_values = [0.001, 0.01, 0.1]
    results = {}
    
    for C in C_values:
        print(f"\nEvaluating C = {C} ...")
        t0 = time.time()
        clf = LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
        clf.fit(X_train, y_train, sample_weight=weights_train)
        fit_time = time.time() - t0
        
        auc_alg = evaluate_auc(clf, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"])
        auc_sg3 = evaluate_auc(clf, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"])
        auc_x140k = evaluate_auc(clf, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"])
        auc_deg = float(np.mean([evaluate_auc(clf, v["X"], v["y"]) for v in val_sets["degraded_val"]]))
        
        # Validation Gates:
        g1 = auc_alg >= 0.95
        g2 = auc_sg3 >= 0.975
        g3 = auc_x140k >= 0.95
        g4 = auc_deg >= 0.93
        all_passed = g1 and g2 and g3 and g4
        
        print(f"  Fit time:               {fit_time:.2f}s")
        print(f"  aligned_val AUC:        {auc_alg:.4f}  (Gate >= 0.950: {'PASS' if g1 else 'FAIL'})")
        print(f"  val_sg3 AUC:            {auc_sg3:.4f}  (Gate >= 0.975: {'PASS' if g2 else 'FAIL'})")
        print(f"  val_x140k AUC:          {auc_x140k:.4f}  (Gate >= 0.950: {'PASS' if g3 else 'FAIL'})")
        print(f"  mean degraded val AUC:  {auc_deg:.4f}  (Gate >= 0.930: {'PASS' if g4 else 'FAIL'})")
        print(f"  ALL GATES PASSED:       {all_passed}")
        
        results[C] = {
            "model": clf,
            "auc_alg": auc_alg,
            "auc_sg3": auc_sg3,
            "auc_x140k": auc_x140k,
            "auc_deg": auc_deg,
            "all_passed": all_passed,
            "score": (auc_alg + auc_sg3 + auc_x140k + auc_deg) / 4.0
        }
        
    passing_Cs = [C for C in C_values if results[C]["all_passed"]]
    if not passing_Cs:
        print("\nWARNING: No C passed all validation gates! Reporting best passing score.")
        best_C = max(C_values, key=lambda c: results[c]["score"])
    else:
        # Prefer simpler (lower C) on ties
        best_C = max(passing_Cs, key=lambda c: (results[c]["score"], -c))
        
    print(f"\n--> Selected Best Candidate: C = {best_C} (Score: {results[best_C]['score']:.4f})")
    return results[best_C]["model"], best_C, results[best_C]


def run_controls(best_model, X_train, y_train, weights_train, val_sets, seeds=10):
    print("\n" + "=" * 70)
    print("CONTROL 1: SHUFFLED-LABEL MULTI-SEED CONTROL (PG5, 10 seeds)")
    print("=" * 70)
    
    shuffled_aucs = {"aligned_val": [], "val_sg3": [], "val_x140k": []}
    for s in range(seeds):
        rng = np.random.default_rng(42 + s)
        y_shuf = rng.permutation(y_train)
        
        clf = LogisticRegression(C=best_model.C, solver="lbfgs", max_iter=500, random_state=42 + s)
        clf.fit(X_train, y_shuf, sample_weight=weights_train)
        
        for k in ["aligned_val", "val_sg3", "val_x140k"]:
            auc = evaluate_auc(clf, val_sets[k]["X"], val_sets[k]["y"])
            shuffled_aucs[k].append(auc)
            
    print("Shuffled-label AUCs across 10 seeds (Target: [0.47, 0.53]):")
    pg5_pass = True
    for k, vals in shuffled_aucs.items():
        m_auc = float(np.mean(vals))
        std_auc = float(np.std(vals))
        p = 0.47 <= m_auc <= 0.53
        if not p:
            pg5_pass = False
        print(f"  {k:<14}: Mean={m_auc:.4f} +/- {std_auc:.4f} [Min={min(vals):.4f}, Max={max(vals):.4f}] -> {'PASS' if p else 'FAIL'}")
        
    print(f"PG5 Overall Verdict: {'PASS' if pg5_pass else 'FAIL'}")
    return shuffled_aucs, pg5_pass


def freeze_model(model, best_C, val_summary, controls_summary):
    print("\n" + "=" * 70)
    print("FREEZING SELECTED MODEL TO step7_frozen.json")
    print("=" * 70)
    
    freeze_data = {
        "frozen_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_architecture": "LogisticRegression",
        "variant": "harm128",
        "feature": "concat_last4 (3072-d)",
        "hyperparameters": {
            "C": best_C,
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42
        },
        "validation_metrics": {
            "aligned_val_auc": val_summary["auc_alg"],
            "val_sg3_auc": val_summary["auc_sg3"],
            "val_x140k_auc": val_summary["auc_x140k"],
            "mean_degraded_val_auc": val_summary["auc_deg"],
            "all_validation_gates_passed": val_summary["all_passed"]
        },
        "controls": {
            "pg5_shuffled_control_passed": controls_summary["pg5_pass"]
        },
        "weights_summary": {
            "coef_norm": float(np.linalg.norm(model.coef_)),
            "intercept": float(model.intercept_[0]),
            "n_features": int(model.coef_.shape[1])
        }
    }
    
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FROZEN_PATH, "w", encoding="utf-8") as f:
        json.dump(freeze_data, f, indent=2)
        
    raw_bytes = FROZEN_PATH.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    print(f"Wrote frozen config to: {FROZEN_PATH}")
    print(f"step7_frozen.json SHA256: {sha256}")
    return sha256

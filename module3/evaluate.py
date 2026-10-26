r"""
Phase 4: Evaluation of Frozen Configs on Val and Test Splits.
Strict protocol:
- First contact with test data (test_indist, test_xgen).
- 1,000 bootstrap resamples (seed 42) for 95% CIs.
- Fixed threshold: 95th percentile of val real scores.
- Stratified AUC matrix: ffhq/sg3/x140k reals vs sg3/x140k fakes.
- Score histograms saved to C:\Dataset\trained\plots\.
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_curve,
    confusion_matrix
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.dataset_utils import load_manifest_splits, EmbeddingStore

OUTPUT_DIR = "C:/Dataset/trained"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
VARIANTS = ["harm128", "harm", "raw"]
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42


def compute_metrics(y_true, y_score, threshold):
    auc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))
    
    # ROC curve metrics
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    
    mask_1 = fpr <= 0.01
    tpr_1 = float(np.max(tpr[mask_1])) if np.any(mask_1) else 0.0
    
    mask_5 = fpr <= 0.05
    tpr_5 = float(np.max(tpr[mask_5])) if np.any(mask_5) else 0.0
    
    y_pred = (y_score >= threshold).astype(int)
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    
    return {
        "auc": auc,
        "ap": ap,
        "bacc": bacc,
        "eer": eer,
        "tpr_at_fpr_1": tpr_1,
        "tpr_at_fpr_5": tpr_5
    }


def bootstrap_ci(y_true, y_score, threshold, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_metrics = {
        "auc": [],
        "ap": [],
        "bacc": [],
        "eer": [],
        "tpr_at_fpr_1": [],
        "tpr_at_fpr_5": []
    }
    
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_sample = y_true[idx]
        # Skip if sample has only one class
        if len(np.unique(yt_sample)) < 2:
            continue
        ys_sample = y_score[idx]
        m = compute_metrics(yt_sample, ys_sample, threshold)
        for k in boot_metrics:
            boot_metrics[k].append(m[k])
            
    ci_res = {}
    for k in boot_metrics:
        vals = np.array(boot_metrics[k])
        ci_res[k] = {
            "low": float(np.percentile(vals, 2.5)),
            "high": float(np.percentile(vals, 97.5))
        }
    return ci_res


def run_evaluation(target_variants=None):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    splits = load_manifest_splits()
    results = {}
    variants_to_run = target_variants or VARIANTS
    
    for variant in variants_to_run:
        print(f"\n{'='*70}\nEVALUATING FROZEN MODEL: {variant}\n{'='*70}")
        model_path = os.path.join(OUTPUT_DIR, f"{variant}_frozen.joblib")
        assert os.path.isfile(model_path), f"Frozen model missing: {model_path}"
        bundle = joblib.load(model_path)
        clf = bundle["model"]
        scaler = bundle["scaler"]
        fs = bundle["feature_set"]
        
        store = EmbeddingStore(variant)
        
        # 1. Get predictions for val and test splits
        split_preds = {}
        for sname in ["val_sg3", "val_x140k", "test_indist", "test_xgen"]:
            df_split = splits[sname]
            X, ids = store.get_split_data(df_split, fs)
            X_scaled = scaler.transform(X)
            scores = clf.predict_proba(X_scaled)[:, 1]
            y = df_split["label"].values.astype(int)
            split_preds[sname] = {
                "df": df_split,
                "y": y,
                "scores": scores,
                "ids": ids
            }
            
        # 2. Determine fixed threshold on val reals (95th percentile)
        val_reals_mask = split_preds["val_sg3"]["y"] == 0
        val_real_scores = split_preds["val_sg3"]["scores"][val_reals_mask]
        threshold = float(np.percentile(val_real_scores, 95))
        val_real_fpr = float(np.mean(val_real_scores >= threshold))
        val_real_spec = float(np.mean(val_real_scores < threshold))
        print(f"Fixed threshold (95th percentile of val reals): {threshold:.6f}")
        print(f"Val reals calibration: FPR = {val_real_fpr*100:.2f}%, Specificity = {val_real_spec*100:.2f}%")
        
        variant_res = {
            "feature_set": fs,
            "threshold": threshold,
            "val_real_spec": val_real_spec,
            "splits": {},
            "confusion_matrices": {},
            "stratified_auc": {}
        }
        
        # 3. Compute metrics & 95% CIs for each split
        print(f"\n--- Metrics & 95% Bootstrap CIs for {variant} ---")
        for sname in ["val_sg3", "val_x140k", "test_indist", "test_xgen"]:
            y = split_preds[sname]["y"]
            scores = split_preds[sname]["scores"]
            pt = compute_metrics(y, scores, threshold)
            ci = bootstrap_ci(y, scores, threshold)
            
            # Specificity & Fake recall at fixed threshold
            y_pred = (scores >= threshold).astype(int)
            reals_mask = (y == 0)
            fakes_mask = (y == 1)
            spec = float(np.mean(scores[reals_mask] < threshold))
            rec = float(np.mean(scores[fakes_mask] >= threshold))
            bacc = (spec + rec) / 2.0
            
            variant_res["splits"][sname] = {
                "point": pt,
                "ci_95": ci,
                "fixed_thresh_metrics": {
                    "specificity": spec,
                    "fake_recall": rec,
                    "balanced_accuracy": bacc
                }
            }
            
            print(f"[{sname:11s}] AUC: {pt['auc']:.4f} [{ci['auc']['low']:.4f}, {ci['auc']['high']:.4f}] | "
                  f"bAcc: {bacc:.4f} [{ci['bacc']['low']:.4f}, {ci['bacc']['high']:.4f}] | "
                  f"AP: {pt['ap']:.4f} [{ci['ap']['low']:.4f}, {ci['ap']['high']:.4f}] | "
                  f"EER: {pt['eer']:.4f} | TPR@1%: {pt['tpr_at_fpr_1']:.4f} | TPR@5%: {pt['tpr_at_fpr_5']:.4f} | "
                  f"Spec: {spec*100:.1f}%, Rec: {rec*100:.1f}%")

        # 4. Confusion matrices at fixed threshold for test_indist and test_xgen
        print(f"\n--- Confusion Matrices at Threshold ({threshold:.4f}) ---")
        for sname in ["test_indist", "test_xgen"]:
            y = split_preds[sname]["y"]
            scores = split_preds[sname]["scores"]
            y_pred = (scores >= threshold).astype(int)
            cm = confusion_matrix(y, y_pred)
            # [[TN, FP], [FN, TP]]
            tn, fp, fn, tp = cm.ravel()
            variant_res["confusion_matrices"][sname] = {
                "matrix": cm.tolist(),
                "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
                "total": int(len(y))
            }
            print(f"[{sname}] TN={tn}, FP={fp}, FN={fn}, TP={tp} | Total={len(y)}")
            print(f"  Real Specificity: {tn/(tn+fp)*100:.2f}% | Fake Recall: {tp/(tp+fn)*100:.2f}%")

        # 5. Stratified AUC Matrix: Real sources vs Fake sets
        print(f"\n--- Stratified AUC Matrix for {variant} ---")
        df_ti = split_preds["test_indist"]["df"].copy()
        df_ti["score"] = split_preds["test_indist"]["scores"]
        
        df_tx = split_preds["test_xgen"]["df"].copy()
        df_tx["score"] = split_preds["test_xgen"]["scores"]
        
        sg3_fakes = df_ti[df_ti["label"] == 1]
        x140k_fakes = df_tx[df_tx["label"] == 1]
        
        strat_matrix = {}
        for r_src in ["ffhq", "sg3", "x140k"]:
            reals_sub = df_ti[(df_ti["label"] == 0) & (df_ti["source"] == r_src)]
            
            pair_sg3 = pd.concat([reals_sub, sg3_fakes])
            auc_sg3 = float(roc_auc_score(pair_sg3["label"].values.astype(int), pair_sg3["score"].values))
            
            pair_x140k = pd.concat([reals_sub, x140k_fakes])
            auc_x140k = float(roc_auc_score(pair_x140k["label"].values.astype(int), pair_x140k["score"].values))
            
            strat_matrix[r_src] = {
                "vs_sg3_fake": round(auc_sg3, 6),
                "vs_x140k_fake": round(auc_x140k, 6),
                "n_reals": int(len(reals_sub))
            }
            print(f"  {r_src:6s} reals (N={len(reals_sub)}) | vs sg3 fake: {auc_sg3:.4f} | vs x140k fake: {auc_x140k:.4f}")
            
        variant_res["stratified_auc"] = strat_matrix

        # 6. Score Histograms
        for sname, title_suffix in [("test_indist", "In-Distribution (SG3 Fakes)"),
                                   ("test_xgen", "Cross-Generator (140k Fakes)")]:
            plt.figure(figsize=(8, 5), dpi=150)
            y = split_preds[sname]["y"]
            scores = split_preds[sname]["scores"]
            
            plt.hist(scores[y == 0], bins=50, alpha=0.6, label="Reals (Shared)", color="#1f77b4", density=True)
            plt.hist(scores[y == 1], bins=50, alpha=0.6, label=f"Fakes ({title_suffix.split(' ')[0]})", color="#d62728", density=True)
            plt.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold (FPR=5% val: {threshold:.3f})")
            
            plt.title(f"Score Distribution ({variant}) - {sname}\n{title_suffix}")
            plt.xlabel("Predicted Fake Probability")
            plt.ylabel("Density")
            plt.legend(loc="upper center")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            hist_path = os.path.join(PLOTS_DIR, f"{variant}_{sname}_hist.png")
            plt.savefig(hist_path)
            plt.close()
            print(f"Saved score histogram: {hist_path}")
            
        results[variant] = variant_res
        
    # Save results to json
    results_path = os.path.join(OUTPUT_DIR, "eval_results.json")
    # Load existing if any
    all_eval = {}
    if os.path.isfile(results_path):
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                all_eval = json.load(f)
        except Exception:
            all_eval = {}
    all_eval.update(results)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_eval, f, indent=2)
    print(f"\nSaved evaluation metrics to: {results_path}")
    return all_eval


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default=None, help="Evaluate specific variant")
    args = parser.parse_args()
    
    t_vars = [args.variant] if args.variant else VARIANTS
    res = run_evaluation(t_vars)
    print("\nPhase 4 Evaluation completed successfully.")

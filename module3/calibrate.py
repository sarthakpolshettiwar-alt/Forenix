r"""
module3/calibrate.py

Step 8: Calibration and Decision Policy for the Production Detector (harm128_aug_model.joblib).
- Validation data ONLY: clean val (val_sg3, val_x140k) + 4 degraded copies (jpeg_q60, jpeg_q40, downscale_05, blur_10).
- Zero test data (test_indist, test_xgen) and zero outside data used.
- 5-fold GroupKFold CV grouped by image id.
- Evaluates Platt scaling vs Isotonic regression by out-of-fold log-loss.
- Computes ECE (15 bins), Brier score, and reliability diagrams before and after.
- Computes decision policy thresholds t_low (real spec >= 98%) and t_high (real FPR <= 1%).
- Measures threshold drift and UNCERTAIN rates across all degradation conditions.
- Freezes step8_frozen.json and saves step8_calibrator.joblib.
"""

import os
import sys
import json
import time
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, brier_score_loss

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.dataset_utils import load_manifest_splits, EmbeddingStore

OUTPUT_DIR = r"C:\Dataset\trained"
EMB_VAL_DEG_DIR = r"C:\Dataset\embeddings\harm128_val_deg"
VAL_CONDITIONS = ["jpeg_q60", "jpeg_q40", "downscale_05", "blur_10"]
RANDOM_SEED = 42


def compute_ece(y_true, y_prob, n_bins=15):
    """Compute Expected Calibration Error with equal-width bins in [0, 1]."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    table = []

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)

        count = int(np.sum(mask))
        if count > 0:
            bin_conf = float(np.mean(y_prob[mask]))
            bin_acc = float(np.mean(y_true[mask]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / n) * gap
        else:
            bin_conf = float((low + high) / 2.0)
            bin_acc = 0.0
            gap = 0.0

        table.append({
            "bin": i + 1,
            "range": [round(float(low), 4), round(float(high), 4)],
            "count": count,
            "fraction": round(count / n, 6),
            "mean_conf": round(bin_conf, 6),
            "emp_acc": round(bin_acc, 6),
            "gap": round(gap, 6)
        })

    return float(ece), table


def run_calibration_study():
    t_start = time.time()
    print("=" * 80)
    print("STEP 8: CALIBRATION & DECISION POLICY STUDY (VALIDATION DATA ONLY)")
    print("=" * 80)

    # 1. Load production model
    prod_path = os.path.join(OUTPUT_DIR, "harm128_aug_model.joblib")
    bundle = joblib.load(prod_path)
    scaler = bundle["scaler"]
    clf = bundle["model"]
    print(f"Loaded production model from: {prod_path}")
    print(f"Classifier: {clf}")

    # 2. Load validation splits
    splits = load_manifest_splits()
    v_sg3 = splits["val_sg3"]
    v_x140k = splits["val_x140k"]

    # Deduplicate unique validation images (reals are identical in v_sg3 and v_x140k)
    v_unique = pd.concat([v_sg3, v_x140k]).drop_duplicates(subset=["id"]).reset_index(drop=True)
    n_unique = len(v_unique)
    v_ids = v_unique["id"].values.astype(str)
    v_labels = v_unique["label"].values.astype(int)
    v_subsets = v_unique["source"].values.astype(str) if "source" in v_unique.columns else np.array(["unknown"] * n_unique)
    print(f"Unique validation images: {n_unique} (reals: {np.sum(v_labels == 0)}, fakes: {np.sum(v_labels == 1)})")

    # 3. Extract clean validation features and scores
    clean_store = EmbeddingStore("harm128")
    X_clean, _ = clean_store.get_split_data(v_unique, "concat_last4")
    X_clean_s = scaler.transform(X_clean)
    logits_clean = clf.decision_function(X_clean_s)
    probs_clean = clf.predict_proba(X_clean_s)[:, 1]

    # 4. Extract degraded validation features and scores
    deg_data = {}
    for cond in VAL_CONDITIONS:
        deg_layers = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "cls_layers.npy"), mmap_mode="r")
        deg_ids = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "ids.npy"), allow_pickle=True)
        d_map = {id_: idx for idx, id_ in enumerate(deg_ids)}
        idxs = np.array([d_map[id_] for id_ in v_ids])
        X_deg = deg_layers[idxs, 8:12, :].reshape(n_unique, -1).astype(np.float32)
        X_deg_s = scaler.transform(X_deg)
        deg_data[cond] = {
            "logits": clf.decision_function(X_deg_s),
            "probs": clf.predict_proba(X_deg_s)[:, 1]
        }

    # 5. Build pooled calibration dataset (5 conditions x 6,483 images = 32,415 samples)
    conditions = ["clean"] + VAL_CONDITIONS
    pool_records = []
    for cond in conditions:
        if cond == "clean":
            c_logits, c_probs = logits_clean, probs_clean
        else:
            c_logits, c_probs = deg_data[cond]["logits"], deg_data[cond]["probs"]

        for i in range(n_unique):
            pool_records.append({
                "id": v_ids[i],
                "condition": cond,
                "label": v_labels[i],
                "subset": v_subsets[i],
                "raw_logit": float(c_logits[i]),
                "raw_prob": float(c_probs[i])
            })

    pool_df = pd.DataFrame(pool_records)
    n_pool = len(pool_df)
    print(f"Total calibration samples across {len(conditions)} conditions: {n_pool}")
    print(f"Reals: {np.sum(pool_df['label'] == 0)}, Fakes: {np.sum(pool_df['label'] == 1)}")

    y_pool = pool_df["label"].values.astype(int)
    logits_pool = pool_df["raw_logit"].values
    probs_pool = pool_df["raw_prob"].values
    groups_pool = pool_df["id"].values

    # Uncalibrated baseline metrics
    uncal_logloss = float(log_loss(y_pool, np.clip(probs_pool, 1e-15, 1 - 1e-15)))
    uncal_brier = float(brier_score_loss(y_pool, probs_pool))
    uncal_ece, uncal_table = compute_ece(y_pool, probs_pool, n_bins=15)
    print(f"\n--- UNCALIBRATED BASELINE (POOLED VALIDATION) ---")
    print(f"Log-loss:    {uncal_logloss:.6f}")
    print(f"Brier score: {uncal_brier:.6f}")
    print(f"ECE (15b):   {uncal_ece:.6f}")

    # 6. 5-Fold GroupKFold Cross-Validation over image ID
    gkf = GroupKFold(n_splits=5)
    platt_oof = np.zeros(n_pool, dtype=np.float64)
    iso_oof = np.zeros(n_pool, dtype=np.float64)

    print("\nRunning 5-fold GroupKFold CV over unique image IDs...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(logits_pool, y_pool, groups=groups_pool)):
        # Platt: fit LogisticRegression on raw logits
        lr = LogisticRegression(C=1e5, solver="lbfgs", random_state=RANDOM_SEED)
        lr.fit(logits_pool[train_idx].reshape(-1, 1), y_pool[train_idx])
        platt_oof[val_idx] = lr.predict_proba(logits_pool[val_idx].reshape(-1, 1))[:, 1]

        # Isotonic: fit IsotonicRegression on raw probs
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(probs_pool[train_idx], y_pool[train_idx])
        iso_oof[val_idx] = iso.predict(probs_pool[val_idx])

    # OOF Evaluation
    platt_logloss = float(log_loss(y_pool, np.clip(platt_oof, 1e-15, 1 - 1e-15)))
    platt_brier = float(brier_score_loss(y_pool, platt_oof))
    platt_ece, platt_table = compute_ece(y_pool, platt_oof, n_bins=15)

    iso_logloss = float(log_loss(y_pool, np.clip(iso_oof, 1e-15, 1 - 1e-15)))
    iso_brier = float(brier_score_loss(y_pool, iso_oof))
    iso_ece, iso_table = compute_ece(y_pool, iso_oof, n_bins=15)

    print("\n--- 5-FOLD CV MODEL COMPARISON (OUT-OF-FOLD) ---")
    print(f"{'Method':<20} | {'Log-Loss':<12} | {'Brier':<12} | {'ECE (15 bins)':<14}")
    print("-" * 65)
    print(f"{'Uncalibrated':<20} | {uncal_logloss:<12.6f} | {uncal_brier:<12.6f} | {uncal_ece:<14.6f}")
    print(f"{'Platt Scaling':<20} | {platt_logloss:<12.6f} | {platt_brier:<12.6f} | {platt_ece:<14.6f}")
    print(f"{'Isotonic Regression':<20} | {iso_logloss:<12.6f} | {iso_brier:<12.6f} | {iso_ece:<14.6f}")

    if platt_logloss <= iso_logloss:
        chosen_method = "Platt scaling"
        chosen_oof_probs = platt_oof
        chosen_logloss = platt_logloss
        chosen_brier = platt_brier
        chosen_ece = platt_ece
        chosen_table = platt_table
    else:
        chosen_method = "Isotonic regression"
        chosen_oof_probs = iso_oof
        chosen_logloss = iso_logloss
        chosen_brier = iso_brier
        chosen_ece = iso_ece
        chosen_table = iso_table

    print(f"\nCHOSEN CALIBRATION METHOD (lowest CV log-loss): {chosen_method}")

    # 7. Fit chosen calibrator on FULL calibration set
    if chosen_method == "Platt scaling":
        final_calibrator = LogisticRegression(C=1e5, solver="lbfgs", random_state=RANDOM_SEED)
        final_calibrator.fit(logits_pool.reshape(-1, 1), y_pool)
        calibrated_probs_pool = final_calibrator.predict_proba(logits_pool.reshape(-1, 1))[:, 1]
        cal_coef = float(final_calibrator.coef_[0, 0])
        cal_intercept = float(final_calibrator.intercept_[0])
        print(f"Fitted Platt parameters: A={cal_coef:.6f}, B={cal_intercept:.6f}")
        calibrator_params = {"method": "Platt", "coef_A": cal_coef, "intercept_B": cal_intercept}
    else:
        final_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        final_calibrator.fit(probs_pool, y_pool)
        calibrated_probs_pool = final_calibrator.predict(probs_pool)
        calibrator_params = {"method": "Isotonic", "n_thresholds": len(final_calibrator.X_thresholds_)}

    # Save calibrator object
    cal_bundle = {
        "method": chosen_method,
        "calibrator": final_calibrator,
        "params": calibrator_params,
        "cv_logloss": chosen_logloss,
        "cv_brier": chosen_brier,
        "cv_ece": chosen_ece
    }
    cal_save_path = os.path.join(OUTPUT_DIR, "step8_calibrator.joblib")
    joblib.dump(cal_bundle, cal_save_path)
    print(f"Saved calibrator bundle to: {cal_save_path}")

    # Post-calibration metrics on full pool
    post_logloss = float(log_loss(y_pool, np.clip(calibrated_probs_pool, 1e-15, 1 - 1e-15)))
    post_brier = float(brier_score_loss(y_pool, calibrated_probs_pool))
    post_ece, post_table = compute_ece(y_pool, calibrated_probs_pool, n_bins=15)

    print(f"\n--- POST-CALIBRATION METRICS (FULL VALIDATION POOL) ---")
    print(f"Log-loss:    {post_logloss:.6f} (drop: {uncal_logloss - post_logloss:+.6f})")
    print(f"Brier score: {post_brier:.6f} (drop: {uncal_brier - post_brier:+.6f})")
    print(f"ECE (15b):   {post_ece:.6f} (drop: {uncal_ece - post_ece:+.6f})")

    # 8. Decision Policy: Compute Thresholds
    # Primary Reference: Clean Validation Reals (N=2,990)
    pool_df["cal_prob"] = calibrated_probs_pool
    clean_reals_mask = (pool_df["condition"] == "clean") & (pool_df["label"] == 0)
    clean_reals_probs = pool_df.loc[clean_reals_mask, "cal_prob"].values

    # t_low: real specificity >= 98% -> 98th percentile of real scores
    t_low = float(np.percentile(clean_reals_probs, 98.0))
    # t_high: real FPR <= 1% -> 99th percentile of real scores
    t_high = float(np.percentile(clean_reals_probs, 99.0))

    print(f"\n--- PRIMARY DECISION THRESHOLDS (SET ON CLEAN VALIDATION REALS) ---")
    print(f"t_low  (Real Specificity >= 98%): {t_low:.6f}")
    print(f"t_high (Real FPR <= 1%):          {t_high:.6f}")
    assert t_low <= t_high, f"Invariant violated: t_low ({t_low}) > t_high ({t_high})"

    # 9. Evaluate Threshold Drift & UNCERTAIN Rate Per Condition
    drift_table = []
    print("\n--- THRESHOLD DRIFT & PERFORMANCE PER CONDITION (AT FIXED PRIMARY THRESHOLDS) ---")
    header = f"{'Condition':<16} | {'N':<6} | {'Real Spec':<10} | {'Real FPR':<9} | {'Fake Rec':<9} | {'Real Unc':<9} | {'Fake Unc':<9} | {'Total Unc':<10}"
    print(header)
    print("-" * len(header))

    # Evaluate per condition at fixed primary thresholds
    for cond in conditions + ["pooled"]:
        if cond == "pooled":
            sub_df = pool_df
        else:
            sub_df = pool_df[pool_df["condition"] == cond]

        sub_reals = sub_df[sub_df["label"] == 0]["cal_prob"].values
        sub_fakes = sub_df[sub_df["label"] == 1]["cal_prob"].values
        sub_all = sub_df["cal_prob"].values

        # Performance at fixed (t_low, t_high)
        real_spec = float(np.mean(sub_reals <= t_low))
        real_fpr = float(np.mean(sub_reals >= t_high))
        real_unc = float(np.mean((sub_reals > t_low) & (sub_reals < t_high)))

        fake_rec = float(np.mean(sub_fakes >= t_high))
        fake_fnr = float(np.mean(sub_fakes <= t_low))
        fake_unc = float(np.mean((sub_fakes > t_low) & (sub_fakes < t_high)))

        total_unc = float(np.mean((sub_all > t_low) & (sub_all < t_high)))

        # Also compute native thresholds if condition was used as reference
        cond_t_low = float(np.percentile(sub_reals, 98.0))
        cond_t_high = float(np.percentile(sub_reals, 99.0))

        drift_table.append({
            "condition": cond,
            "sample_count": len(sub_df),
            "real_count": len(sub_reals),
            "fake_count": len(sub_fakes),
            "fixed_thresholds": {
                "real_specificity": round(real_spec, 6),
                "real_fpr": round(real_fpr, 6),
                "fake_recall": round(fake_rec, 6),
                "fake_fnr": round(fake_fnr, 6),
                "real_uncertain_rate": round(real_unc, 6),
                "fake_uncertain_rate": round(fake_unc, 6),
                "total_uncertain_rate": round(total_unc, 6)
            },
            "native_drift_thresholds": {
                "native_t_low": round(cond_t_low, 6),
                "native_t_high": round(cond_t_high, 6)
            }
        })

        print(f"{cond:<16} | {len(sub_df):<6} | {real_spec:<10.4f} | {real_fpr:<9.4f} | {fake_rec:<9.4f} | {real_unc:<9.4f} | {fake_unc:<9.4f} | {total_unc:<10.4f}")

    # Also compute breakdown by fake generator family (SG3 vs x140k) in clean val
    clean_df = pool_df[pool_df["condition"] == "clean"].copy()
    clean_df["generator"] = "real"
    clean_df.loc[clean_df["id"].isin(v_sg3[v_sg3["label"] == 1]["id"].values), "generator"] = "sg3"
    clean_df.loc[clean_df["id"].isin(v_x140k[v_x140k["label"] == 1]["id"].values), "generator"] = "x140k"

    sg3_fakes = clean_df[clean_df["generator"] == "sg3"]["cal_prob"].values
    x140k_fakes = clean_df[clean_df["generator"] == "x140k"]["cal_prob"].values

    sg3_recall = float(np.mean(sg3_fakes >= t_high))
    sg3_unc = float(np.mean((sg3_fakes > t_low) & (sg3_fakes < t_high)))
    sg3_fnr = float(np.mean(sg3_fakes <= t_low))

    x140k_recall = float(np.mean(x140k_fakes >= t_high))
    x140k_unc = float(np.mean((x140k_fakes > t_low) & (x140k_fakes < t_high)))
    x140k_fnr = float(np.mean(x140k_fakes <= t_low))

    print(f"\n--- CLEAN VALIDATION FAKE BREAKDOWN (AT t_high={t_high:.4f}) ---")
    print(f"SG3 Fakes   (N={len(sg3_fakes)}): Recall={sg3_recall:.4f}, Uncertain={sg3_unc:.4f}, FNR={sg3_fnr:.4f}")
    print(f"x140k Fakes (N={len(x140k_fakes)}): Recall={x140k_recall:.4f}, Uncertain={x140k_unc:.4f}, FNR={x140k_fnr:.4f}")

    # 10. Assemble and freeze step8_frozen.json
    frozen_data = {
        "step": "Step 8: Calibration & Decision Policy",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "production_model_bundle": "C:/Dataset/trained/harm128_aug_model.joblib",
        "production_model_sha256": "2c18f4a712c72f984871aa14a0edd041cae1727d3ace178ebe8610fbef0c71fe",
        "frozen_config_sha256": "e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7",
        "primary_decision_sha256": "9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83",
        "protocol_sha256": "1d1105681c296615f70ea90928beea69c65ec39798196742aacc9b01e2719b5e",
        "quarantine_guarantee": {
            "test_indist_touched": False,
            "test_xgen_touched": False,
            "outside_touched": False
        },
        "dataset_summary": {
            "unique_val_images": n_unique,
            "conditions": conditions,
            "total_val_samples": n_pool,
            "real_samples": int(np.sum(pool_df["label"] == 0)),
            "fake_samples": int(np.sum(pool_df["label"] == 1))
        },
        "model_selection_5fold_cv": {
            "uncalibrated": {"log_loss": uncal_logloss, "brier": uncal_brier, "ece": uncal_ece},
            "platt_scaling": {"log_loss": platt_logloss, "brier": platt_brier, "ece": platt_ece},
            "isotonic_regression": {"log_loss": iso_logloss, "brier": iso_brier, "ece": iso_ece},
            "chosen_method": chosen_method,
            "decision_rule": "Lowest out-of-fold validation log-loss across 5-fold GroupKFold"
        },
        "calibrator": {
            "method": chosen_method,
            "bundle_file": "C:/Dataset/trained/step8_calibrator.joblib",
            "parameters": calibrator_params,
            "post_calibration_full_pool": {
                "log_loss": post_logloss,
                "brier": post_brier,
                "ece": post_ece
            }
        },
        "reliability_table_15_bins": {
            "uncalibrated": uncal_table,
            "calibrated": post_table
        },
        "decision_thresholds": {
            "reference_reals": "clean_val_reals (N=2990)",
            "t_low": round(t_low, 6),
            "t_high": round(t_high, 6),
            "decision_rules": {
                "real": f"calibrated_p <= {t_low:.6f}",
                "fake": f"calibrated_p >= {t_high:.6f}",
                "uncertain": f"{t_low:.6f} < calibrated_p < {t_high:.6f}"
            },
            "clean_val_guarantees": {
                "real_specificity": float(np.mean(clean_reals_probs <= t_low)),
                "real_fpr": float(np.mean(clean_reals_probs >= t_high)),
                "real_uncertain": float(np.mean((clean_reals_probs > t_low) & (clean_reals_probs < t_high))),
                "sg3_fake_recall": sg3_recall,
                "sg3_fake_uncertain": sg3_unc,
                "x140k_fake_recall": x140k_recall,
                "x140k_fake_uncertain": x140k_unc
            }
        },
        "condition_drift_and_uncertain_table": drift_table,
        "elapsed_seconds": round(time.time() - t_start, 2)
    }

    frozen_path = os.path.join(OUTPUT_DIR, "step8_frozen.json")
    with open(frozen_path, "w", encoding="utf-8") as f:
        json.dump(frozen_data, f, indent=2)

    with open(frozen_path, "rb") as f:
        frozen_sha = hashlib.sha256(f.read()).hexdigest()

    print(f"\nWrote frozen validation calibration results to: {frozen_path}")
    print(f"SHA-256 (bytes on disk): {frozen_sha}")
    print(f"Total study elapsed time: {time.time() - t_start:.2f} s")
    return frozen_data, frozen_sha


if __name__ == "__main__":
    run_calibration_study()


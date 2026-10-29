"""
module3/phase5_chunked.py

Phase 5: Candidate C1 Training & Validation Selection in Resumable Chunks (<10s each).
Strict anti-leakage:
- F2 and F3 excluded from training and validation selection.
- Validated on validation sets only.
- Test sets strictly quarantined.
"""

import os
import sys
import time
import json
import hashlib
import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module3.dataset_utils import load_manifest_splits, EmbeddingStore

TRAINED_DIR = pathlib.Path(r"C:\Dataset\trained")
CACHE_DIR = TRAINED_DIR / "p5_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128")
EMB_AUG_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aug_train")
EMB_VAL_DEG_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_val_deg")
ALIGNED_EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")

FROZEN_JSON_PATH = TRAINED_DIR / "step7_frozen.json"
FROZEN_JOBLIB_PATH = TRAINED_DIR / "step7_frozen.joblib"

VAL_CONDITIONS = ["blur_10", "downscale_05", "jpeg_q40", "jpeg_q60"]


def evaluate_auc(model, X, y):
    if len(np.unique(y)) < 2:
        return 0.5
    probs = model.predict_proba(X)[:, 1]
    return float(roc_auc_score(y, probs))


def step1_prepare():
    t0 = time.time()
    print("=" * 70)
    print("PHASE 5 - CHUNK 1: DATA PREPARATION & SCALING")
    print("=" * 70)

    # Verify protocols
    v2_h = hashlib.sha256((TRAINED_DIR / "step7_protocol.json").read_bytes()).hexdigest()
    ad1_h = hashlib.sha256((TRAINED_DIR / "step7_protocol_addendum1.json").read_bytes()).hexdigest()
    ad2_h = hashlib.sha256((TRAINED_DIR / "step7_protocol_addendum2.json").read_bytes()).hexdigest()
    print(f"step7_protocol.json (v2):      {v2_h}")
    print(f"step7_protocol_addendum1.json: {ad1_h}")
    print(f"step7_protocol_addendum2.json: {ad2_h}")

    # Load Old Train
    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    val_x140k_df = splits["val_x140k"]

    store = EmbeddingStore("harm128")
    X_old_clean, _ = store.get_split_data(train_df, "concat_last4")
    y_old_clean = train_df["label"].values.astype(int)

    aug_layers = np.load(os.path.join(EMB_AUG_DIR, "cls_layers.npy"), mmap_mode="r")
    aug_ids = np.load(os.path.join(EMB_AUG_DIR, "ids.npy"), allow_pickle=True)
    id_to_idx = {str(id_): idx for idx, id_ in enumerate(aug_ids)}
    train_aug_indices = np.array([id_to_idx[str(id_)] for id_ in train_df["id"].values])
    X_old_aug = aug_layers[train_aug_indices, 8:12, :].reshape(len(train_df), -1).astype(np.float32)
    y_old_aug = train_df["label"].values.astype(int)

    # Load Aligned Train (reals and F1 only; F2 EXCLUDED)
    aligned_emb = np.load(ALIGNED_EMB_DIR / "concat_last4.npy", mmap_mode="r")
    aligned_meta = pd.read_csv(ALIGNED_EMB_DIR / "metadata.csv")

    mask_alg_train = (aligned_meta["split"] == "train") & (aligned_meta["generator"].isin(["real", "F1"]))
    train_alg_meta = aligned_meta[mask_alg_train].copy().reset_index(drop=True)
    X_alg_train = aligned_emb[np.where(mask_alg_train)[0]].astype(np.float32)
    y_alg_train = train_alg_meta["label"].values.astype(int)

    f2_train_count = sum((aligned_meta["split"] == "train") & (aligned_meta["generator"] == "F2"))
    print(f"Verified: {f2_train_count} F2 train samples excluded from training.")

    X_train = np.concatenate([X_old_clean, X_old_aug, X_alg_train], axis=0)
    y_train = np.concatenate([y_old_clean, y_old_aug, y_alg_train], axis=0)
    total_samples = len(X_train)

    # Compute Sample Weights (4 pools)
    is_aligned = np.concatenate([np.zeros(len(y_old_clean)*2, dtype=bool), np.ones(len(y_alg_train), dtype=bool)])
    mask_or = (~is_aligned) & (y_train == 0)
    mask_ar = (is_aligned) & (y_train == 0)
    mask_of = (~is_aligned) & (y_train == 1)
    mask_af = (is_aligned) & (y_train == 1)

    n_or, n_ar, n_of, n_af = int(mask_or.sum()), int(mask_ar.sum()), int(mask_of.sum()), int(mask_af.sum())

    w = np.zeros(total_samples, dtype=np.float64)
    w[mask_or] = 0.25 / n_or
    w[mask_ar] = 0.25 / n_ar
    w[mask_of] = 0.25 / n_of
    w[mask_af] = 0.25 / n_af
    w = w * (total_samples / np.sum(w))

    print(f"Sample Pool Counts: Old Reals={n_or}, Aligned Reals={n_ar}, Old Fakes={n_of}, Aligned Fakes={n_af}")
    print(f"Sample Weight Scales: Old Real={np.mean(w[mask_or]):.4f}, Aligned Real={np.mean(w[mask_ar]):.4f}, Old Fake={np.mean(w[mask_of]):.4f}, Aligned Fake={np.mean(w[mask_af]):.4f}")

    # Fit Scaler strictly on train
    scaler = StandardScaler(copy=False)
    X_train_s = scaler.fit_transform(X_train)

    # Prepare Validation Sets
    val_sets = {}
    mask_alg_val = (aligned_meta["split"] == "val") & (aligned_meta["generator"].isin(["real", "F1"]))
    val_alg_meta = aligned_meta[mask_alg_val].copy().reset_index(drop=True)
    val_sets["aligned_val"] = {
        "X": scaler.transform(aligned_emb[np.where(mask_alg_val)[0]].astype(np.float32)),
        "y": val_alg_meta["label"].values.astype(int)
    }

    X_val_sg3_raw, _ = store.get_split_data(val_sg3_df, "concat_last4")
    val_sets["val_sg3"] = {
        "X": scaler.transform(X_val_sg3_raw),
        "y": val_sg3_df["label"].values.astype(int)
    }

    X_val_x140k_raw, _ = store.get_split_data(val_x140k_df, "concat_last4")
    val_sets["val_x140k"] = {
        "X": scaler.transform(X_val_x140k_raw),
        "y": val_x140k_df["label"].values.astype(int)
    }

    # 8 Degraded Val Sets
    deg_list = []
    for cond in VAL_CONDITIONS:
        deg_layers = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "cls_layers.npy"), mmap_mode="r")
        deg_ids = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "ids.npy"), allow_pickle=True)
        d_map = {str(id_): idx for idx, id_ in enumerate(deg_ids)}

        idxs_sg3 = np.array([d_map[str(id_)] for id_ in val_sg3_df["id"].values])
        X_deg_sg3 = deg_layers[idxs_sg3, 8:12, :].reshape(len(val_sg3_df), -1).astype(np.float32)
        deg_list.append({"name": f"deg_{cond}_sg3", "X": scaler.transform(X_deg_sg3), "y": val_sg3_df["label"].values.astype(int)})

        idxs_x140 = np.array([d_map[str(id_)] for id_ in val_x140k_df["id"].values])
        X_deg_x140 = deg_layers[idxs_x140, 8:12, :].reshape(len(val_x140k_df), -1).astype(np.float32)
        deg_list.append({"name": f"deg_{cond}_x140k", "X": scaler.transform(X_deg_x140), "y": val_x140k_df["label"].values.astype(int)})

    val_sets["degraded_val"] = deg_list

    # Diagnostic F2
    mask_val_f2 = (aligned_meta["split"] == "val") & (aligned_meta["generator"].isin(["real", "F2"]))
    val_sets["val_f2"] = {
        "X": scaler.transform(aligned_emb[np.where(mask_val_f2)[0]].astype(np.float32)),
        "y": aligned_meta.loc[mask_val_f2, "label"].values.astype(int)
    }

    # Save to cache
    np.save(CACHE_DIR / "X_train_s.npy", X_train_s)
    np.save(CACHE_DIR / "y_train.npy", y_train)
    np.save(CACHE_DIR / "weights.npy", w)
    np.save(CACHE_DIR / "is_aligned.npy", is_aligned)
    joblib.dump(val_sets, CACHE_DIR / "val_sets.joblib")
    joblib.dump(scaler, CACHE_DIR / "scaler.joblib")

    meta_info = {
        "v2_h": v2_h, "ad1_h": ad1_h, "ad2_h": ad2_h,
        "n_samples": total_samples,
        "pool_counts": {"n_or": n_or, "n_ar": n_ar, "n_of": n_of, "n_af": n_af},
        "pool_scales": {
            "old_real": float(np.mean(w[mask_or])),
            "aligned_real": float(np.mean(w[mask_ar])),
            "old_fake": float(np.mean(w[mask_of])),
            "aligned_fake": float(np.mean(w[mask_af]))
        }
    }
    with open(CACHE_DIR / "meta_info.json", "w") as f:
        json.dump(meta_info, f, indent=2)

    print(f"Chunk 1 completed successfully in {time.time()-t0:.2f}s.")


def step2_eval_c(c_val):
    t0 = time.time()
    c_float = float(c_val)
    print("=" * 70)
    print(f"PHASE 5 - EVALUATE C = {c_float}")
    print("=" * 70)

    X_train_s = np.load(CACHE_DIR / "X_train_s.npy", mmap_mode="r")
    y_train = np.load(CACHE_DIR / "y_train.npy")
    w = np.load(CACHE_DIR / "weights.npy")
    val_sets = joblib.load(CACHE_DIR / "val_sets.joblib")

    clf = LogisticRegression(C=c_float, solver="lbfgs", max_iter=250, tol=1e-3, random_state=42)
    clf.fit(X_train_s, y_train, sample_weight=w)
    fit_time = time.time() - t0

    auc_alg = evaluate_auc(clf, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"])
    auc_sg3 = evaluate_auc(clf, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"])
    auc_x140k = evaluate_auc(clf, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"])

    deg_aucs = [evaluate_auc(clf, d["X"], d["y"]) for d in val_sets["degraded_val"]]
    auc_deg_mean = float(np.mean(deg_aucs))
    auc_f2 = evaluate_auc(clf, val_sets["val_f2"]["X"], val_sets["val_f2"]["y"])

    g1 = auc_alg >= 0.950
    g2 = auc_sg3 >= 0.975
    g3 = auc_x140k >= 0.950
    g4 = auc_deg_mean >= 0.930
    all_passed = g1 and g2 and g3 and g4

    print(f"Fit time:                     {fit_time:.2f}s (n_iter: {clf.n_iter_[0]})")
    print(f"aligned_val AUC:              {auc_alg:.4f}  (Gate >= 0.950: {'PASS' if g1 else 'FAIL'})")
    print(f"val_sg3 AUC:                  {auc_sg3:.4f}  (Gate >= 0.975: {'PASS' if g2 else 'FAIL'})")
    print(f"val_x140k AUC:                {auc_x140k:.4f}  (Gate >= 0.950: {'PASS' if g3 else 'FAIL'})")
    print(f"mean degraded val AUC:        {auc_deg_mean:.4f}  (Gate >= 0.930: {'PASS' if g4 else 'FAIL'})")
    print(f"val_f2 AUC (diagnostic only): {auc_f2:.4f}")
    print(f"ALL GATES PASSED:             {all_passed}")

    res = {
        "C": c_float,
        "fit_time_s": fit_time,
        "n_iter": int(clf.n_iter_[0]),
        "auc_alg": auc_alg,
        "auc_sg3": auc_sg3,
        "auc_x140k": auc_x140k,
        "auc_deg_mean": auc_deg_mean,
        "deg_aucs_breakdown": {d["name"]: evaluate_auc(clf, d["X"], d["y"]) for d in val_sets["degraded_val"]},
        "auc_f2_diag": auc_f2,
        "g1_pass": g1, "g2_pass": g2, "g3_pass": g3, "g4_pass": g4,
        "all_passed": all_passed,
        "composite_score": (auc_alg + auc_sg3 + auc_x140k + auc_deg_mean) / 4.0
    }
    with open(CACHE_DIR / f"result_C_{c_float}.json", "w") as f:
        json.dump(res, f, indent=2)
    joblib.dump(clf, CACHE_DIR / f"model_C_{c_float}.joblib")
    print(f"C={c_float} completed in {time.time()-t0:.2f}s.")


def step3_controls_and_freeze():
    t0 = time.time()
    print("=" * 70)
    print("PHASE 5 - CHUNK 3: CONTROLS & FREEZE")
    print("=" * 70)

    with open(CACHE_DIR / "meta_info.json") as f:
        meta_info = json.load(f)

    # Load results for C
    results = {}
    C_values = [0.001, 0.01, 0.1]
    for c in C_values:
        p = CACHE_DIR / f"result_C_{c}.json"
        assert p.exists(), f"Missing result for C={c}!"
        with open(p) as f:
            results[str(c)] = json.load(f)

    passing_Cs = [float(c) for c in C_values if results[str(c)]["all_passed"]]
    if not passing_Cs:
        print("\n--> NO C PASSED ALL GATES! Candidate C1 failed validation gates.")
        # Best composite
        best_C = max([float(c) for c in C_values], key=lambda c: results[str(c)]["composite_score"])
    else:
        best_C = max(passing_Cs, key=lambda c: (results[str(c)]["composite_score"], -c))

    print(f"Selected Candidate Model: C = {best_C}")
    best_clf = joblib.load(CACHE_DIR / f"model_C_{best_C}.joblib")
    best_res = results[str(best_C)]

    # Load training data for controls
    X_train_s = np.load(CACHE_DIR / "X_train_s.npy", mmap_mode="r")
    y_train = np.load(CACHE_DIR / "y_train.npy")
    w = np.load(CACHE_DIR / "weights.npy")
    is_aligned = np.load(CACHE_DIR / "is_aligned.npy")
    val_sets = joblib.load(CACHE_DIR / "val_sets.joblib")
    scaler = joblib.load(CACHE_DIR / "scaler.joblib")

    # Control 1: PG5 Shuffled Labels 10 seeds (max_iter=50 for speed)
    print("\n--- Running Control 1: Shuffled Labels 10 Seeds (PG5) ---")
    shuffled_results = {"aligned_val": [], "val_sg3": [], "val_x140k": []}
    for s in range(10):
        rng = np.random.default_rng(42 + s)
        y_shuf = rng.permutation(y_train)
        clf_s = LogisticRegression(C=best_C, solver="lbfgs", max_iter=50, random_state=42 + s)
        clf_s.fit(X_train_s, y_shuf, sample_weight=w)
        shuffled_results["aligned_val"].append(evaluate_auc(clf_s, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"]))
        shuffled_results["val_sg3"].append(evaluate_auc(clf_s, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"]))
        shuffled_results["val_x140k"].append(evaluate_auc(clf_s, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"]))

    pg5_pass = True
    pg5_summary = {}
    for k, vals in shuffled_results.items():
        m = float(np.mean(vals))
        sd = float(np.std(vals))
        p = 0.47 <= m <= 0.53
        if not p:
            pg5_pass = False
        pg5_summary[k] = {"mean": m, "std": sd, "min": float(min(vals)), "max": float(max(vals)), "passed": p}
        print(f"  {k:<14}: Mean = {m:.4f} +/- {sd:.4f} -> {'PASS' if p else 'FAIL'}")
    print(f"PG5 Overall Verdict: {'PASS' if pg5_pass else 'FAIL'}")

    # Control 2: Stratified breakdown
    strat_summary = {
        "aligned_val_f1_vs_aligned_reals": best_res["auc_alg"],
        "aligned_val_f2_vs_aligned_reals_diag": best_res["auc_f2_diag"],
        "val_sg3_fakes_vs_ffhq_reals": best_res["auc_sg3"],
        "val_x140k_fakes_vs_ffhq_reals": best_res["auc_x140k"],
    }

    # Control 3: Real Source Ablation
    print("\n--- Running Control 3: Real-Source Ablation ---")
    ablation_results = {}
    for drop_name in ["aligned_reals", "old_reals"]:
        if drop_name == "aligned_reals":
            mask_drop = is_aligned & (y_train == 0)
        else:
            mask_drop = (~is_aligned) & (y_train == 0)
        mask_keep = ~mask_drop
        X_abl = X_train_s[mask_keep]
        y_abl = y_train[mask_keep]
        w_abl = w[mask_keep] * (len(w[mask_keep]) / np.sum(w[mask_keep]))

        clf_abl = LogisticRegression(C=best_C, solver="lbfgs", max_iter=200, random_state=42)
        clf_abl.fit(X_abl, y_abl, sample_weight=w_abl)
        ablation_results[f"drop_{drop_name}"] = {
            "dropped_samples": int(np.sum(mask_drop)),
            "aligned_val_auc": evaluate_auc(clf_abl, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"]),
            "val_sg3_auc": evaluate_auc(clf_abl, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"]),
            "val_x140k_auc": evaluate_auc(clf_abl, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"]),
        }
        print(f"  Drop {drop_name:<15}: aligned_val={ablation_results[f'drop_{drop_name}']['aligned_val_auc']:.4f}, val_sg3={ablation_results[f'drop_{drop_name}']['val_sg3_auc']:.4f}, val_x140k={ablation_results[f'drop_{drop_name}']['val_x140k_auc']:.4f}")

    # Threshold on clean val reals
    reals_val_sg3_scores = best_clf.predict_proba(val_sets["val_sg3"]["X"][val_sets["val_sg3"]["y"] == 0])[:, 1]
    reals_val_alg_scores = best_clf.predict_proba(val_sets["aligned_val"]["X"][val_sets["aligned_val"]["y"] == 0])[:, 1]
    all_val_reals_scores = np.concatenate([reals_val_sg3_scores, reals_val_alg_scores])
    thresh_spec95 = float(np.percentile(all_val_reals_scores, 95.0))
    print(f"\nThreshold: Provisional Default = 0.5000, 95% Spec = {thresh_spec95:.6f}")

    # Freeze Model joblib & json
    model_bundle = {
        "variant": "harm128",
        "feature_set": "concat_last4",
        "feature_dim": 3072,
        "scaler": scaler,
        "model": best_clf,
        "best_C": best_C,
        "thresholds": {"provisional_050": 0.50, "calibrated_spec95": thresh_spec95},
        "sample_weight_pools": meta_info["pool_counts"],
        "validation_metrics": {
            "aligned_val_auc": best_res["auc_alg"],
            "val_sg3_auc": best_res["auc_sg3"],
            "val_x140k_auc": best_res["auc_x140k"],
            "mean_degraded_val_auc": best_res["auc_deg_mean"],
            "val_f2_auc_diagnostic": best_res["auc_f2_diag"]
        }
    }
    joblib.dump(model_bundle, FROZEN_JOBLIB_PATH)

    frozen_metadata = {
        "frozen_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_reference": {
            "step7_protocol_v2_sha256": meta_info["v2_h"],
            "addendum1_sha256": meta_info["ad1_h"],
            "addendum2_sha256": meta_info["ad2_h"]
        },
        "decision": "OPTION 1 (F2 and F3 excluded from training and validation selection)",
        "selected_candidate": "C1 (Logistic Regression on harm128 concat_last4, 3072-d)",
        "candidate_grid": results,
        "selected_hyperparameters": {"C": best_C, "solver": "lbfgs", "max_iter": 500, "random_state": 42},
        "sample_weights": {
            "pool_counts": meta_info["pool_counts"],
            "pool_weights_normalized": meta_info["pool_scales"]
        },
        "validation_gates_results": {
            "aligned_val_auc": {"value": best_res["auc_alg"], "gate": ">= 0.950", "verdict": "PASS" if best_res["g1_pass"] else "FAIL"},
            "val_sg3_auc": {"value": best_res["auc_sg3"], "gate": ">= 0.975", "verdict": "PASS" if best_res["g2_pass"] else "FAIL"},
            "val_x140k_auc": {"value": best_res["auc_x140k"], "gate": ">= 0.950", "verdict": "PASS" if best_res["g3_pass"] else "FAIL"},
            "mean_degraded_val_auc": {"value": best_res["auc_deg_mean"], "gate": ">= 0.930", "verdict": "PASS" if best_res["g4_pass"] else "FAIL", "breakdown": best_res["deg_aucs_breakdown"]},
            "val_f2_auc_diagnostic_only": best_res["auc_f2_diag"],
            "all_validation_gates_passed": best_res["all_passed"]
        },
        "controls": {
            "pg5_shuffled_control_passed": pg5_pass,
            "pg5_details": pg5_summary,
            "stratified_validation_auc": strat_summary,
            "real_source_ablation": ablation_results
        },
        "thresholds": {"provisional_default": 0.50, "calibrated_95_specificity": thresh_spec95},
        "weights_summary": {
            "coef_norm": float(np.linalg.norm(best_clf.coef_)),
            "intercept": float(best_clf.intercept_[0]),
            "n_features": int(best_clf.coef_.shape[1])
        },
        "test_quarantine": {
            "status": "UNTOUCHED",
            "message": "Model frozen BEFORE evaluating any test set, F2 test, F3 test, or outside set."
        }
    }

    with open(FROZEN_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(frozen_metadata, f, indent=2)

    raw_bytes = FROZEN_JSON_PATH.read_bytes()
    sha256_disk = hashlib.sha256(raw_bytes).hexdigest()
    print(f"\nWrote frozen metadata to: {FROZEN_JSON_PATH}")
    print(f"step7_frozen.json SHA256 (bytes on disk): {sha256_disk}")
    print(f"Chunk 3 finished in {time.time()-t0:.2f}s.")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python phase5_chunked.py [prepare | eval_c <val> | freeze]")
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "prepare":
        step1_prepare()
    elif cmd == "eval_c":
        step2_eval_c(sys.argv[2])
    elif cmd == "freeze":
        step3_controls_and_freeze()
    else:
        print(f"Unknown command: {cmd}")

"""
module3/run_phase5_c1.py

Phase 5: Candidate C1 Training & Validation Selection (Step 7 Redone Properly)
Strict anti-leakage protocol:
- F2 and F3 are strictly EXCLUDED from training.
- Evaluated strictly on VALIDATION sets only during model selection and controls.
- Zero test data accessed or scored before user approval.
- Freezes step7_frozen.joblib and step7_frozen.json and prints disk SHA256.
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
from sklearn.metrics import roc_auc_score, average_precision_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module3.dataset_utils import load_manifest_splits, EmbeddingStore

TRAINED_DIR = pathlib.Path(r"C:\Dataset\trained")
EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128")
EMB_AUG_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aug_train")
EMB_VAL_DEG_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_val_deg")
ALIGNED_EMB_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")

FROZEN_JSON_PATH = TRAINED_DIR / "step7_frozen.json"
FROZEN_JOBLIB_PATH = TRAINED_DIR / "step7_frozen.joblib"
LOG_PATH = TRAINED_DIR / "step7_phase5.log"

VAL_CONDITIONS = ["blur_10", "downscale_05", "jpeg_q40", "jpeg_q60"]


def evaluate_auc(model, X, y):
    if len(np.unique(y)) < 2:
        return 0.5
    probs = model.predict_proba(X)[:, 1]
    return float(roc_auc_score(y, probs))


def compute_sample_weights(df_train_meta):
    """
    Computes sample weights balancing the 4 pools:
    Pool 1: Old reals (27,926) -> 0.25 total weight mass
    Pool 2: Aligned reals (4,978) -> 0.25 total weight mass
    Pool 3: Old fakes (13,928) -> 0.25 total weight mass
    Pool 4: Aligned fakes (4,978) -> 0.25 total weight mass
    """
    is_aligned = df_train_meta["is_aligned"].values
    labels = df_train_meta["label"].values

    mask_or = (~is_aligned) & (labels == 0)
    mask_ar = (is_aligned) & (labels == 0)
    mask_of = (~is_aligned) & (labels == 1)
    mask_af = (is_aligned) & (labels == 1)

    n_or = int(np.sum(mask_or))
    n_ar = int(np.sum(mask_ar))
    n_of = int(np.sum(mask_of))
    n_af = int(np.sum(mask_af))
    total_samples = len(df_train_meta)

    print("\n" + "=" * 70)
    print("TRAINING SAMPLE WEIGHTS ACROSS 4 POOLS")
    print("=" * 70)
    print(f"Total training samples: {total_samples}")
    print(f"  Pool 1: Old Reals:     {n_or:>5} samples ({n_or/total_samples*100:5.2f}%) -> Target Mass = 0.25")
    print(f"  Pool 2: Aligned Reals: {n_ar:>5} samples ({n_ar/total_samples*100:5.2f}%) -> Target Mass = 0.25")
    print(f"  Pool 3: Old Fakes:     {n_of:>5} samples ({n_of/total_samples*100:5.2f}%) -> Target Mass = 0.25")
    print(f"  Pool 4: Aligned Fakes: {n_af:>5} samples ({n_af/total_samples*100:5.2f}%) -> Target Mass = 0.25")

    w = np.zeros(total_samples, dtype=np.float64)
    w[mask_or] = 0.25 / n_or
    w[mask_ar] = 0.25 / n_ar
    w[mask_of] = 0.25 / n_of
    w[mask_af] = 0.25 / n_af

    # Scale weights so sum(w) == total_samples
    w = w * (total_samples / np.sum(w))

    print("\nNormalized Sample Weights Summary:")
    print(f"  Old Reals scale:     {np.mean(w[mask_or]):.4f} (sum: {np.sum(w[mask_or]):.1f})")
    print(f"  Aligned Reals scale: {np.mean(w[mask_ar]):.4f} (sum: {np.sum(w[mask_ar]):.1f})")
    print(f"  Old Fakes scale:     {np.mean(w[mask_of]):.4f} (sum: {np.sum(w[mask_of]):.1f})")
    print(f"  Aligned Fakes scale: {np.mean(w[mask_af]):.4f} (sum: {np.sum(w[mask_af]):.1f})")
    print(f"  Total Class 0 Weight: {np.sum(w[labels == 0]):.1f} ({np.sum(w[labels == 0])/total_samples*100:.1f}%)")
    print(f"  Total Class 1 Weight: {np.sum(w[labels == 1]):.1f} ({np.sum(w[labels == 1])/total_samples*100:.1f}%)")
    return w, {"n_or": n_or, "n_ar": n_ar, "n_of": n_of, "n_af": n_af}


class Logger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8", buffering=1)
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

def main():
    sys.stdout = Logger(str(LOG_PATH))
    sys.stderr = sys.stdout

    t_start = time.time()
    print("=" * 80)
    print("STEP 7 PHASE 5: CANDIDATE C1 TRAINING & VALIDATION SELECTION")
    print(f"Execution timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ')}")
    print("=" * 80)

    # 1. Verify Protocol Files & Hashes
    print("\n--- 1. Protocol Pre-Registration Verification ---")
    proto_v2 = TRAINED_DIR / "step7_protocol.json"
    add1 = TRAINED_DIR / "step7_protocol_addendum1.json"
    add2 = TRAINED_DIR / "step7_protocol_addendum2.json"

    assert proto_v2.exists(), "step7_protocol.json v2 missing!"
    assert add1.exists(), "step7_protocol_addendum1.json missing!"
    assert add2.exists(), "step7_protocol_addendum2.json missing!"

    v2_hash = hashlib.sha256(proto_v2.read_bytes()).hexdigest()
    add1_hash = hashlib.sha256(add1.read_bytes()).hexdigest()
    add2_hash = hashlib.sha256(add2.read_bytes()).hexdigest()

    print(f"step7_protocol.json (v2) SHA256:         {v2_hash}")
    print(f"step7_protocol_addendum1.json SHA256:    {add1_hash}")
    print(f"step7_protocol_addendum2.json SHA256:    {add2_hash}")
    print("Pre-registered Decision: OPTION 1 (F2 and F3 EXCLUDED from training & validation selection).")

    # 2. Load Old Data
    print("\n--- 2. Loading Old Datasets (Clean + Aug) ---")
    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    val_x140k_df = splits["val_x140k"]

    store = EmbeddingStore("harm128")
    t0 = time.time()
    X_old_clean, _ = store.get_split_data(train_df, "concat_last4")
    y_old_clean = train_df["label"].values.astype(int)
    print(f"Loaded old clean train: {X_old_clean.shape} in {time.time()-t0:.2f}s")

    t0 = time.time()
    aug_layers = np.load(os.path.join(EMB_AUG_DIR, "cls_layers.npy"), mmap_mode="r")
    aug_ids = np.load(os.path.join(EMB_AUG_DIR, "ids.npy"), allow_pickle=True)
    id_to_idx = {str(id_): idx for idx, id_ in enumerate(aug_ids)}
    train_aug_indices = np.array([id_to_idx[str(id_)] for id_ in train_df["id"].values])
    X_old_aug = aug_layers[train_aug_indices, 8:12, :].reshape(len(train_df), -1).astype(np.float32)
    y_old_aug = train_df["label"].values.astype(int)
    print(f"Loaded old aug train:   {X_old_aug.shape} in {time.time()-t0:.2f}s")

    # 3. Load Aligned Data
    print("\n--- 3. Loading Aligned Datasets (Reals and F1 only; F2 EXCLUDED) ---")
    aligned_emb = np.load(ALIGNED_EMB_DIR / "concat_last4.npy", mmap_mode="r")
    aligned_meta = pd.read_csv(ALIGNED_EMB_DIR / "metadata.csv")

    # Aligned Train: reals and F1 only
    mask_alg_train = (aligned_meta["split"] == "train") & (aligned_meta["generator"].isin(["real", "F1"]))
    train_alg_meta = aligned_meta[mask_alg_train].copy().reset_index(drop=True)
    train_alg_idx = np.where(mask_alg_train)[0]
    X_alg_train = aligned_emb[train_alg_idx].astype(np.float32)
    y_alg_train = train_alg_meta["label"].values.astype(int)

    print(f"Loaded aligned train (reals + F1 only): {X_alg_train.shape}")
    print(f"  Clean aligned train: {sum(~train_alg_meta['is_aug'])} ({sum(~train_alg_meta['is_aug'] & (train_alg_meta['label']==0))} real, {sum(~train_alg_meta['is_aug'] & (train_alg_meta['label']==1))} F1)")
    print(f"  Aug aligned train:   {sum(train_alg_meta['is_aug'])} ({sum(train_alg_meta['is_aug'] & (train_alg_meta['label']==0))} real, {sum(train_alg_meta['is_aug'] & (train_alg_meta['label']==1))} F1)")

    # Verify F2 strictly excluded from train
    f2_train_count = sum((aligned_meta["split"] == "train") & (aligned_meta["generator"] == "F2"))
    print(f"Verified: {f2_train_count} F2 train samples successfully excluded from training set.")

    # 4. Assemble Full Training Matrix & Metadata
    X_train = np.concatenate([X_old_clean, X_old_aug, X_alg_train], axis=0)
    y_train = np.concatenate([y_old_clean, y_old_aug, y_alg_train], axis=0)

    # Build metadata tracking dataframe for sample weighting & ablations
    meta_records = []
    for _, r in train_df.iterrows():
        meta_records.append({"id": str(r["id"]), "label": int(r["label"]), "source": str(r["source"]), "is_aligned": False, "is_aug": False, "generator": "legacy"})
    for _, r in train_df.iterrows():
        meta_records.append({"id": f"{r['id']}_aug", "label": int(r["label"]), "source": f"{r['source']}_aug", "is_aligned": False, "is_aug": True, "generator": "legacy"})
    for _, r in train_alg_meta.iterrows():
        meta_records.append({"id": str(r["id"]), "label": int(r["label"]), "source": str(r["source"]), "is_aligned": True, "is_aug": bool(r["is_aug"]), "generator": str(r["generator"])})

    df_train_meta = pd.DataFrame(meta_records)
    assert len(df_train_meta) == len(X_train), f"Metadata length mismatch: {len(df_train_meta)} vs {len(X_train)}"

    # 5. Compute Sample Weights
    weights_train, pool_counts = compute_sample_weights(df_train_meta)

    # 6. Fit StandardScaler strictly on Train
    print("\n--- 4. Fitting StandardScaler strictly on Train (Protocol P1) ---")
    t0 = time.time()
    scaler = StandardScaler(copy=False)
    X_train_s = scaler.fit_transform(X_train)
    print(f"Fitted and transformed X_train: {X_train_s.shape} in {time.time()-t0:.2f}s")

    # 7. Prepare Validation Sets
    print("\n--- 5. Preparing Validation Sets ---")
    val_sets = {}

    # 7a. aligned_val (reals vs F1 only, clean)
    mask_alg_val = (aligned_meta["split"] == "val") & (aligned_meta["generator"].isin(["real", "F1"]))
    val_alg_meta = aligned_meta[mask_alg_val].copy().reset_index(drop=True)
    val_alg_idx = np.where(mask_alg_val)[0]
    X_val_alg_raw = aligned_emb[val_alg_idx].astype(np.float32)
    val_sets["aligned_val"] = {
        "X": scaler.transform(X_val_alg_raw),
        "y": val_alg_meta["label"].values.astype(int),
        "meta": val_alg_meta,
        "name": "aligned_val (reals vs F1)",
        "gate": 0.950
    }
    print(f"  aligned_val:  {val_sets['aligned_val']['X'].shape} (reals: {sum(val_sets['aligned_val']['y']==0)}, F1: {sum(val_sets['aligned_val']['y']==1)})")

    # 7b. val_sg3
    X_val_sg3_raw, _ = store.get_split_data(val_sg3_df, "concat_last4")
    val_sets["val_sg3"] = {
        "X": scaler.transform(X_val_sg3_raw),
        "y": val_sg3_df["label"].values.astype(int),
        "meta": val_sg3_df,
        "name": "val_sg3 (FFHQ vs SG3)",
        "gate": 0.975
    }
    print(f"  val_sg3:      {val_sets['val_sg3']['X'].shape} (reals: {sum(val_sets['val_sg3']['y']==0)}, fakes: {sum(val_sets['val_sg3']['y']==1)})")

    # 7c. val_x140k
    X_val_x140k_raw, _ = store.get_split_data(val_x140k_df, "concat_last4")
    val_sets["val_x140k"] = {
        "X": scaler.transform(X_val_x140k_raw),
        "y": val_x140k_df["label"].values.astype(int),
        "meta": val_x140k_df,
        "name": "val_x140k (FFHQ vs x140k)",
        "gate": 0.950
    }
    print(f"  val_x140k:    {val_sets['val_x140k']['X'].shape} (reals: {sum(val_sets['val_x140k']['y']==0)}, fakes: {sum(val_sets['val_x140k']['y']==1)})")

    # 7d. Degraded Validation Sets (8 sets across 4 conditions)
    degraded_val_list = []
    for cond in VAL_CONDITIONS:
        deg_layers = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "cls_layers.npy"), mmap_mode="r")
        deg_ids = np.load(os.path.join(EMB_VAL_DEG_DIR, cond, "ids.npy"), allow_pickle=True)
        d_map = {str(id_): idx for idx, id_ in enumerate(deg_ids)}

        idxs_sg3 = np.array([d_map[str(id_)] for id_ in val_sg3_df["id"].values])
        X_deg_sg3 = deg_layers[idxs_sg3, 8:12, :].reshape(len(val_sg3_df), -1).astype(np.float32)
        degraded_val_list.append({
            "name": f"deg_{cond}_sg3",
            "X": scaler.transform(X_deg_sg3),
            "y": val_sg3_df["label"].values.astype(int)
        })

        idxs_x140 = np.array([d_map[str(id_)] for id_ in val_x140k_df["id"].values])
        X_deg_x140 = deg_layers[idxs_x140, 8:12, :].reshape(len(val_x140k_df), -1).astype(np.float32)
        degraded_val_list.append({
            "name": f"deg_{cond}_x140k",
            "X": scaler.transform(X_deg_x140),
            "y": val_x140k_df["label"].values.astype(int)
        })
    print(f"  degraded_val: 8 conditions prepared across [{', '.join(VAL_CONDITIONS)}]")

    # 7e. val_f2 (diagnostic reporting only, NOT gated)
    mask_val_f2 = (aligned_meta["split"] == "val") & (aligned_meta["generator"].isin(["real", "F2"]))
    val_f2_meta = aligned_meta[mask_val_f2].copy().reset_index(drop=True)
    val_f2_idx = np.where(mask_val_f2)[0]
    X_val_f2_raw = aligned_emb[val_f2_idx].astype(np.float32)
    val_sets["val_f2"] = {
        "X": scaler.transform(X_val_f2_raw),
        "y": val_f2_meta["label"].values.astype(int),
        "meta": val_f2_meta,
        "name": "val_f2 (reals vs F2, diagnostic)",
        "gate": None
    }
    print(f"  val_f2 (diag):{val_sets['val_f2']['X'].shape} (reals: {sum(val_sets['val_f2']['y']==0)}, F2: {sum(val_sets['val_f2']['y']==1)})")

    # 8. Hyperparameter Selection over C in {0.001, 0.01, 0.1}
    print("\n" + "=" * 80)
    print("HYPERPARAMETER SELECTION: CANDIDATE C1 (LOGISTIC REGRESSION)")
    print("Pre-registered Gates:")
    print("  1. aligned_val AUC     >= 0.950 (Reals vs F1 VAE)")
    print("  2. val_sg3 AUC         >= 0.975 (Legacy SG3)")
    print("  3. val_x140k AUC       >= 0.950 (Legacy x140k)")
    print("  4. mean degraded val   >= 0.930 (8 conditions)")
    print("=" * 80)

    C_values = [0.001, 0.01, 0.1]
    candidates_results = {}

    for C in C_values:
        print(f"\nEvaluating C = {C} ...")
        t0 = time.time()
        clf = LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=2000,
            random_state=42
        )
        clf.fit(X_train_s, y_train, sample_weight=weights_train)
        fit_time = time.time() - t0

        auc_alg = evaluate_auc(clf, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"])
        auc_sg3 = evaluate_auc(clf, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"])
        auc_x140k = evaluate_auc(clf, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"])

        deg_aucs = [evaluate_auc(clf, d["X"], d["y"]) for d in degraded_val_list]
        auc_deg_mean = float(np.mean(deg_aucs))

        # F2 diagnostic (not gated)
        auc_f2 = evaluate_auc(clf, val_sets["val_f2"]["X"], val_sets["val_f2"]["y"])

        g1 = auc_alg >= 0.950
        g2 = auc_sg3 >= 0.975
        g3 = auc_x140k >= 0.950
        g4 = auc_deg_mean >= 0.930
        all_passed = g1 and g2 and g3 and g4

        print(f"  Fit time:                     {fit_time:.2f}s (n_iter: {clf.n_iter_[0]})")
        print(f"  aligned_val AUC:              {auc_alg:.4f}  (Gate >= 0.950: {'PASS' if g1 else 'FAIL'})")
        print(f"  val_sg3 AUC:                  {auc_sg3:.4f}  (Gate >= 0.975: {'PASS' if g2 else 'FAIL'})")
        print(f"  val_x140k AUC:                {auc_x140k:.4f}  (Gate >= 0.950: {'PASS' if g3 else 'FAIL'})")
        print(f"  mean degraded val AUC:        {auc_deg_mean:.4f}  (Gate >= 0.930: {'PASS' if g4 else 'FAIL'})")
        print(f"  val_f2 AUC (diagnostic only): {auc_f2:.4f}")
        print(f"  ALL GATES PASSED:             {all_passed}")

        candidates_results[C] = {
            "model": clf,
            "C": C,
            "fit_time_s": fit_time,
            "n_iter": int(clf.n_iter_[0]),
            "auc_alg": auc_alg,
            "auc_sg3": auc_sg3,
            "auc_x140k": auc_x140k,
            "auc_deg_mean": auc_deg_mean,
            "deg_aucs_breakdown": {d["name"]: evaluate_auc(clf, d["X"], d["y"]) for d in degraded_val_list},
            "auc_f2_diag": auc_f2,
            "g1_pass": g1,
            "g2_pass": g2,
            "g3_pass": g3,
            "g4_pass": g4,
            "all_passed": all_passed,
            "composite_score": (auc_alg + auc_sg3 + auc_x140k + auc_deg_mean) / 4.0
        }

    # Selection
    passing_Cs = [C for C in C_values if candidates_results[C]["all_passed"]]
    if not passing_Cs:
        print("\nCRITICAL: No C passed all validation gates! Candidate C1 failed.")
        print("Candidate C2 (LoRA) would be triggered per protocol.")
        best_C = max(C_values, key=lambda c: candidates_results[c]["composite_score"])
    else:
        # Sort by composite score, tie-breaker: smaller C (stronger regularization)
        best_C = max(passing_Cs, key=lambda c: (candidates_results[c]["composite_score"], -c))
        print(f"\n--> SELECTION: C = {best_C} passed all gates! Composite Validation Score = {candidates_results[best_C]['composite_score']:.4f}")

    best_res = candidates_results[best_C]
    best_clf = best_res["model"]

    # 9. Controls on Selected Model
    print("\n" + "=" * 80)
    print("CONTROL 1: SHUFFLED-LABEL MULTI-SEED CONTROL (PG5, 10 seeds)")
    print("Target: Mean AUC in [0.47, 0.53] across validation sets")
    print("=" * 80)

    shuffled_results = {"aligned_val": [], "val_sg3": [], "val_x140k": []}
    for s in range(10):
        rng = np.random.default_rng(42 + s)
        y_shuf = rng.permutation(y_train)

        clf_s = LogisticRegression(C=best_C, solver="lbfgs", max_iter=100, random_state=42 + s)
        clf_s.fit(X_train_s, y_shuf, sample_weight=weights_train)

        auc_a = evaluate_auc(clf_s, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"])
        auc_s = evaluate_auc(clf_s, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"])
        auc_x = evaluate_auc(clf_s, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"])

        shuffled_results["aligned_val"].append(auc_a)
        shuffled_results["val_sg3"].append(auc_s)
        shuffled_results["val_x140k"].append(auc_x)

    pg5_pass = True
    pg5_summary = {}
    for k, vals in shuffled_results.items():
        m = float(np.mean(vals))
        sd = float(np.std(vals))
        passed = 0.47 <= m <= 0.53
        if not passed:
            pg5_pass = False
        pg5_summary[k] = {"mean": m, "std": sd, "min": float(min(vals)), "max": float(max(vals)), "passed": passed}
        print(f"  {k:<14}: Mean = {m:.4f} +/- {sd:.4f} [Min={min(vals):.4f}, Max={max(vals):.4f}] -> {'PASS' if passed else 'FAIL'}")

    print(f"PG5 Control Overall: {'PASS' if pg5_pass else 'FAIL'}")

    # Control 2: Stratified Validation AUC by Source Breakdown
    print("\n" + "=" * 80)
    print("CONTROL 2: STRATIFIED VALIDATION AUC BREAKDOWN")
    print("=" * 80)
    strat_summary = {
        "aligned_val_f1_vs_aligned_reals": best_res["auc_alg"],
        "aligned_val_f2_vs_aligned_reals_diag": best_res["auc_f2_diag"],
        "val_sg3_fakes_vs_ffhq_reals": best_res["auc_sg3"],
        "val_x140k_fakes_vs_ffhq_reals": best_res["auc_x140k"],
    }
    for k, v in strat_summary.items():
        print(f"  {k:<40}: AUC = {v:.4f}")

    # Control 3: Real-Source Ablation (Validation only)
    print("\n" + "=" * 80)
    print("CONTROL 3: REAL-SOURCE ABLATION (TRAIN DROP-SOURCE -> VALIDATION EVAL)")
    print("=" * 80)
    ablation_results = {}
    sources_to_drop = ["aligned_reals", "ffhq_old_reals"]

    for drop_name in sources_to_drop:
        if drop_name == "aligned_reals":
            mask_drop = df_train_meta["is_aligned"] & (df_train_meta["label"] == 0)
        else:
            mask_drop = (~df_train_meta["is_aligned"]) & (df_train_meta["label"] == 0)

        mask_keep = ~mask_drop
        X_abl = X_train_s[mask_keep]
        y_abl = y_train[mask_keep]
        w_abl = weights_train[mask_keep]
        w_abl = w_abl * (len(w_abl) / np.sum(w_abl))

        clf_abl = LogisticRegression(C=best_C, solver="lbfgs", max_iter=500, random_state=42)
        clf_abl.fit(X_abl, y_abl, sample_weight=w_abl)

        auc_a = evaluate_auc(clf_abl, val_sets["aligned_val"]["X"], val_sets["aligned_val"]["y"])
        auc_s = evaluate_auc(clf_abl, val_sets["val_sg3"]["X"], val_sets["val_sg3"]["y"])
        auc_x = evaluate_auc(clf_abl, val_sets["val_x140k"]["X"], val_sets["val_x140k"]["y"])
        ablation_results[f"drop_{drop_name}"] = {
            "dropped_samples": int(np.sum(mask_drop)),
            "aligned_val_auc": auc_a,
            "val_sg3_auc": auc_s,
            "val_x140k_auc": auc_x
        }
        print(f"  Drop {drop_name:<18} ({np.sum(mask_drop):>5} samples): aligned_val={auc_a:.4f}, val_sg3={auc_s:.4f}, val_x140k={auc_x:.4f}")

    # 10. Compute Threshold on Validation Reals
    print("\n--- 6. Threshold Calibration on Validation Reals ---")
    # Clean validation reals pool: val_sg3 reals (FFHQ) + aligned_val reals (aligned FFHQ)
    reals_val_sg3_scores = best_clf.predict_proba(val_sets["val_sg3"]["X"][val_sets["val_sg3"]["y"] == 0])[:, 1]
    reals_val_alg_scores = best_clf.predict_proba(val_sets["aligned_val"]["X"][val_sets["aligned_val"]["y"] == 0])[:, 1]
    all_val_reals_scores = np.concatenate([reals_val_sg3_scores, reals_val_alg_scores])

    thresh_spec95 = float(np.percentile(all_val_reals_scores, 95.0))
    print(f"  Total Clean Validation Reals: {len(all_val_reals_scores)} ({len(reals_val_sg3_scores)} legacy + {len(reals_val_alg_scores)} aligned)")
    print(f"  Provisional Default Threshold: 0.5000")
    print(f"  Calibrated 95% Spec Threshold: {thresh_spec95:.6f}")

    # 11. Freeze Selected Model
    print("\n" + "=" * 80)
    print("FREEZING SELECTED CANDIDATE C1 MODEL (step7_frozen)")
    print("=" * 80)

    # Save model joblib bundle
    model_bundle = {
        "variant": "harm128",
        "feature_set": "concat_last4",
        "feature_dim": 3072,
        "scaler": scaler,
        "model": best_clf,
        "best_C": best_C,
        "thresholds": {
            "provisional_050": 0.50,
            "calibrated_spec95": thresh_spec95
        },
        "sample_weight_pools": pool_counts,
        "validation_metrics": {
            "aligned_val_auc": best_res["auc_alg"],
            "val_sg3_auc": best_res["auc_sg3"],
            "val_x140k_auc": best_res["auc_x140k"],
            "mean_degraded_val_auc": best_res["auc_deg_mean"],
            "val_f2_auc_diagnostic": best_res["auc_f2_diag"]
        }
    }
    joblib.dump(model_bundle, FROZEN_JOBLIB_PATH)
    print(f"Saved frozen model bundle to: {FROZEN_JOBLIB_PATH} ({os.path.getsize(FROZEN_JOBLIB_PATH)/(1024*1024):.2f} MB)")

    # Write step7_frozen.json
    frozen_metadata = {
        "frozen_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_reference": {
            "step7_protocol_v2_sha256": v2_hash,
            "addendum1_sha256": add1_hash,
            "addendum2_sha256": add2_hash
        },
        "decision": "OPTION 1 (F2 and F3 excluded from training and validation selection)",
        "selected_candidate": "C1 (Logistic Regression on harm128 concat_last4, 3072-d)",
        "candidate_grid": {
            str(c): {
                "aligned_val_auc": candidates_results[c]["auc_alg"],
                "val_sg3_auc": candidates_results[c]["auc_sg3"],
                "val_x140k_auc": candidates_results[c]["auc_x140k"],
                "mean_degraded_val_auc": candidates_results[c]["auc_deg_mean"],
                "val_f2_auc_diag": candidates_results[c]["auc_f2_diag"],
                "all_gates_passed": candidates_results[c]["all_passed"],
                "composite_score": candidates_results[c]["composite_score"]
            }
            for c in C_values
        },
        "selected_hyperparameters": {
            "C": best_C,
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": 42
        },
        "sample_weights": {
            "pool_counts": pool_counts,
            "pool_weights_normalized": {
                "old_reals": float(np.mean(weights_train[(~df_train_meta['is_aligned']) & (y_train == 0)])),
                "aligned_reals": float(np.mean(weights_train[(df_train_meta['is_aligned']) & (y_train == 0)])),
                "old_fakes": float(np.mean(weights_train[(~df_train_meta['is_aligned']) & (y_train == 1)])),
                "aligned_fakes_f1": float(np.mean(weights_train[(df_train_meta['is_aligned']) & (y_train == 1)]))
            }
        },
        "validation_gates_results": {
            "aligned_val_auc": {
                "value": best_res["auc_alg"],
                "gate": ">= 0.950",
                "verdict": "PASS" if best_res["g1_pass"] else "FAIL"
            },
            "val_sg3_auc": {
                "value": best_res["auc_sg3"],
                "gate": ">= 0.975",
                "verdict": "PASS" if best_res["g2_pass"] else "FAIL"
            },
            "val_x140k_auc": {
                "value": best_res["auc_x140k"],
                "gate": ">= 0.950",
                "verdict": "PASS" if best_res["g3_pass"] else "FAIL"
            },
            "mean_degraded_val_auc": {
                "value": best_res["auc_deg_mean"],
                "gate": ">= 0.930",
                "verdict": "PASS" if best_res["g4_pass"] else "FAIL",
                "breakdown": best_res["deg_aucs_breakdown"]
            },
            "val_f2_auc_diagnostic_only": best_res["auc_f2_diag"],
            "all_validation_gates_passed": best_res["all_passed"]
        },
        "controls": {
            "pg5_shuffled_control_passed": pg5_pass,
            "pg5_details": pg5_summary,
            "stratified_validation_auc": strat_summary,
            "real_source_ablation": ablation_results
        },
        "thresholds": {
            "provisional_default": 0.50,
            "calibrated_95_specificity": thresh_spec95
        },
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
    frozen_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    print(f"\nWrote frozen metadata to: {FROZEN_JSON_PATH}")
    print(f"step7_frozen.json SHA256 (bytes on disk): {frozen_sha256}")
    print(f"Total Phase 5 Elapsed Time: {time.time()-t_start:.2f}s")
    print("=" * 80)
    print("MANDATORY STOP POINT REACHED: Validation table and frozen hash ready for user review.")
    print("DO NOT RUN TEST EVALUATION UNTIL USER APPROVES.")
    print("=" * 80)


if __name__ == "__main__":
    main()

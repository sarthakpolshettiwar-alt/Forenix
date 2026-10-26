"""
module3/sweep.py

Step 5 Sweep Runner:
Evaluates linear classifiers (StandardScaler + LogisticRegression) across variants,
feature sets, and regularization parameter C on val_sg3.
Appends results to C:\\Dataset\\trained\\sweep.csv. Resumable, skipping finished fits.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import time
import argparse
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from module3.dataset_utils import (
    load_manifest_splits,
    EmbeddingStore,
    FEATURE_SET_NAMES,
    SEED
)

TRAINED_DIR = r"C:\Dataset\trained"
SWEEP_CSV_PATH = os.path.join(TRAINED_DIR, "sweep.csv")
C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0]
VARIANTS = ["harm128", "harm", "raw"]


def init_sweep_csv(csv_path: str = SWEEP_CSV_PATH):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.isfile(csv_path):
        df_init = pd.DataFrame(columns=[
            "variant", "feature_set", "C", "train_auc", "val_sg3_auc",
            "val_sg3_bacc", "val_x140k_auc", "fit_seconds", "converged"
        ])
        df_init.to_csv(csv_path, index=False)


def get_finished_keys(csv_path: str = SWEEP_CSV_PATH) -> set:
    if not os.path.isfile(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    finished = set()
    for _, r in df.iterrows():
        # Key: (variant, feature_set, str(C))
        finished.add((str(r["variant"]), str(r["feature_set"]), str(r["C"])))
    return finished


def run_sweep_chunk(variant: str, max_fits: int = 17, csv_path: str = SWEEP_CSV_PATH):
    """Runs up to max_fits remaining combinations for the specified variant."""
    init_sweep_csv(csv_path)
    finished = get_finished_keys(csv_path)

    # Build queue of (feature_set, C) for this variant
    queue = []
    for fs in FEATURE_SET_NAMES:
        for c in C_VALUES:
            key = (variant, fs, str(c))
            if key not in finished:
                queue.append((fs, c))

    total_variant_fits = len(FEATURE_SET_NAMES) * len(C_VALUES)
    done_count = total_variant_fits - len(queue)
    print(f"Variant: {variant} | Total grid: {total_variant_fits} | Already done: {done_count} | Remaining: {len(queue)}")

    if not queue:
        print(f"Variant {variant} is already completely swept.")
        return 0

    fits_to_run = queue[:max_fits]
    print(f"Executing {len(fits_to_run)} fits in this foreground command...")

    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    val_x140k_df = splits["val_x140k"]

    y_train = train_df["label"].values.astype(int)
    y_val_sg3 = val_sg3_df["label"].values.astype(int)
    y_val_x140k = val_x140k_df["label"].values.astype(int)

    store = EmbeddingStore(variant)

    current_fs = None
    X_train_scaled = None
    X_val_sg3_scaled = None
    X_val_x140k_scaled = None

    results = []
    for fs, c in fits_to_run:
        # Load and scale features if changed
        if fs != current_fs:
            current_fs = fs
            t0_load = time.time()
            X_tr, _ = store.get_split_data(train_df, fs)
            X_vsg3, _ = store.get_split_data(val_sg3_df, fs)
            X_vx140k, _ = store.get_split_data(val_x140k_df, fs)

            # Fit scaler ONLY on train (Protocol P1)
            scaler = StandardScaler(copy=False)
            X_train_scaled = scaler.fit_transform(X_tr)
            X_val_sg3_scaled = scaler.transform(X_vsg3)
            X_val_x140k_scaled = scaler.transform(X_vx140k)

        # Fit LogisticRegression
        t0_fit = time.time()
        clf = LogisticRegression(
            C=c,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
            solver="lbfgs"
        )
        clf.fit(X_train_scaled, y_train)
        fit_sec = time.time() - t0_fit
        converged = bool(clf.n_iter_[0] < 3000)

        # Evaluate metrics
        train_prob = clf.predict_proba(X_train_scaled)[:, 1]
        val_sg3_prob = clf.predict_proba(X_val_sg3_scaled)[:, 1]
        val_sg3_pred = clf.predict(X_val_sg3_scaled)
        val_x140k_prob = clf.predict_proba(X_val_x140k_scaled)[:, 1]

        train_auc = float(roc_auc_score(y_train, train_prob))
        val_sg3_auc = float(roc_auc_score(y_val_sg3, val_sg3_prob))
        val_sg3_bacc = float(balanced_accuracy_score(y_val_sg3, val_sg3_pred))
        val_x140k_auc = float(roc_auc_score(y_val_x140k, val_x140k_prob))

        res_row = {
            "variant": variant,
            "feature_set": fs,
            "C": c,
            "train_auc": round(train_auc, 6),
            "val_sg3_auc": round(val_sg3_auc, 6),
            "val_sg3_bacc": round(val_sg3_bacc, 6),
            "val_x140k_auc": round(val_x140k_auc, 6),
            "fit_seconds": round(fit_sec, 2),
            "converged": converged
        }
        results.append(res_row)
        print(f"  [{variant}] {fs:<12} C={c:<6} | val_sg3 AUC={val_sg3_auc:.4f} bAcc={val_sg3_bacc:.4f} | val_x140k AUC={val_x140k_auc:.4f} | {fit_sec:.2f}s (iter {clf.n_iter_[0]})")

    # Append results to CSV
    df_append = pd.DataFrame(results)
    df_append.to_csv(csv_path, mode="a", header=False, index=False)

    new_total_done = done_count + len(results)
    print(f"Appended {len(results)} rows. Total completed for {variant}: {new_total_done}/{total_variant_fits} ({len(queue) - len(results)} remaining).")
    return len(results)


def run_mlp_fit(variant: str, best_feature_set: str, csv_path: str = SWEEP_CSV_PATH):
    """Runs single MLPClassifier fit on the best feature set for the variant."""
    init_sweep_csv(csv_path)
    finished = get_finished_keys(csv_path)
    key = (variant, f"{best_feature_set}_mlp", "alpha=1e-3")
    if key in finished:
        print(f"MLP fit for {variant} ({best_feature_set}) already completed.")
        return

    print(f"Running MLPClassifier on {variant} with best feature set: {best_feature_set}...")
    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    val_x140k_df = splits["val_x140k"]

    y_train = train_df["label"].values.astype(int)
    y_val_sg3 = val_sg3_df["label"].values.astype(int)
    y_val_x140k = val_x140k_df["label"].values.astype(int)

    store = EmbeddingStore(variant)
    X_tr, _ = store.get_split_data(train_df, best_feature_set)
    X_vsg3, _ = store.get_split_data(val_sg3_df, best_feature_set)
    X_vx140k, _ = store.get_split_data(val_x140k_df, best_feature_set)

    scaler = StandardScaler(copy=False)
    X_train_scaled = scaler.fit_transform(X_tr)
    X_val_sg3_scaled = scaler.transform(X_vsg3)
    X_val_x140k_scaled = scaler.transform(X_vx140k)

    t0_fit = time.time()
    mlp = MLPClassifier(
        hidden_layer_sizes=(256,),
        alpha=1e-3,
        early_stopping=True,
        random_state=SEED,
        max_iter=500
    )
    mlp.fit(X_train_scaled, y_train)
    fit_sec = time.time() - t0_fit
    converged = bool(mlp.n_iter_ < 500)

    train_prob = mlp.predict_proba(X_train_scaled)[:, 1]
    val_sg3_prob = mlp.predict_proba(X_val_sg3_scaled)[:, 1]
    val_sg3_pred = mlp.predict(X_val_sg3_scaled)
    val_x140k_prob = mlp.predict_proba(X_val_x140k_scaled)[:, 1]

    train_auc = float(roc_auc_score(y_train, train_prob))
    val_sg3_auc = float(roc_auc_score(y_val_sg3, val_sg3_prob))
    val_sg3_bacc = float(balanced_accuracy_score(y_val_sg3, val_sg3_pred))
    val_x140k_auc = float(roc_auc_score(y_val_x140k, val_x140k_prob))

    res_row = {
        "variant": variant,
        "feature_set": f"{best_feature_set}_mlp",
        "C": "alpha=1e-3",
        "train_auc": round(train_auc, 6),
        "val_sg3_auc": round(val_sg3_auc, 6),
        "val_sg3_bacc": round(val_sg3_bacc, 6),
        "val_x140k_auc": round(val_x140k_auc, 6),
        "fit_seconds": round(fit_sec, 2),
        "converged": converged
    }
    df_append = pd.DataFrame([res_row])
    df_append.to_csv(csv_path, mode="a", header=False, index=False)
    print(f"MLP fit done: val_sg3 AUC={val_sg3_auc:.4f}, bAcc={val_sg3_bacc:.4f}, val_x140k AUC={val_x140k_auc:.4f} ({fit_sec:.2f}s)")


def print_sweep_summary(csv_path: str = SWEEP_CSV_PATH):
    if not os.path.isfile(csv_path):
        print(f"Sweep CSV missing: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    print("\n" + "=" * 80)
    print("PHASE 2 SWEEP RESULTS SUMMARY")
    print("=" * 80)

    for var in VARIANTS:
        v_df = df[df["variant"] == var]
        if len(v_df) == 0:
            continue
        print(f"\n--- Top 5 Models for Variant: {var} (by val_sg3 AUC) ---")
        top5 = v_df.sort_values(by="val_sg3_auc", ascending=False).head(5)
        print(top5[["feature_set", "C", "val_sg3_auc", "val_sg3_bacc", "train_auc", "val_x140k_auc", "fit_seconds"]].to_string(index=False))

        # Layer-by-layer curve for best C
        layer_rows = v_df[v_df["feature_set"].str.startswith("layer") & ~v_df["feature_set"].str.contains("mlp")]
        if len(layer_rows) > 0:
            # Find best C overall for layers
            best_c = layer_rows.groupby("C")["val_sg3_auc"].mean().idxmax()
            c_layers = layer_rows[layer_rows["C"] == best_c].copy()
            c_layers["layer_num"] = c_layers["feature_set"].apply(lambda s: int(s.replace("layer", "")))
            c_layers = c_layers.sort_values("layer_num")
            print(f"\nLayer-by-Layer val_sg3 AUC Curve for {var} (at C={best_c}):")
            print(f"{'Layer':<8} | {'val_sg3 AUC':<12} | {'val_sg3 bAcc':<12} | {'val_x140k AUC (diag)':<20}")
            print("-" * 58)
            for _, r in c_layers.iterrows():
                print(f"Layer {r['layer_num']:<2} | {r['val_sg3_auc']:<12.4f} | {r['val_sg3_bacc']:<12.4f} | {r['val_x140k_auc']:<20.4f}")


def main():
    parser = argparse.ArgumentParser(description="Step 5 Embedding Classifier Sweep")
    parser.add_argument("--variant", type=str, choices=VARIANTS, help="Variant to sweep")
    parser.add_argument("--max-fits", type=int, default=17, help="Max fits to run in this command")
    parser.add_argument("--mlp", action="store_true", help="Run MLP on best feature set for variant")
    parser.add_argument("--best-fs", type=str, default=None, help="Best feature set for MLP")
    parser.add_argument("--summary", action="store_true", help="Print sweep summary tables")

    args = parser.parse_args()

    if args.summary:
        print_sweep_summary()
    elif args.mlp:
        if not args.variant or not args.best_fs:
            print("Error: --mlp requires --variant and --best-fs")
            sys.exit(1)
        run_mlp_fit(args.variant, args.best_fs)
    elif args.variant:
        run_sweep_chunk(args.variant, max_fits=args.max_fits)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

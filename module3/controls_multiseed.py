r"""
Phase 5 Extension: Multi-seed Shuffled-label Control.
10 shuffle seeds (1000..1009) per variant.
Fit on train with permuted labels, evaluate on val_sg3, test_indist, test_xgen.
Pass criterion: mean AUC within [0.47, 0.53] on every split.
Results appended to C:\Dataset\trained\shuffle_multiseed.csv.
"""
import os
import sys
import time
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.dataset_utils import load_manifest_splits, EmbeddingStore

OUTPUT_DIR = r"C:\Dataset\trained"
CSV_PATH = os.path.join(OUTPUT_DIR, "shuffle_multiseed.csv")
VARIANTS = ["harm128", "harm", "raw"]
SEEDS = list(range(1000, 1010))


def init_csv():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.isfile(CSV_PATH):
        df = pd.DataFrame(columns=[
            "variant", "seed", "val_sg3_auc", "test_indist_auc", "test_xgen_auc", "fit_seconds"
        ])
        df.to_csv(CSV_PATH, index=False)


def run_multiseed(target_variant=None, max_fits=10):
    init_csv()
    df_done = pd.read_csv(CSV_PATH)
    done_set = set(zip(df_done["variant"], df_done["seed"]))

    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    test_indist_df = splits["test_indist"]
    test_xgen_df = splits["test_xgen"]

    y_train_orig = train_df["label"].values.astype(int)
    y_val_sg3 = val_sg3_df["label"].values.astype(int)
    y_ti = test_indist_df["label"].values.astype(int)
    y_tx = test_xgen_df["label"].values.astype(int)

    variants_to_run = [target_variant] if target_variant else VARIANTS
    fits_done = 0

    for var in variants_to_run:
        bundle = joblib.load(os.path.join(OUTPUT_DIR, f"{var}_frozen.joblib"))
        spec = bundle["spec"]
        fs = bundle["feature_set"]
        store = EmbeddingStore(var)

        X_train, _ = store.get_split_data(train_df, fs)
        X_val, _ = store.get_split_data(val_sg3_df, fs)
        X_ti, _ = store.get_split_data(test_indist_df, fs)
        X_tx, _ = store.get_split_data(test_xgen_df, fs)

        for s in SEEDS:
            if (var, s) in done_set:
                continue

            if fits_done >= max_fits:
                print(f"Reached max fits ({max_fits}) in this batch.")
                return

            t0 = time.time()
            rng = np.random.default_rng(s)
            y_shuffled = rng.permutation(y_train_orig)

            scaler = StandardScaler(copy=False)
            X_train_s = scaler.fit_transform(X_train.copy())
            X_val_s = scaler.transform(X_val.copy())
            X_ti_s = scaler.transform(X_ti.copy())
            X_tx_s = scaler.transform(X_tx.copy())

            clf = LogisticRegression(
                C=spec["C"],
                class_weight=spec["class_weight"],
                max_iter=spec["max_iter"],
                solver=spec["solver"],
                random_state=s
            )
            clf.fit(X_train_s, y_shuffled)
            fit_time = time.time() - t0

            prob_val = clf.predict_proba(X_val_s)[:, 1]
            prob_ti = clf.predict_proba(X_ti_s)[:, 1]
            prob_tx = clf.predict_proba(X_tx_s)[:, 1]

            auc_val = float(roc_auc_score(y_val_sg3, prob_val))
            auc_ti = float(roc_auc_score(y_ti, prob_ti))
            auc_tx = float(roc_auc_score(y_tx, prob_tx))

            row = {
                "variant": var,
                "seed": s,
                "val_sg3_auc": round(auc_val, 6),
                "test_indist_auc": round(auc_ti, 6),
                "test_xgen_auc": round(auc_tx, 6),
                "fit_seconds": round(fit_time, 2)
            }
            pd.DataFrame([row]).to_csv(CSV_PATH, mode="a", header=False, index=False)
            done_set.add((var, s))
            fits_done += 1
            print(f"[{var} seed={s}] val_sg3={auc_val:.4f} | test_indist={auc_ti:.4f} | test_xgen={auc_tx:.4f} ({fit_time:.2f}s)")


def print_summary():
    if not os.path.isfile(CSV_PATH):
        print(f"Missing {CSV_PATH}")
        return
    df = pd.read_csv(CSV_PATH)
    print("\n" + "=" * 80)
    print("MULTI-SEED SHUFFLED LABEL CONTROL SUMMARY (10 Seeds: 1000..1009)")
    print("=" * 80)

    for var in VARIANTS:
        vdf = df[df["variant"] == var]
        print(f"\n--- Variant: {var} (N = {len(vdf)} runs) ---")
        if len(vdf) == 0:
            print("  No runs completed.")
            continue

        for split in ["val_sg3_auc", "test_indist_auc", "test_xgen_auc"]:
            vals = vdf[split].values
            m = np.mean(vals)
            s = np.std(vals)
            mn = np.min(vals)
            mx = np.max(vals)
            passed = (0.47 <= m <= 0.53)
            status = "PASS" if passed else "FAIL"
            print(f"  {split:<16}: Mean={m:.4f} +/- {s:.4f} | Min={mn:.4f}, Max={mx:.4f} | [{status}] (within [0.47, 0.53])")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default=None)
    parser.add_argument("--max-fits", type=int, default=10)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        print_summary()
    else:
        run_multiseed(target_variant=args.variant, max_fits=args.max_fits)
        print_summary()

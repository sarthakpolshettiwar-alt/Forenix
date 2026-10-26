r"""
Phase 3: Freeze Configurations and Train Frozen Models.
Strict protocol:
- Fit ONLY on split == 'train'.
- Save frozen_config.json and print its SHA256 BEFORE evaluating on any test split.
- Save fitted models to C:\Dataset\trained\<variant>_frozen.joblib.
"""
import os
import sys
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module3.dataset_utils import load_manifest_splits, EmbeddingStore

OUTPUT_DIR = "C:/Dataset/trained"
FROZEN_CONFIG_PATH = os.path.join(OUTPUT_DIR, "frozen_config.json")
SEED = 42

FROZEN_SPEC = {
    "harm128": {
        "feature_set": "concat_last4",
        "feature_dim": 3072,
        "model_type": "LogisticRegression",
        "C": 0.01,
        "class_weight": "balanced",
        "max_iter": 3000,
        "solver": "lbfgs",
        "random_state": SEED,
        "scaler_seed": SEED,
        "val_sg3_auc": 0.986655,
        "val_sg3_bacc": 0.940423,
    },
    "harm": {
        "feature_set": "mean12",
        "feature_dim": 768,
        "model_type": "LogisticRegression",
        "C": 0.01,
        "class_weight": "balanced",
        "max_iter": 3000,
        "solver": "lbfgs",
        "random_state": SEED,
        "scaler_seed": SEED,
        "val_sg3_auc": 0.993597,
        "val_sg3_bacc": 0.964196,
    },
    "raw": {
        "feature_set": "mean12",
        "feature_dim": 768,
        "model_type": "LogisticRegression",
        "C": 0.01,
        "class_weight": "balanced",
        "max_iter": 3000,
        "solver": "lbfgs",
        "random_state": SEED,
        "scaler_seed": SEED,
        "val_sg3_auc": 0.998091,
        "val_sg3_bacc": 0.982600,
    }
}


def create_frozen_config():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    config = {
        "protocol": "Strict anti-leakage: fit on train only, model selection on val_sg3 only",
        "primary_variant": "raw",
        "primary_variant_note": "Selected strictly by val_sg3 AUC (0.998091 vs 0.986655 for harm128); harm128 retained for anti-shortcut benchmarks, Phase 5 cross-variant transfer, and Phase 6 augmentation study",
        "variants": FROZEN_SPEC,
        "selection_rule": "Highest val_sg3 AUC; if within 0.005, pick simpler (fewer dims, then stronger regularization). Evaluated on val_sg3 only."
    }

    # Write formatted json
    with open(FROZEN_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Compute SHA-256
    with open(FROZEN_CONFIG_PATH, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    print(f"Written frozen config to: {FROZEN_CONFIG_PATH}")
    print(f"SHA-256 of frozen_config.json: {sha256}")
    return sha256


def fit_and_save_frozen_models():
    splits = load_manifest_splits()
    train_df = splits["train"]
    val_sg3_df = splits["val_sg3"]
    y_train = train_df["label"].values.astype(int)
    y_val_sg3 = val_sg3_df["label"].values.astype(int)

    for variant, spec in FROZEN_SPEC.items():
        print(f"\n--- Fitting frozen model for variant: {variant} ---")
        fs = spec["feature_set"]
        store = EmbeddingStore(variant)

        # Load train data only
        X_train, tr_ids = store.get_split_data(train_df, fs)
        assert len(X_train) == len(train_df), f"Mismatch in train rows: {len(X_train)} vs {len(train_df)}"
        assert not np.isnan(X_train).any(), "NaN found in X_train"

        # Fit scaler on train only (Protocol P1)
        scaler = StandardScaler(copy=False)
        X_train_scaled = scaler.fit_transform(X_train)

        # Fit model on train only
        clf = LogisticRegression(
            C=spec["C"],
            class_weight=spec["class_weight"],
            max_iter=spec["max_iter"],
            solver=spec["solver"],
            random_state=spec["random_state"]
        )
        clf.fit(X_train_scaled, y_train)

        # Verification on val_sg3
        X_val_sg3, _ = store.get_split_data(val_sg3_df, fs)
        X_val_scaled = scaler.transform(X_val_sg3)
        val_prob = clf.predict_proba(X_val_scaled)[:, 1]
        val_auc = roc_auc_score(y_val_sg3, val_prob)
        print(f"Verified {variant} ({fs}, C={spec['C']}): val_sg3 AUC = {val_auc:.6f} (expected: {spec['val_sg3_auc']:.6f})")

        # Save model bundle
        bundle = {
            "variant": variant,
            "feature_set": fs,
            "spec": spec,
            "scaler": scaler,
            "model": clf,
            "val_sg3_auc": float(val_auc)
        }
        model_path = os.path.join(OUTPUT_DIR, f"{variant}_frozen.joblib")
        joblib.dump(bundle, model_path)
        print(f"Saved frozen model to: {model_path} ({os.path.getsize(model_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    sha256 = create_frozen_config()
    fit_and_save_frozen_models()
    print("\nPhase 3: Freeze completed successfully.")

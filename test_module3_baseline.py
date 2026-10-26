"""
Test Module 3 Baseline: Frozen CLIP Feature Classifiers and Validation Integrity.
Validates:
1. frozen_config.json exists and matches recorded SHA-256 (e31d27f6...).
2. primary_decision.json exists, designates harm128, and matches recorded SHA-256.
3. Frozen model loads and predicts valid probabilities in [0, 1] on 8 fixed IDs.
4. Zero train-to-val/test ID leakage.
5. metrics.json exists and all AUCs lie in [0, 1].
6. Multi-seed shuffled-label control means lie within [0.47, 0.53] across all splits.
"""
import os
import sys
import json
import hashlib
import pytest
import numpy as np
import pandas as pd
import joblib

TRAINED_DIR = r"C:\Dataset\trained"
FROZEN_CONFIG_PATH = os.path.join(TRAINED_DIR, "frozen_config.json")
PRIMARY_DECISION_PATH = os.path.join(TRAINED_DIR, "primary_decision.json")
METRICS_PATH = os.path.join(TRAINED_DIR, "metrics.json")
SHUFFLE_CSV_PATH = os.path.join(TRAINED_DIR, "shuffle_multiseed.csv")
MODEL_PATH = os.path.join(TRAINED_DIR, "harm128_frozen.joblib")

EXPECTED_CONFIG_SHA256 = "e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7"
EXPECTED_DECISION_SHA256 = "9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83"

pytestmark = pytest.mark.skipif(
    not os.path.isdir(TRAINED_DIR),
    reason="Artifact directory C:\\Dataset\\trained not found. Run Module 3 Step 5 training first."
)


def test_frozen_config_hash():
    assert os.path.isfile(FROZEN_CONFIG_PATH), f"Missing {FROZEN_CONFIG_PATH}"
    with open(FROZEN_CONFIG_PATH, "rb") as f:
        actual_sha = hashlib.sha256(f.read()).hexdigest()
    assert actual_sha == EXPECTED_CONFIG_SHA256, (
        f"frozen_config.json hash mismatch! Expected {EXPECTED_CONFIG_SHA256}, got {actual_sha}"
    )


def test_primary_decision():
    assert os.path.isfile(PRIMARY_DECISION_PATH), f"Missing {PRIMARY_DECISION_PATH}"
    with open(PRIMARY_DECISION_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data.get("primary_variant") == "harm128", (
        f"Expected primary_variant harm128, got {data.get('primary_variant')}"
    )
    with open(PRIMARY_DECISION_PATH, "rb") as f:
        actual_sha = hashlib.sha256(f.read()).hexdigest()
    assert actual_sha == EXPECTED_DECISION_SHA256, (
        f"primary_decision.json hash mismatch! Expected {EXPECTED_DECISION_SHA256}, got {actual_sha}"
    )


def test_no_train_leakage():
    from module3.dataset_utils import load_manifest_splits
    splits = load_manifest_splits()
    train_ids = set(splits["train"]["id"].values.astype(str))

    for sname in ["val_sg3", "val_x140k", "test_indist", "test_xgen"]:
        s_ids = set(splits[sname]["id"].values.astype(str))
        overlap = train_ids.intersection(s_ids)
        assert len(overlap) == 0, f"Found {len(overlap)} train IDs leaking into {sname}!"


def test_frozen_model_inference():
    assert os.path.isfile(MODEL_PATH), f"Missing {MODEL_PATH}"
    bundle = joblib.load(MODEL_PATH)
    assert "model" in bundle and "scaler" in bundle
    clf = bundle["model"]
    scaler = bundle["scaler"]

    from module3.dataset_utils import load_manifest_splits, EmbeddingStore
    splits = load_manifest_splits()
    test_df = splits["test_indist"].iloc[:8]
    store = EmbeddingStore("harm128")
    X, ids = store.get_split_data(test_df, "concat_last4")
    assert len(X) == 8

    X_scaled = scaler.transform(X)
    probs = clf.predict_proba(X_scaled)[:, 1]

    assert probs.shape == (8,)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    assert not np.isnan(probs).any()


def test_metrics_json_validity():
    assert os.path.isfile(METRICS_PATH), f"Missing {METRICS_PATH}"
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)

    assert m["primary_variant"] == "harm128"
    assert m["frozen_config_sha256"] == EXPECTED_CONFIG_SHA256
    assert m["primary_decision_sha256"] == EXPECTED_DECISION_SHA256

    eval_clean = m["phase4_eval_clean_models"]
    for var in ["harm128", "harm", "raw"]:
        assert var in eval_clean
        for sname, sdata in eval_clean[var]["splits"].items():
            auc = sdata["point"]["auc"]
            assert 0.0 <= auc <= 1.0, f"Invalid AUC {auc} for {var} on {sname}"


def test_multiseed_shuffle_pass():
    assert os.path.isfile(SHUFFLE_CSV_PATH), f"Missing {SHUFFLE_CSV_PATH}"
    df = pd.read_csv(SHUFFLE_CSV_PATH)

    for var in ["harm128", "harm", "raw"]:
        vdf = df[df["variant"] == var]
        assert len(vdf) == 10, f"Expected 10 seeds for {var}, found {len(vdf)}"
        for col in ["val_sg3_auc", "test_indist_auc", "test_xgen_auc"]:
            mean_auc = vdf[col].mean()
            assert 0.47 <= mean_auc <= 0.53, (
                f"Multi-seed mean AUC out of range for {var} on {col}: {mean_auc:.4f} not in [0.47, 0.53]"
            )

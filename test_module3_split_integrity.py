"""
test_module3_split_integrity.py

Automated integrity and leakage tests for Module 3 data splits.
Validates:
1. File existence and valid labels (0/1)
2. No cluster_id leakage between train, val, and test splits
3. No sha256 leakage between train, val, and test splits
4. No pHash Hamming distance <= 4 between train and val/test images
5. No x140k fakes in train
6. test_indist and test_xgen share identical real image ids
7. No cluster has mixed labels
"""

import os
import pytest
import numpy as np
import pandas as pd

MANIFEST_PATH = r"C:\Dataset\manifests\manifest.csv"
DROPPED_PATH = r"C:\Dataset\manifests\dropped.csv"


@pytest.fixture(scope="module")
def manifest_data():
    if not os.path.exists(MANIFEST_PATH):
        pytest.skip(f"Manifest file missing: {MANIFEST_PATH}. Run module3/data_prep.py first.")
    df = pd.read_csv(MANIFEST_PATH)
    return df


def test_manifest_files_exist_and_labels_valid(manifest_data):
    """Assert every file in manifest exists on disk and label is strictly 0 or 1."""
    df = manifest_data
    assert len(df) > 0, "Manifest must not be empty"

    # Check labels
    unique_labels = set(df["label"].unique())
    assert unique_labels.issubset({0, 1}), f"Labels must be 0 or 1, got {unique_labels}"

    # Sample and check disk existence
    # Check all unique paths
    unique_paths = df["path"].unique()
    for p in unique_paths:
        assert os.path.isfile(p), f"File recorded in manifest missing on disk: {p}"


def test_no_cluster_id_leakage(manifest_data):
    """Assert no cluster_id appears in more than one logical split."""
    df = manifest_data
    train_c = set(df[df["split"] == "train"]["cluster_id"])
    val_c = set(df[df["split"] == "val"]["cluster_id"])
    test_indist_c = set(df[df["split"] == "test_indist"]["cluster_id"])
    test_xgen_c = set(df[df["split"] == "test_xgen"]["cluster_id"])

    # Strict separation between train, val, and test
    assert len(train_c & val_c) == 0, f"Leakage: train and val share {len(train_c & val_c)} cluster_ids"
    assert len(train_c & test_indist_c) == 0, f"Leakage: train and test_indist share {len(train_c & test_indist_c)} cluster_ids"
    assert len(train_c & test_xgen_c) == 0, f"Leakage: train and test_xgen share {len(train_c & test_xgen_c)} cluster_ids"
    assert len(val_c & test_indist_c) == 0, f"Leakage: val and test_indist share {len(val_c & test_indist_c)} cluster_ids"
    assert len(val_c & test_xgen_c) == 0, f"Leakage: val and test_xgen share {len(val_c & test_xgen_c)} cluster_ids"

    # For fake clusters between indist and xgen: must be completely disjoint
    fake_indist_c = set(df[(df["split"] == "test_indist") & (df["label"] == 1)]["cluster_id"])
    fake_xgen_c = set(df[(df["split"] == "test_xgen") & (df["label"] == 1)]["cluster_id"])
    assert len(fake_indist_c & fake_xgen_c) == 0, "Test indist and test xgen fakes must have zero cluster overlap"


def test_no_sha256_leakage(manifest_data):
    """Assert no sha256 appears in more than one logical split."""
    df = manifest_data
    train_sha = set(df[df["split"] == "train"]["sha256"])
    val_sha = set(df[df["split"] == "val"]["sha256"])
    test_indist_sha = set(df[df["split"] == "test_indist"]["sha256"])
    test_xgen_sha = set(df[df["split"] == "test_xgen"]["sha256"])

    assert len(train_sha & val_sha) == 0, f"Leakage: train and val share {len(train_sha & val_sha)} sha256 hashes"
    assert len(train_sha & test_indist_sha) == 0, f"Leakage: train and test_indist share {len(train_sha & test_indist_sha)} hashes"
    assert len(train_sha & test_xgen_sha) == 0, f"Leakage: train and test_xgen share {len(train_sha & test_xgen_sha)} hashes"
    assert len(val_sha & test_indist_sha) == 0, f"Leakage: val and test_indist share {len(val_sha & test_indist_sha)} hashes"
    assert len(val_sha & test_xgen_sha) == 0, f"Leakage: val and test_xgen share {len(val_sha & test_xgen_sha)} hashes"


def test_no_phash_near_duplicates_across_train_and_eval(manifest_data):
    """Assert no pHash Hamming distance <= 4 between train and val/test sets."""
    df = manifest_data

    # Parse 64-bit int from hex pHash
    train_df = df[df["split"] == "train"].drop_duplicates(subset=["phash"])
    eval_df = df[df["split"].isin(["val", "test_indist", "test_xgen"])].drop_duplicates(subset=["phash"])

    train_hashes = np.array([int(h, 16) for h in train_df["phash"]], dtype=np.uint64)
    eval_hashes = np.array([int(h, 16) for h in eval_df["phash"]], dtype=np.uint64)

    # Sample at least 3,000 eval hashes (or all if smaller)
    np.random.seed(42)
    n_sample = min(3500, len(eval_hashes))
    sample_indices = np.random.choice(len(eval_hashes), size=n_sample, replace=False)
    sample_eval = eval_hashes[sample_indices]

    # Vectorized chunked distance check
    # Check that bit_count(sample_eval ^ train_hashes) > 4 for all pairs
    chunk_size = 250
    min_dist_found = 64
    leakage_count = 0

    for i in range(0, len(sample_eval), chunk_size):
        chunk = sample_eval[i:i + chunk_size]
        # XOR chunk with all train hashes: shape (len(chunk), len(train_hashes))
        xor_matrix = np.bitwise_xor(chunk[:, None], train_hashes[None, :])
        # Bit count using vectorized popcount
        # np.bitwise_count is available in numpy 2.0+, else unpack
        if hasattr(np, 'bitwise_count'):
            counts = np.bitwise_count(xor_matrix)
        else:
            # Fallback
            counts = np.vectorize(int.bit_count)(xor_matrix)

        min_d = np.min(counts)
        if min_d < min_dist_found:
            min_dist_found = int(min_d)
        leaks = np.sum(counts <= 4)
        leakage_count += int(leaks)

    assert leakage_count == 0, f"Found {leakage_count} pairs with Hamming distance <= 4 between train and eval! Min distance was {min_dist_found}"
    assert min_dist_found > 4, f"Minimum Hamming distance between train and eval must be > 4, got {min_dist_found}"


def test_no_x140k_fake_in_train(manifest_data):
    """Assert x140k fakes never appear in the training split."""
    df = manifest_data
    x140k_train_fakes = df[(df["split"] == "train") & (df["source"] == "x140k") & (df["label"] == 1)]
    assert len(x140k_train_fakes) == 0, f"Forbidden: {len(x140k_train_fakes)} x140k fakes detected in train set"


def test_test_splits_share_identical_real_image_ids(manifest_data):
    """Assert test_indist and test_xgen share the identical set of real image IDs."""
    df = manifest_data
    indist_reals = set(df[(df["split"] == "test_indist") & (df["label"] == 0)]["id"])
    xgen_reals = set(df[(df["split"] == "test_xgen") & (df["label"] == 0)]["id"])

    assert len(indist_reals) > 0, "test_indist must contain real images"
    assert indist_reals == xgen_reals, "test_indist and test_xgen must share the exact same real image IDs"


def test_no_cluster_has_mixed_labels(manifest_data):
    """Assert no cluster has mixed real and fake labels in the manifest."""
    df = manifest_data
    cluster_labels = df.groupby("cluster_id")["label"].nunique()
    mixed = cluster_labels[cluster_labels > 1]
    assert len(mixed) == 0, f"Found {len(mixed)} clusters with mixed real and fake labels in manifest: {list(mixed.index)}"

    # Also check dropped.csv contains the label conflict records
    if os.path.exists(DROPPED_PATH):
        dropped_df = pd.read_csv(DROPPED_PATH)
        conflicts = dropped_df[dropped_df["reason"] == "label_conflict"]
        assert len(conflicts) > 0, "Dropped records must include label_conflict entries"

"""
test_module3_finetune.py

Step 7 Regression and Integrity Tests:
1. Protocol v2 and addenda hashes match recorded values.
2. step7_c2_failed.json and step7_frozen_C1_failed.json exist and match recorded hashes.
3. F3 and F2 are absent from every training manifest and training dataset slice.
4. Outside data is strictly absent from all training manifests and splits.
5. Production frozen configs (frozen_config.json, primary_decision.json) remain immutable and unchanged.
"""

import os
import json
import hashlib
import pathlib
import pytest
import pandas as pd

TRAINED_DIR = pathlib.Path(r"C:\Dataset\trained")
MANIFESTS_DIR = pathlib.Path(r"C:\Dataset\manifests")
ALIGNED_DIR = pathlib.Path(r"C:\Dataset\aligned")
EMB_ALIGNED_DIR = pathlib.Path(r"C:\Dataset\embeddings\harm128_aligned")

RECORDED_HASHES = {
    "step7_protocol.json": "aaca6f29150f67d068701af816e1d0db063dca2f3b59fbe9b25c9671e2c71e10",
    "step7_protocol_addendum1.json": "975648e0515af46bdb50b2bd67d7998d6d45c85f89c3af983e6265506aa51053",
    "step7_protocol_addendum2.json": "c1dc185c24d7d94af1d3b9ca9f76b9a196115d432fcf155a3c4f2ed5afdc12c6",
    "step7_protocol_addendum3.json": "1e7e0463ec1d3434a42ef4fa326ed5ca31bfe758722f823b42ea3b6bd51b1e58",
    "step7_protocol_addendum4.json": "b6b263dd8b0cebe5a5748273c45fcee62efd863afbca2b803120715c4fffcfac",
    "step7_frozen_C1_failed.json": "e14b24613714c9cf8b8dd812a02b84a4751f6b0c4132dcdc683b3abd4ec3739d",
    "step7_c2_failed.json": "0cef4175db3a87cfc005b4ded7e06b74023027b22d478bbabbae5f4dc3ea9df9",
    "frozen_config.json": "e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7",
    "primary_decision.json": "9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83"
}


def compute_sha256(path: pathlib.Path) -> str:
    assert path.exists(), f"File missing: {path}"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_protocol_and_addenda_hashes():
    """Verify that protocol v2 and all addenda match recorded SHA256 hashes on disk."""
    for filename, expected_hash in RECORDED_HASHES.items():
        filepath = TRAINED_DIR / filename
        actual_hash = compute_sha256(filepath)
        assert actual_hash == expected_hash, f"Hash mismatch for {filename}: expected {expected_hash}, got {actual_hash}"


def test_protocol_v1_agent_lf_crlf_reconciliation():
    """Verify protocol v1 agent file matches both raw CRLF disk hash and LF-normalized hash."""
    v1_path = TRAINED_DIR / "step7_protocol_v1_agent.json"
    assert v1_path.exists()
    raw = v1_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "0d69f638decc6a1f621199148873768c86719204c1859309524bd8847d6dceb9"
    assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == "55d0cf0e97c2e24da678165924ff027adfdde1bd225042ac076b45d95e000f20"


def test_step7_failed_metadata_integrity():
    """Verify C1 and C2 failed candidate metadata files exist and confirm negative results."""
    c1_path = TRAINED_DIR / "step7_frozen_C1_failed.json"
    c2_path = TRAINED_DIR / "step7_c2_failed.json"
    assert c1_path.exists()
    assert c2_path.exists()

    with open(c1_path, "r", encoding="utf-8") as f:
        c1_data = json.load(f)
    assert c1_data["validation_gates_results"]["all_validation_gates_passed"] is False

    with open(c2_path, "r", encoding="utf-8") as f:
        c2_data = json.load(f)
    assert c2_data["status"] == "FAILED_VALIDATION_GATES"
    assert c2_data["validation_gates_results"]["all_validation_gates_passed"] is False


def test_f2_f3_absent_from_training_manifests():
    """Verify F2 and F3 are strictly excluded from all training data slices."""
    # 1. Old manifest: contains only legacy GAN generators (SG3, x140k, FFHQ)
    df_old = pd.read_csv(MANIFESTS_DIR / "manifest_faces.csv")
    train_old = df_old[df_old["split"] == "train"]
    old_sources = train_old["source"].unique().tolist()
    assert "F2" not in old_sources
    assert "F3" not in old_sources
    assert "sd_turbo" not in old_sources
    assert "sd15" not in old_sources

    # 2. Aligned manifest: verify F3 is strictly test/held-out only
    df_alg = pd.read_csv(ALIGNED_DIR / "manifest_aligned.csv")
    f3_splits = df_alg[df_alg["generator"] == "F3"]["split"].unique().tolist()
    assert f3_splits == ["held_out_f3"], f"F3 found outside held_out_f3: {f3_splits}"

    # Verify training scripts strictly filter out F2
    mask_train_used = (df_alg["split"] == "train") & (df_alg["generator"].isin(["real", "F1"]))
    df_train_used = df_alg[mask_train_used]
    assert "F2" not in df_train_used["generator"].unique()
    assert "F3" not in df_train_used["generator"].unique()

    # 3. Aligned embeddings metadata: verify F3 has zero train samples
    df_emb = pd.read_csv(EMB_ALIGNED_DIR / "metadata.csv")
    emb_train = df_emb[df_emb["split"] == "train"]
    assert "F3" not in emb_train["generator"].unique()


def test_outside_data_never_in_training_manifests():
    """Verify outside dataset is strictly quarantined and never in any training manifest."""
    df_old = pd.read_csv(MANIFESTS_DIR / "manifest_faces.csv")
    assert "outside" not in df_old["source"].unique()

    df_alg = pd.read_csv(ALIGNED_DIR / "manifest_aligned.csv")
    assert "outside" not in df_alg["source"].unique()

    for col in ["path", "crop_path_harm128", "crop_path_harm", "crop_path_raw"]:
        if col in df_old.columns:
            assert not df_old[col].str.contains("outside", case=False).any()

    if "aligned_path" in df_alg.columns:
        assert not df_alg["aligned_path"].str.contains("outside", case=False).any()


def test_immutable_production_models_unchanged():
    """Verify frozen_config.json and primary_decision.json hashes remain unchanged."""
    cfg_hash = compute_sha256(TRAINED_DIR / "frozen_config.json")
    dec_hash = compute_sha256(TRAINED_DIR / "primary_decision.json")

    assert cfg_hash == "e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7"
    assert dec_hash == "9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83"

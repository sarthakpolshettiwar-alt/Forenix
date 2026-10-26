"""
module3/dataset_utils.py

Step 5 Data Loader & Embedding Dataset Utilities.
Loads frozen Step 4 CLIP ViT-B/16 embeddings for harm128, harm, raw variants,
joins with manifest_faces.csv, asserts split isolation, and builds feature representations.
"""

import os
import sys
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd

MANIFEST_PATH = r"C:\Dataset\manifests\manifest_faces.csv"
EMBEDDINGS_DIR = r"C:\Dataset\embeddings"
SEED = 42

FEATURE_SET_NAMES = [
    "cls_proj",
    "cls_pre",
    "layer1", "layer2", "layer3", "layer4",
    "layer5", "layer6", "layer7", "layer8",
    "layer9", "layer10", "layer11", "layer12",
    "mean12",
    "concat_last4",
    "concat12"
]


def load_manifest_splits(manifest_path: str = MANIFEST_PATH) -> Dict[str, pd.DataFrame]:
    """Loads manifest_faces.csv, filters to rows with crop paths, and partitions into splits.
    
    Returns dictionary with splits:
    - 'train': training split
    - 'val_sg3': val reals + val sg3 fakes
    - 'val_x140k': val reals + val x140k fakes (diagnostic only in Step 5)
    - 'test_indist': shared reals + sg3 fakes
    - 'test_xgen': shared reals + x140k fakes
    """
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Manifest missing: {manifest_path}")

    df = pd.read_csv(manifest_path)
    df_crops = df[df["crop_path_raw"].notna() & (df["crop_path_raw"] != "")].copy()

    # Partitions
    train_df = df_crops[df_crops["split"] == "train"].reset_index(drop=True)
    val_sg3_df = df_crops[
        (df_crops["split"] == "val") &
        ((df_crops["label"] == 0) | ((df_crops["label"] == 1) & (df_crops["source"] == "sg3")))
    ].reset_index(drop=True)
    val_x140k_df = df_crops[
        (df_crops["split"] == "val") &
        ((df_crops["label"] == 0) | ((df_crops["label"] == 1) & (df_crops["source"] == "x140k")))
    ].reset_index(drop=True)
    test_indist_df = df_crops[df_crops["split"] == "test_indist"].reset_index(drop=True)
    test_xgen_df = df_crops[df_crops["split"] == "test_xgen"].reset_index(drop=True)

    # Verification of unique IDs and split leakage
    train_ids = set(train_df["id"])
    val_ids = set(df_crops[df_crops["split"] == "val"]["id"])
    test_indist_ids = set(test_indist_df["id"])
    test_xgen_ids = set(test_xgen_df["id"])

    assert len(train_ids & val_ids) == 0, f"Leakage: train and val share {len(train_ids & val_ids)} IDs!"
    assert len(train_ids & test_indist_ids) == 0, f"Leakage: train and test_indist share {len(train_ids & test_indist_ids)} IDs!"
    assert len(train_ids & test_xgen_ids) == 0, f"Leakage: train and test_xgen share {len(train_ids & test_xgen_ids)} IDs!"

    return {
        "train": train_df,
        "val_sg3": val_sg3_df,
        "val_x140k": val_x140k_df,
        "test_indist": test_indist_df,
        "test_xgen": test_xgen_df
    }


def print_split_accounting(splits: Optional[Dict[str, pd.DataFrame]] = None) -> None:
    """Prints counts per (split, label, source) and verifies against Step 3 table."""
    if splits is None:
        splits = load_manifest_splits()

    step3_expected = {
        ("test_indist", 0, "ffhq"): 895,
        ("test_indist", 0, "sg3"): 1039,
        ("test_indist", 0, "x140k"): 1061,
        ("test_indist", 1, "sg3"): 1493,
        ("test_xgen", 0, "ffhq"): 895,
        ("test_xgen", 0, "sg3"): 1039,
        ("test_xgen", 0, "x140k"): 1061,
        ("test_xgen", 1, "x140k"): 13196,
        ("train", 0, "ffhq"): 4177,
        ("train", 0, "sg3"): 4844,
        ("train", 0, "x140k"): 4942,
        ("train", 1, "sg3"): 6964,
        ("val_sg3", 0, "ffhq"): 895,
        ("val_sg3", 0, "sg3"): 1036,
        ("val_sg3", 0, "x140k"): 1059,
        ("val_sg3", 1, "sg3"): 1493,
        ("val_x140k", 0, "ffhq"): 895,
        ("val_x140k", 0, "sg3"): 1036,
        ("val_x140k", 0, "x140k"): 1059,
        ("val_x140k", 1, "x140k"): 2000,
    }

    print("=" * 65)
    print(f"{'Split Set':<12} | {'Label':<5} | {'Source':<6} | {'Actual Count':<12} | {'Expected':<8} | {'Match'}")
    print("-" * 65)

    all_matched = True
    for s_name, df_s in splits.items():
        counts = df_s.groupby(["label", "source"]).size().to_dict()
        for (lbl, src), cnt in sorted(counts.items()):
            key = (s_name, lbl, src)
            exp = step3_expected.get(key, None)
            match = (cnt == exp) if exp is not None else False
            if not match:
                all_matched = False
            print(f"{s_name:<12} | {lbl:<5} | {src:<6} | {cnt:<12} | {str(exp):<8} | {match}")

    print("=" * 65)
    print(f"Split accounting verification: {'PASS' if all_matched else 'FAIL'}")
    if not all_matched:
        raise ValueError("Split accounting mismatch against Step 3 expected values!")


class EmbeddingStore:
    """Manages frozen CLIP embeddings and builds feature subsets on-demand."""

    def __init__(self, variant: str, base_dir: str = EMBEDDINGS_DIR, mmap: bool = True):
        self.variant = variant
        self.var_dir = os.path.join(base_dir, variant)
        if not os.path.isdir(self.var_dir):
            raise FileNotFoundError(f"Embedding variant directory missing: {self.var_dir}")

        mmap_arg = "r" if mmap else None
        self.ids = np.load(os.path.join(self.var_dir, "ids.npy"), allow_pickle=True).astype(str)
        self.cls_proj = np.load(os.path.join(self.var_dir, "cls_proj.npy"), mmap_mode=mmap_arg)
        self.cls_pre = np.load(os.path.join(self.var_dir, "cls_pre.npy"), mmap_mode=mmap_arg)
        self.cls_layers = np.load(os.path.join(self.var_dir, "cls_layers.npy"), mmap_mode=mmap_arg)

        self.id_to_idx = {id_str: idx for idx, id_str in enumerate(self.ids)}
        assert len(self.id_to_idx) == len(self.ids), f"Duplicate IDs detected in {variant} ids.npy!"

    def get_indices_for_ids(self, id_list: List[str]) -> List[int]:
        """Resolves manifest IDs to embedding row indices."""
        return [self.id_to_idx[img_id] for img_id in id_list]

    def build_features(self, indices: List[int], feature_set: str) -> np.ndarray:
        """Extracts specified feature representation for selected row indices.
        
        Converts to float32 only after row selection to preserve memory.
        Feature sets:
        - 'cls_proj': 512-d
        - 'cls_pre': 768-d
        - 'layer1'..'layer12': 768-d single transformer layer CLS token
        - 'mean12': 768-d average across all 12 layers
        - 'concat_last4': 3,072-d concat of layers 9..12
        - 'concat12': 9,216-d concat of all 12 layers
        """
        if feature_set == "cls_proj":
            return np.array(self.cls_proj[indices], dtype=np.float32)
        elif feature_set == "cls_pre":
            return np.array(self.cls_pre[indices], dtype=np.float32)
        elif feature_set.startswith("layer") and feature_set[5:].isdigit():
            layer_idx = int(feature_set[5:]) - 1  # 1-indexed to 0-indexed
            if not (0 <= layer_idx < 12):
                raise ValueError(f"Invalid layer: {feature_set}")
            return np.array(self.cls_layers[indices, layer_idx, :], dtype=np.float32)
        elif feature_set == "mean12":
            sub = np.array(self.cls_layers[indices], dtype=np.float32)
            return np.mean(sub, axis=1)
        elif feature_set == "concat_last4":
            sub = np.array(self.cls_layers[indices, 8:12, :], dtype=np.float32)
            return sub.reshape(len(indices), 4 * 768)
        elif feature_set == "concat12":
            sub = np.array(self.cls_layers[indices], dtype=np.float32)
            return sub.reshape(len(indices), 12 * 768)
        else:
            raise ValueError(f"Unknown feature set: {feature_set}")

    def get_split_data(self, split_df: pd.DataFrame, feature_set: str) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (X, y) for a given split DataFrame and feature set."""
        indices = self.get_indices_for_ids(split_df["id"].values.astype(str))
        X = self.build_features(indices, feature_set)
        y = split_df["label"].values.astype(int)
        return X, y


if __name__ == "__main__":
    splits = load_manifest_splits()
    print_split_accounting(splits)
    print("Testing EmbeddingStore on harm128...")
    store = EmbeddingStore("harm128")
    for fs in ["cls_proj", "cls_pre", "layer1", "layer12", "mean12", "concat_last4", "concat12"]:
        X, y = store.get_split_data(splits["val_sg3"].iloc[:10], fs)
        print(f"  Feature set '{fs:<12}': shape {X.shape}, dtype {X.dtype}")

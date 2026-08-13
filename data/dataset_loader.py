"""
data/dataset_loader.py
──────────────────────
Loads the GBU benchmark .mat files for zero-shot image classification.

Reference: Xian et al., "Zero-Shot Learning — A Comprehensive Evaluation of
           the Good, the Bad and the Ugly." CVPR 2018 / TPAMI 2019.

Supports: AWA2, CUB, SUN
Split types: PS (Proposed Split) — recommended; SS (Standard Split)

Data structure returned
───────────────────────
GBUDataset contains:
  features       : np.ndarray  (N, 2048)  — ResNet-101 L2-normalised features
  labels         : np.ndarray  (N,)       — 1-indexed class labels
  class_names    : List[str]              — indexed by (label - 1)
  attributes     : np.ndarray  (K, A)    — class attribute matrix
  seen_classes   : np.ndarray  (S,)      — 1-indexed seen class IDs
  unseen_classes : np.ndarray  (U,)      — 1-indexed unseen class IDs
  splits         : dict                  — loc indices for train/val/test
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio

logger = logging.getLogger(__name__)

# ── Dataset metadata ──────────────────────────────────────────────────────────
DATASET_INFO = {
    "AWA2": {
        "n_classes": 50,
        "n_attributes": 85,
        "seen_classes": 40,
        "unseen_classes": 10,
        "feature_dim": 2048,
    },
    "CUB": {
        "n_classes": 200,
        "n_attributes": 312,
        "seen_classes": 150,
        "unseen_classes": 50,
        "feature_dim": 2048,
    },
    "SUN": {
        "n_classes": 717,
        "n_attributes": 102,
        "seen_classes": 645,
        "unseen_classes": 72,
        "feature_dim": 2048,
    },
}

# ── Class name files (bundled with GBU data) ──────────────────────────────────
CLASS_NAME_FILES = {
    "AWA2": "allclasses.txt",
    "CUB":  "allclasses.txt",
    "SUN":  "allclasses.txt",
}


@dataclass
class DataSplit:
    """Indices and features for a single train/val/test split."""
    features: np.ndarray    # (N, D)
    labels: np.ndarray      # (N,) — 1-indexed
    class_ids: np.ndarray   # unique class IDs in this split


@dataclass
class GBUDataset:
    """
    Fully loaded GBU benchmark dataset.

    Attributes
    ----------
    name : str
        Dataset name (AWA2, CUB, SUN).
    features : np.ndarray
        All image features (N × 2048), L2-normalized.
    labels : np.ndarray
        1-indexed class labels (N,).
    class_names : List[str]
        Class name for each class ID (0-indexed, so class_names[label-1]).
    attributes : np.ndarray
        Class-level attribute matrix (K × A), L2-normalized.
    seen_classes : np.ndarray
        1-indexed IDs of seen (training) classes.
    unseen_classes : np.ndarray
        1-indexed IDs of unseen (test) classes.
    splits : dict
        Raw location indices from att_splits.mat.
    train : DataSplit
        Seen-class training features (trainval split for final evaluation).
    test_seen : DataSplit
        Seen-class test features (for GZSL evaluation).
    test_unseen : DataSplit
        Unseen-class test features (for CZSL & GZSL evaluation).
    """

    name: str
    features: np.ndarray
    labels: np.ndarray
    class_names: List[str]
    attributes: np.ndarray
    seen_classes: np.ndarray
    unseen_classes: np.ndarray
    splits: Dict
    train: DataSplit
    test_seen: DataSplit
    test_unseen: DataSplit

    # ── Convenience properties ────────────────────────────────────────────────
    @property
    def n_seen(self) -> int:
        return len(self.seen_classes)

    @property
    def n_unseen(self) -> int:
        return len(self.unseen_classes)

    @property
    def n_attributes(self) -> int:
        return self.attributes.shape[1]

    @property
    def feature_dim(self) -> int:
        return self.features.shape[1]

    def get_class_name(self, label: int) -> str:
        """Return class name for a 1-indexed label."""
        return self.class_names[label - 1]

    def seen_attribute_matrix(self) -> np.ndarray:
        """Attribute vectors for seen classes only. Shape: (S, A)."""
        return self.attributes[self.seen_classes - 1]

    def unseen_attribute_matrix(self) -> np.ndarray:
        """Attribute vectors for unseen classes only. Shape: (U, A)."""
        return self.attributes[self.unseen_classes - 1]

    def all_attribute_matrix(self) -> np.ndarray:
        """Attribute vectors for ALL classes. Shape: (K, A)."""
        return self.attributes

    def summary(self) -> str:
        lines = [
            f"Dataset      : {self.name}",
            f"Total images : {len(self.features):,}",
            f"Total classes: {len(self.class_names)}",
            f"  Seen       : {self.n_seen}",
            f"  Unseen     : {self.n_unseen}",
            f"Feature dim  : {self.feature_dim}",
            f"Attributes   : {self.n_attributes}",
            f"Train samples: {len(self.train.features):,}",
            f"Test seen    : {len(self.test_seen.features):,}",
            f"Test unseen  : {len(self.test_unseen.features):,}",
        ]
        return "\n".join(lines)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _l2_normalize(x: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (norm + eps)


def _load_class_names(dataset_dir: Path, dataset: str) -> List[str]:
    """Load class names from allclasses.txt."""
    fname = CLASS_NAME_FILES.get(dataset, "allclasses.txt")
    fpath = dataset_dir / fname

    if fpath.exists():
        with open(fpath, "r") as f:
            names = [line.strip().replace("+", " ") for line in f if line.strip()]
        return names

    # Fallback: generate generic names
    info = DATASET_INFO.get(dataset, {})
    n = info.get("n_classes", 100)
    logger.warning("allclasses.txt not found; using generic class names.")
    return [f"class_{i+1}" for i in range(n)]


def _make_split(
    features: np.ndarray,
    labels: np.ndarray,
    loc_indices: np.ndarray,
) -> DataSplit:
    """
    Slice features and labels using GBU location indices.

    GBU stores 1-based indices, so we subtract 1 for numpy indexing.
    """
    idx = loc_indices.flatten().astype(int) - 1  # 1-based → 0-based
    feat = features[idx]
    lbl  = labels[idx].flatten().astype(int)
    classes = np.unique(lbl)
    return DataSplit(features=feat, labels=lbl, class_ids=classes)


# ── Main loader ───────────────────────────────────────────────────────────────

def load_dataset(
    dataset: str = "AWA2",
    data_dir: str = "data/raw",
    split: str = "PS",
    normalize_features: bool = True,
    normalize_attributes: bool = True,
) -> GBUDataset:
    """
    Load a GBU benchmark dataset from its .mat files.

    Parameters
    ----------
    dataset : str
        'AWA2', 'CUB', or 'SUN'.
    data_dir : str
        Root directory containing the dataset subfolder.
    split : str
        'PS' (Proposed Split) or 'SS' (Standard Split).
    normalize_features : bool
        L2-normalize image features (recommended).
    normalize_attributes : bool
        L2-normalize class attribute vectors (recommended).

    Returns
    -------
    GBUDataset
    """
    dataset_dir = Path(data_dir) / dataset

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir.resolve()}\n"
            f"Run: python -m data.download_data --dataset {dataset}"
        )

    res_path  = dataset_dir / "res101.mat"
    att_path  = dataset_dir / "att_splits.mat"

    for p in [res_path, att_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Required file missing: {p}\n"
                f"Re-run: python -m data.download_data --dataset {dataset}"
            )

    logger.info(f"Loading {dataset} from {dataset_dir} …")

    # ── Load feature file ─────────────────────────────────────────────────────
    res = sio.loadmat(str(res_path))
    features = res["features"].T.astype(np.float32)   # (N, 2048)
    labels   = res["labels"].flatten().astype(int)    # (N,) 1-indexed

    if normalize_features:
        features = _l2_normalize(features)

    # ── Load attribute / split file ───────────────────────────────────────────
    att = sio.loadmat(str(att_path))

    attributes = att["att"].T.astype(np.float32)   # (K, A)  — transposed from (A, K)
    if normalize_attributes:
        attributes = _l2_normalize(attributes)

    # ── Seen / Unseen class IDs ───────────────────────────────────────────────
    seen_classes   = att["trainval_loc"].flatten().astype(int)   # actually class IDs
    unseen_classes = att["test_unseen_loc"].flatten().astype(int)

    # GBU stores "allclasses_loc" which maps position → class label
    # For PS: seen = trainval, unseen = test_unseen
    if split == "PS":
        train_loc        = att["trainval_loc"].flatten().astype(int)
        test_seen_loc    = att["test_seen_loc"].flatten().astype(int)
        test_unseen_loc  = att["test_unseen_loc"].flatten().astype(int)
    else:  # SS
        train_loc        = att.get("train_loc",
                                   att["trainval_loc"]).flatten().astype(int)
        test_seen_loc    = att.get("test_seen_loc",
                                   att["test_seen_loc"]).flatten().astype(int)
        test_unseen_loc  = att["test_unseen_loc"].flatten().astype(int)

    # Derive seen/unseen class IDs from the split locations
    seen_class_ids   = np.unique(labels[train_loc - 1])
    unseen_class_ids = np.unique(labels[test_unseen_loc - 1])

    # ── Build splits ──────────────────────────────────────────────────────────
    train_split        = _make_split(features, labels, train_loc)
    test_seen_split    = _make_split(features, labels, test_seen_loc)
    test_unseen_split  = _make_split(features, labels, test_unseen_loc)

    # ── Class names ───────────────────────────────────────────────────────────
    class_names = _load_class_names(dataset_dir, dataset)

    dataset_obj = GBUDataset(
        name=dataset,
        features=features,
        labels=labels,
        class_names=class_names,
        attributes=attributes,
        seen_classes=seen_class_ids,
        unseen_classes=unseen_class_ids,
        splits={
            "train_loc": train_loc,
            "test_seen_loc": test_seen_loc,
            "test_unseen_loc": test_unseen_loc,
        },
        train=train_split,
        test_seen=test_seen_split,
        test_unseen=test_unseen_split,
    )

    logger.info(f"Loaded dataset:\n{dataset_obj.summary()}")
    return dataset_obj

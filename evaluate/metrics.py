"""
evaluate/metrics.py
───────────────────
ZSL evaluation metrics following the GBU benchmark protocol.

Standard metrics
────────────────
• CZSL   — Conventional ZSL: test accuracy on unseen classes only.
• GZSL   — Generalised ZSL: test on seen + unseen classes simultaneously.
              U = acc on unseen classes (within the joint test set)
              S = acc on seen   classes (within the joint test set)
              H = harmonic mean of U and S  =  2·U·S / (U + S)

The harmonic mean H is the primary metric in modern ZSL papers because
it penalises models that are biased toward seen classes.

References
──────────
Xian et al., CVPR 2018: "Zero-Shot Learning — A Comprehensive Evaluation."
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── Core metric functions ─────────────────────────────────────────────────────

def top1_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Overall top-1 accuracy."""
    return float(np.mean(y_true == y_pred))


def per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: Optional[np.ndarray] = None,
) -> Dict[int, float]:
    """
    Per-class top-1 accuracy.

    Parameters
    ----------
    y_true, y_pred : 1-indexed class labels
    class_ids : optional subset of class IDs to compute for

    Returns
    -------
    dict  class_id → accuracy
    """
    if class_ids is None:
        class_ids = np.unique(y_true)

    result = {}
    for cid in class_ids:
        mask = y_true == cid
        if mask.sum() == 0:
            result[int(cid)] = 0.0
        else:
            result[int(cid)] = float(np.mean(y_pred[mask] == cid))
    return result


def mean_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: Optional[np.ndarray] = None,
) -> float:
    """
    Mean per-class accuracy (MCA) — the standard ZSL metric.

    Each class contributes equally regardless of sample count.
    This matches the GBU evaluation protocol.
    """
    pca = per_class_accuracy(y_true, y_pred, class_ids)
    if not pca:
        return 0.0
    return float(np.mean(list(pca.values())))


def harmonic_mean(u: float, s: float) -> float:
    """H = 2*U*S / (U + S), safe for zeros."""
    if u + s < 1e-9:
        return 0.0
    return 2 * u * s / (u + s)


def confusion_matrix_data(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: np.ndarray,
) -> np.ndarray:
    """
    Build a normalised confusion matrix for the given class IDs.

    Returns
    -------
    np.ndarray  (C, C)  — row-normalised (true class in rows)
    """
    n = len(class_ids)
    id_to_idx = {int(c): i for i, c in enumerate(class_ids)}
    mat = np.zeros((n, n), dtype=np.float32)

    for t, p in zip(y_true, y_pred):
        ti = id_to_idx.get(int(t), -1)
        pi = id_to_idx.get(int(p), -1)
        if ti >= 0 and pi >= 0:
            mat[ti, pi] += 1

    # Row-normalise
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return mat / row_sums


# ── Result containers ─────────────────────────────────────────────────────────

@dataclass
class CZSLResult:
    """Conventional ZSL result (test on unseen classes only)."""
    accuracy: float         # mean per-class accuracy on unseen classes
    per_class: Dict[int, float] = field(default_factory=dict)
    y_true: np.ndarray = field(default_factory=lambda: np.array([]))
    y_pred: np.ndarray = field(default_factory=lambda: np.array([]))

    def __str__(self):
        return f"CZSL Acc(T1) = {self.accuracy*100:.2f}%"


@dataclass
class GZSLResult:
    """Generalised ZSL result (test on seen + unseen classes)."""
    U: float           # mean per-class acc on unseen classes
    S: float           # mean per-class acc on seen classes
    H: float           # harmonic mean
    per_class_unseen: Dict[int, float] = field(default_factory=dict)
    per_class_seen: Dict[int, float]   = field(default_factory=dict)
    y_true: np.ndarray = field(default_factory=lambda: np.array([]))
    y_pred: np.ndarray = field(default_factory=lambda: np.array([]))

    def __str__(self):
        return (
            f"GZSL U={self.U*100:.2f}% | S={self.S*100:.2f}% | H={self.H*100:.2f}%"
        )


@dataclass
class ZSLResults:
    """Combined CZSL + GZSL results for one model."""
    model_name: str
    dataset: str
    czsl: Optional[CZSLResult] = None
    gzsl: Optional[GZSLResult] = None

    def summary_row(self) -> dict:
        """Return a dict row suitable for a results table."""
        row = {"Model": self.model_name, "Dataset": self.dataset}
        if self.czsl:
            row["CZSL T1 (U%)"] = f"{self.czsl.accuracy*100:.2f}"
        if self.gzsl:
            row["GZSL U%"] = f"{self.gzsl.U*100:.2f}"
            row["GZSL S%"] = f"{self.gzsl.S*100:.2f}"
            row["GZSL H%"] = f"{self.gzsl.H*100:.2f}"
        return row


# ── Main evaluation functions ─────────────────────────────────────────────────

def evaluate_czsl(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unseen_class_ids: np.ndarray,
) -> CZSLResult:
    """
    Evaluate CZSL: both y_true and y_pred are restricted to unseen classes.
    """
    pca = per_class_accuracy(y_true, y_pred, unseen_class_ids)
    acc = float(np.mean(list(pca.values()))) if pca else 0.0
    return CZSLResult(accuracy=acc, per_class=pca, y_true=y_true, y_pred=y_pred)


def evaluate_gzsl(
    y_true_unseen: np.ndarray,
    y_pred_unseen: np.ndarray,
    y_true_seen: np.ndarray,
    y_pred_seen: np.ndarray,
    unseen_class_ids: np.ndarray,
    seen_class_ids: np.ndarray,
) -> GZSLResult:
    """
    Evaluate GZSL: predictions on seen and unseen test sets.

    Unseen predictions are over ALL classes (seen + unseen).
    Seen predictions are over ALL classes (seen + unseen).
    """
    pca_u = per_class_accuracy(y_true_unseen, y_pred_unseen, unseen_class_ids)
    pca_s = per_class_accuracy(y_true_seen,   y_pred_seen,   seen_class_ids)

    U = float(np.mean(list(pca_u.values()))) if pca_u else 0.0
    S = float(np.mean(list(pca_s.values()))) if pca_s else 0.0
    H = harmonic_mean(U, S)

    y_true = np.concatenate([y_true_unseen, y_true_seen])
    y_pred = np.concatenate([y_pred_unseen, y_pred_seen])

    return GZSLResult(
        U=U, S=S, H=H,
        per_class_unseen=pca_u,
        per_class_seen=pca_s,
        y_true=y_true,
        y_pred=y_pred,
    )

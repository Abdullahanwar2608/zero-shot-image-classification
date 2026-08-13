"""
models/baseline_dap.py
──────────────────────
Direct Attribute Prediction (DAP) — Lampert et al., CVPR 2009 / TPAMI 2014.

How it works
────────────
1. For each attribute a_j (j = 1…A), train a binary logistic-regression
   classifier f_j(x) on seen-class images.  The training labels are the
   continuous (or binary) attribute values of each image's ground-truth class.

2. At test time, for an image x the model estimates the posterior
       p(c | x)  ∝  ∏_j  p(a_j^c | f_j(x))
   where a_j^c is the attribute value of class c.  Classification is by
   argmax over candidate (unseen) classes.

For ZSL:
  - CZSL: argmax over unseen classes only.
  - GZSL: argmax over all (seen + unseen) classes.
"""

import logging
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

logger = logging.getLogger(__name__)


class DAPClassifier:
    """
    Direct Attribute Prediction (DAP) baseline for zero-shot classification.

    Parameters
    ----------
    regularization : float
        L2 regularisation strength (C = 1/regularization in sklearn).
    max_iter : int
        Maximum iterations for logistic regression optimiser.
    """

    def __init__(self, regularization: float = 0.1, max_iter: int = 500):
        self.C = 1.0 / max(regularization, 1e-6)
        self.max_iter = max_iter
        self.attribute_classifiers = []   # List[LogisticRegression]
        self.scaler = MinMaxScaler()
        self._is_fitted = False

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,        # (N_train, D) — seen-class image features
        y_train: np.ndarray,        # (N_train,)   — 1-indexed class labels
        class_attributes: np.ndarray,  # (K, A)    — attribute matrix for ALL classes
    ) -> "DAPClassifier":
        """
        Fit one logistic-regression classifier per attribute.

        Parameters
        ----------
        X_train : np.ndarray  (N, D)
            Image features of seen-class training examples.
        y_train : np.ndarray  (N,)
            1-indexed class labels.
        class_attributes : np.ndarray  (K, A)
            Per-class attribute values; row index = label - 1.
        """
        n_attributes = class_attributes.shape[1]
        logger.info(f"DAP: fitting {n_attributes} attribute classifiers on {len(X_train):,} samples…")

        # Map image labels → attribute labels for each attribute
        # attr_label[i, j] = attribute j value of class y_train[i]
        attr_labels = class_attributes[y_train - 1]   # (N, A)  0-indexed classes

        # Scale attributes to [0, 1] for logistic regression
        attr_labels_scaled = self.scaler.fit_transform(attr_labels)

        self.attribute_classifiers = []
        for j in tqdm(range(n_attributes), desc="DAP training", unit="attr"):
            col = attr_labels_scaled[:, j]
            # Binarise at median to create a balanced binary classification problem
            threshold = np.median(col)
            binary_col = (col > threshold).astype(int)

            clf = LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                solver="lbfgs",
                n_jobs=-1,
            )
            # Handle degenerate case (all same label)
            if len(np.unique(binary_col)) < 2:
                logger.debug(f"Attribute {j}: only one class — using dummy classifier.")
                binary_col[0] = 1 - binary_col[0]   # flip one sample

            clf.fit(X_train, binary_col)
            self.attribute_classifiers.append(clf)

        self._is_fitted = True
        self.class_attributes = class_attributes
        logger.info("DAP: training complete.")
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def _attribute_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Compute attribute probabilities for each test image.

        Returns
        -------
        np.ndarray  (N, A)
            P(a_j = 1 | x) for each image and attribute.
        """
        probs = np.zeros((len(X), len(self.attribute_classifiers)))
        for j, clf in enumerate(self.attribute_classifiers):
            probs[:, j] = clf.predict_proba(X)[:, 1]
        return probs   # (N, A)

    def predict(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Predict class labels for test images.

        Parameters
        ----------
        X : np.ndarray  (N, D)
        candidate_class_ids : np.ndarray  (C,)
            1-indexed class IDs to consider for prediction.

        Returns
        -------
        np.ndarray  (N,)   predicted 1-indexed class IDs
        """
        assert self._is_fitted, "Call fit() before predict()."

        # (N, A) — estimated attribute probabilities
        attr_probs = self._attribute_scores(X)

        # (C, A) — attribute vectors of candidate classes
        cand_attrs = self.class_attributes[candidate_class_ids - 1]   # (C, A)
        # Scale to [0, 1] (same as training)
        cand_attrs_scaled = self.scaler.transform(cand_attrs)

        # Binarise class attributes at 0.5 after scaling
        cand_attrs_bin = (cand_attrs_scaled > 0.5).astype(np.float32)  # (C, A)

        # Compatibility: log P(c | x) = Σ_j [ a_j^c * log P(a_j=1|x) + (1-a_j^c) * log P(a_j=0|x) ]
        eps = 1e-9
        log_pos = np.log(attr_probs + eps)        # (N, A)
        log_neg = np.log(1 - attr_probs + eps)    # (N, A)

        # scores[n, c] = Σ_j [attr_c[j] * log_pos[n,j] + (1-attr_c[j]) * log_neg[n,j]]
        scores = attr_probs @ cand_attrs_bin.T - (1 - attr_probs) @ (1 - cand_attrs_bin).T
        # More numerically stable version:
        scores = log_pos @ cand_attrs_bin.T + log_neg @ (1 - cand_attrs_bin).T  # (N, C)

        best_idx = np.argmax(scores, axis=1)        # (N,)
        return candidate_class_ids[best_idx]         # 1-indexed

    # ── Compatibility scores (for calibration / analysis) ────────────────────

    def compatibility_scores(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
    ) -> np.ndarray:
        """Return raw compatibility scores (N, C)."""
        attr_probs = self._attribute_scores(X)
        cand_attrs = self.class_attributes[candidate_class_ids - 1]
        cand_attrs_scaled = self.scaler.transform(cand_attrs)
        cand_attrs_bin = (cand_attrs_scaled > 0.5).astype(np.float32)
        eps = 1e-9
        log_pos = np.log(attr_probs + eps)
        log_neg = np.log(1 - attr_probs + eps)
        return log_pos @ cand_attrs_bin.T + log_neg @ (1 - cand_attrs_bin).T

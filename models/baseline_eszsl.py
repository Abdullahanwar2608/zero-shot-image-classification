"""
models/baseline_eszsl.py
────────────────────────
Embarrassingly Simple Zero-Shot Learning (ESZSL)
Romera-Paredes & Torr, ICML 2015.

Bilinear compatibility function:
    F(x, s) = x^T W s

where x ∈ ℝ^D (image feature), s ∈ ℝ^A (class semantic descriptor), W ∈ ℝ^{D×A}.

The model learns W by minimising:
    ||X^T W S - Y||_F²  +  α·||W||_F²  +  γ·||X^T W||_F²

with closed-form solution:
    W = (X X^T + α·I)^{-1}  X  Y  S^T  (S S^T + γ·I)^{-1}

where:
  X : (D, N_train)  — seen-class features column-wise
  S : (A, K_seen)   — seen-class attribute matrix column-wise
  Y : (N_train, K_seen) — one-hot label matrix

At test time: score(c | x) = x^T W s_c ; predict argmax over candidate classes.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class ESZSLClassifier:
    """
    Embarrassingly Simple Zero-Shot Learning (ESZSL) baseline.

    Parameters
    ----------
    alpha : float
        Regularisation on the feature side (λ in some papers).
    gamma : float
        Regularisation on the semantic side (α in some papers).
    """

    def __init__(self, alpha: float = 1.0, gamma: float = 1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.W: Optional[np.ndarray] = None   # (D, A)
        self._is_fitted = False

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
        """
        Build one-hot matrix Y ∈ {0,1}^{N × K} from 0-indexed labels.
        """
        Y = np.zeros((len(labels), n_classes), dtype=np.float32)
        Y[np.arange(len(labels)), labels] = 1.0
        return Y

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,            # (N, D)
        y_train: np.ndarray,            # (N,) 1-indexed
        seen_class_ids: np.ndarray,     # (K_seen,) 1-indexed
        class_attributes: np.ndarray,  # (K_all, A) — ALL classes
    ) -> "ESZSLClassifier":
        """
        Compute W in closed form using seen-class data.

        Parameters
        ----------
        X_train : (N, D) seen-class image features
        y_train : (N,) 1-indexed class labels
        seen_class_ids : (K_seen,) sorted 1-indexed IDs of seen classes
        class_attributes : (K_all, A) attribute matrix for ALL classes
        """
        logger.info(
            f"ESZSL: fitting on {len(X_train):,} samples, "
            f"{len(seen_class_ids)} seen classes, α={self.alpha}, γ={self.gamma}"
        )

        # Map 1-indexed labels → contiguous 0-indexed for seen classes
        class_id_to_idx = {int(c): i for i, c in enumerate(seen_class_ids)}
        y_idx = np.array([class_id_to_idx[int(l)] for l in y_train], dtype=int)

        K_seen = len(seen_class_ids)
        D = X_train.shape[1]
        A = class_attributes.shape[1]

        # X: (D, N), S: (A, K_seen), Y: (N, K_seen)
        X = X_train.T.astype(np.float64)              # (D, N)
        S = class_attributes[seen_class_ids - 1].T    # (A, K_seen)
        S = S.astype(np.float64)
        Y = self._one_hot(y_idx, K_seen).astype(np.float64)   # (N, K_seen)

        # Gram matrices
        XX = X @ X.T                              # (D, D)
        SS = S @ S.T                              # (A, A)

        A_reg = XX + self.alpha * np.eye(D)       # (D, D)
        B_reg = SS + self.gamma * np.eye(A)       # (A, A)

        # W = A^{-1} X Y S^T B^{-1}
        # Use numpy solve for numerical stability
        lhs = np.linalg.solve(A_reg, X @ Y @ S.T)  # (D, A)
        W = np.linalg.solve(B_reg, lhs.T).T         # (D, A)

        self.W = W.astype(np.float32)
        self._is_fitted = True
        self.class_attributes = class_attributes
        logger.info(f"ESZSL: W shape {self.W.shape}, fitting complete.")
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Predict class labels for test images.

        Parameters
        ----------
        X : (N, D) test image features
        candidate_class_ids : (C,) 1-indexed class IDs to consider

        Returns
        -------
        (N,) predicted 1-indexed class IDs
        """
        assert self._is_fitted, "Call fit() before predict()."
        scores = self.compatibility_scores(X, candidate_class_ids)
        best_idx = np.argmax(scores, axis=1)
        return candidate_class_ids[best_idx]

    def compatibility_scores(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Compute compatibility scores F(x, s_c) = x^T W s_c.

        Returns
        -------
        (N, C) score matrix
        """
        assert self._is_fitted, "Call fit() before scoring."
        S_cand = self.class_attributes[candidate_class_ids - 1]  # (C, A)
        # scores[n, c] = X[n] @ W @ S_cand[c]
        XW = X @ self.W          # (N, A)
        return XW @ S_cand.T     # (N, C)

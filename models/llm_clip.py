"""
models/llm_clip.py
──────────────────
LLM-CLIP — Our proposed method.

Key idea
────────
Instead of encoding just the class name ("a photo of a zebra"),
encode multiple LLM-generated discriminative visual descriptions per class
and average their text embeddings to form a richer class prototype.

  prototype(c) = mean( CLIP_text(d_1), …, CLIP_text(d_K) )  — L2-normalised

This replaces manual attribute annotation with automatically generated,
fine-grained visual descriptions that are more discriminative for
similar-looking classes (e.g., different big cats).

Architecture
────────────
  LLM descriptions  →  CLIP text encoder  →  averaged prototype  (D_text)
  ResNet features   →  learnt projection W  →  image embedding   (D_text)
  cosine_similarity(image_embedding, prototype)  →  class scores

Projection learning (same as CLIPNameClassifier):
  W = (X^T X + λ I)^{-1} X^T S_mean
  where S_mean[class] = average CLIP embedding of all descriptions for that class.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from .clip_zsic import CLIPNameClassifier, encode_texts

logger = logging.getLogger(__name__)


class LLMCLIPClassifier(CLIPNameClassifier):
    """
    LLM-enhanced CLIP zero-shot classifier (our proposed method).

    Extends CLIPNameClassifier by using multiple LLM-generated descriptions
    per class instead of a single class-name prompt.

    Parameters
    ----------
    config : dict
        The 'clip' section of config.yaml.
    temperature : float
        Softmax temperature for cosine similarity scaling.
    projection_reg : float
        Ridge regularisation for ResNet→CLIP projection.
    """

    def __init__(
        self,
        config: dict,
        temperature: float = 0.07,
        projection_reg: float = 1.0,
    ):
        super().__init__(config, projection_reg=projection_reg)
        self.temperature = temperature
        self._description_cache: Dict[str, np.ndarray] = {}   # class_name → embed (D,)

    # ── Description-based prototypes ─────────────────────────────────────────

    def build_description_prototypes(
        self,
        class_names: List[str],
        candidate_class_ids: np.ndarray,
        descriptions: Dict[str, List[str]],
    ) -> np.ndarray:
        """
        Build class prototypes from multiple LLM descriptions.

        Each class prototype is the L2-normalised average of CLIP embeddings
        of all its descriptions.

        Parameters
        ----------
        class_names : List[str]  — all class names indexed by (label-1)
        candidate_class_ids : (C,) 1-indexed
        descriptions : dict  class_name → List[str]

        Returns
        -------
        np.ndarray  (C, D_text)  — L2-normalised class prototypes
        """
        self._ensure_encoder()
        prototypes = []

        for cid in candidate_class_ids:
            cname = class_names[cid - 1]
            key = cname.lower().strip()

            if key in self._description_cache:
                prototypes.append(self._description_cache[key])
                continue

            # Get descriptions for this class
            descs = descriptions.get(cname, descriptions.get(key, []))
            if not descs:
                # Fallback to class name
                logger.warning(f"No descriptions for '{cname}'; using class name.")
                descs = [f"a photo of a {cname.replace('+', ' ')}"]

            # Encode all descriptions
            embeds = encode_texts(
                descs, self._model, self._tokenizer, self._backend
            )   # (n_desc, D)

            # Average pool → L2 normalise
            proto = embeds.mean(axis=0)
            proto /= (np.linalg.norm(proto) + 1e-12)

            self._description_cache[key] = proto
            prototypes.append(proto)

        prototypes = np.stack(prototypes, axis=0).astype(np.float32)  # (C, D)
        logger.info(
            f"LLM-CLIP: built {len(prototypes)} description prototypes "
            f"(dim={prototypes.shape[1]})"
        )
        return prototypes

    # ── Projection learning ──────────────────────────────────────────────────

    def fit_projection_with_descriptions(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        seen_class_ids: np.ndarray,
        class_names: List[str],
        descriptions: Dict[str, List[str]],
    ) -> "LLMCLIPClassifier":
        """
        Learn W using description-based class prototypes (instead of name-only).

        This allows the projection to align with richer textual representations.
        """
        self._ensure_encoder()
        logger.info("LLM-CLIP: learning ResNet→CLIP projection with description prototypes…")

        # Description prototypes for seen classes
        seen_prototypes = self.build_description_prototypes(
            class_names, seen_class_ids, descriptions
        )   # (K_seen, D_text)

        # Build per-image prototype targets
        seen_class_idx_map = {int(c): i for i, c in enumerate(seen_class_ids)}
        target_idx = np.array([seen_class_idx_map[int(l)] for l in y_train])
        S_target = seen_prototypes[target_idx]   # (N, D_text)

        D_img = X_train.shape[1]
        XtX = X_train.T @ X_train + self.proj_reg * np.eye(D_img)
        XtS = X_train.T @ S_target
        self.W_proj = np.linalg.solve(XtX, XtS).astype(np.float32)
        logger.info(f"LLM-CLIP: projection shape {self.W_proj.shape}")
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_with_descriptions(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
        class_names: List[str],
        descriptions: Dict[str, List[str]],
    ) -> np.ndarray:
        """
        Predict class labels using description-based prototypes.

        Parameters
        ----------
        X : (N, D_img)
        candidate_class_ids : (C,) 1-indexed
        class_names, descriptions : as above

        Returns
        -------
        (N,) predicted 1-indexed class IDs
        """
        scores = self.score_with_descriptions(
            X, candidate_class_ids, class_names, descriptions
        )
        best_idx = np.argmax(scores, axis=1)
        return candidate_class_ids[best_idx]

    def score_with_descriptions(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
        class_names: List[str],
        descriptions: Dict[str, List[str]],
    ) -> np.ndarray:
        """
        Return scaled cosine similarity scores (N, C).

        Applies temperature scaling: score = cosine_sim / temperature.
        """
        assert self.W_proj is not None, "Call fit_projection_with_descriptions() first."

        # Project image features
        X_proj = X @ self.W_proj
        norms = np.linalg.norm(X_proj, axis=1, keepdims=True) + 1e-12
        X_proj_normed = X_proj / norms   # (N, D_text)

        # Description prototypes
        S_cand = self.build_description_prototypes(
            class_names, candidate_class_ids, descriptions
        )   # (C, D_text)

        # Scaled cosine similarity
        return (X_proj_normed @ S_cand.T) / self.temperature   # (N, C)

    # ── Per-description analysis (for failure analysis output) ───────────────

    def per_description_scores(
        self,
        X: np.ndarray,
        class_name: str,
        descriptions: Dict[str, List[str]],
    ) -> Dict[str, float]:
        """
        Return individual description scores for one class (used in analysis).
        """
        self._ensure_encoder()
        assert self.W_proj is not None

        X_proj = X @ self.W_proj
        norms = np.linalg.norm(X_proj, axis=1, keepdims=True) + 1e-12
        X_proj_normed = X_proj / norms

        key = class_name.lower().strip()
        descs = descriptions.get(class_name, descriptions.get(key, []))
        if not descs:
            return {}

        desc_embeds = encode_texts(
            descs, self._model, self._tokenizer, self._backend
        )   # (n_desc, D)

        # Average score per description across test images
        scores = X_proj_normed @ desc_embeds.T   # (N, n_desc)
        mean_scores = scores.mean(axis=0)         # (n_desc,)

        return {d: float(s) for d, s in zip(descs, mean_scores)}

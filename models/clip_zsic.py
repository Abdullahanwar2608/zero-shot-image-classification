"""
models/clip_zsic.py
───────────────────
CLIP Zero-Shot Baseline — uses class names only.

Architecture
────────────
  text_enc("a photo of a {class_name}") → class prototype  [T, 512]
  img_enc(image)                         → image embedding  [N, 512]
  cosine_similarity(img, prototype)      → class scores

For GBU pre-extracted ResNet features (no raw images available):
  We learn a linear projection  W: ℝ^{2048} → ℝ^{512}
  using seen-class data (ResNet features ↔ CLIP text embeddings).

Fallback encoder chain
──────────────────────
  1. open_clip (pip installable)
  2. openai CLIP (requires git install)
  3. sentence-transformers (lightweight, text-only)
"""

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Text encoder factory ───────────────────────────────────────────────────────

def _load_open_clip(model_name: str, pretrained: str):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, tokenizer, preprocess, "open_clip"


def _load_openai_clip(model_name: str):
    import clip
    import torch
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    return model, clip.tokenize, preprocess, "clip"


def _load_sentence_transformer(st_model: str):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(st_model)
    return model, None, None, "sentence_transformers"


def load_text_encoder(config: dict):
    """
    Attempt to load a text encoder in preference order.
    Returns (model, tokenizer_or_None, preprocess_or_None, backend_name).
    """
    model_name = config.get("model_name", "ViT-B-32")
    pretrained  = config.get("pretrained",  "openai")
    st_model    = config.get("st_model",    "all-MiniLM-L6-v2")
    fallback    = config.get("fallback_encoder", "sentence-transformers")

    # 1. Try open_clip
    try:
        result = _load_open_clip(model_name, pretrained)
        logger.info(f"Text encoder: open_clip ({model_name}, {pretrained})")
        return result
    except Exception as e:
        logger.debug(f"open_clip not available: {e}")

    # 2. Try openai clip
    try:
        result = _load_openai_clip(model_name)
        logger.info(f"Text encoder: openai CLIP ({model_name})")
        return result
    except Exception as e:
        logger.debug(f"openai CLIP not available: {e}")

    # 3. Sentence-transformers fallback
    if fallback == "sentence-transformers":
        try:
            result = _load_sentence_transformer(st_model)
            logger.info(f"Text encoder: sentence-transformers ({st_model})")
            return result
        except Exception as e:
            logger.warning(f"sentence-transformers not available: {e}")

    raise RuntimeError(
        "No text encoder available. Install open_clip_torch or sentence-transformers:\n"
        "  pip install open-clip-torch\n"
        "  pip install sentence-transformers"
    )


# ── Encoding helpers ──────────────────────────────────────────────────────────

def encode_texts(
    texts: List[str],
    model,
    tokenizer,
    backend: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode a list of text strings into L2-normalised embeddings."""
    import torch

    all_embeds = []

    if backend in ("open_clip", "clip"):
        device = next(model.parameters()).device
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            tokens = tokenizer(batch).to(device)
            with torch.no_grad():
                if backend == "open_clip":
                    emb = model.encode_text(tokens)
                else:
                    emb = model.encode_text(tokens)
            emb = emb.float().cpu().numpy()
            all_embeds.append(emb)

    elif backend == "sentence_transformers":
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            all_embeds.append(emb)

    embeddings = np.concatenate(all_embeds, axis=0).astype(np.float32)
    # L2 normalise
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    return embeddings / norms


# ── CLIP-Name Classifier ──────────────────────────────────────────────────────

class CLIPNameClassifier:
    """
    Zero-shot classifier using CLIP text embeddings of class names.

    For GBU ResNet features: learns a linear projection from ResNet space
    to CLIP text embedding space using seen-class data.

    Parameters
    ----------
    config : dict
        The 'clip' section of config.yaml.
    text_template : str
        Template for generating text prompts from class names.
    projection_reg : float
        Regularisation for the ResNet→CLIP projection matrix.
    """

    def __init__(
        self,
        config: dict,
        text_template: str = "a photo of a {classname}",
        projection_reg: float = 1.0,
    ):
        self.config = config
        self.template = text_template
        self.proj_reg = projection_reg
        self.W_proj: Optional[np.ndarray] = None   # (D_img, D_text)
        self.class_text_embeds: Optional[np.ndarray] = None
        self._backend = None
        self._model = self._tokenizer = self._preprocess = None

    def _ensure_encoder(self):
        if self._model is None:
            self._model, self._tokenizer, self._preprocess, self._backend = (
                load_text_encoder(self.config)
            )

    # ── Text prototypes ──────────────────────────────────────────────────────

    def build_class_prototypes(
        self,
        class_names: List[str],
        candidate_class_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Encode text prompts for each candidate class.

        Returns
        -------
        np.ndarray  (C, D_text)  L2-normalised
        """
        self._ensure_encoder()
        prompts = [
            self.template.format(classname=class_names[cid - 1].replace("+", " "))
            for cid in candidate_class_ids
        ]
        embeds = encode_texts(
            prompts, self._model, self._tokenizer, self._backend
        )
        logger.info(f"Built {len(embeds)} class text prototypes (dim={embeds.shape[1]})")
        return embeds

    # ── Projection learning ──────────────────────────────────────────────────

    def fit_projection(
        self,
        X_train: np.ndarray,        # (N, D_img)
        y_train: np.ndarray,        # (N,) 1-indexed
        seen_class_ids: np.ndarray, # (K_seen,)
        class_names: List[str],
    ) -> "CLIPNameClassifier":
        """
        Learn W such that X W ≈ S (CLIP text embeddings of seen classes).

        Closed-form ridge regression:
            W = (X^T X + λ I)^{-1} X^T S_per_image

        where S_per_image[i] = text_embed of class y_train[i].
        """
        self._ensure_encoder()
        logger.info("CLIPName: learning ResNet→CLIP projection on seen classes…")

        # Text embeddings for seen classes
        seen_text_embeds = self.build_class_prototypes(class_names, seen_class_ids)
        # (N, D_text): target for each training image is its class text embed
        S_target = seen_text_embeds[
            np.searchsorted(seen_class_ids, y_train)
        ]   # (N, D_text)

        D_img = X_train.shape[1]
        # Ridge: W = (X^T X + λ I)^{-1} X^T S
        XtX = X_train.T @ X_train + self.proj_reg * np.eye(D_img)  # (D, D)
        XtS = X_train.T @ S_target                                   # (D, D_text)
        self.W_proj = np.linalg.solve(XtX, XtS).astype(np.float32)  # (D, D_text)
        logger.info(f"CLIPName: projection shape {self.W_proj.shape}")
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
        class_names: List[str],
    ) -> np.ndarray:
        """
        Predict class labels for test images.

        Parameters
        ----------
        X : (N, D_img)
        candidate_class_ids : (C,) 1-indexed
        class_names : list of all class names

        Returns
        -------
        (N,) predicted 1-indexed class IDs
        """
        scores = self.compatibility_scores(X, candidate_class_ids, class_names)
        best_idx = np.argmax(scores, axis=1)
        return candidate_class_ids[best_idx]

    def compatibility_scores(
        self,
        X: np.ndarray,
        candidate_class_ids: np.ndarray,
        class_names: List[str],
    ) -> np.ndarray:
        """Return cosine similarity scores (N, C) after projection."""
        assert self.W_proj is not None, "Call fit_projection() first."

        # Project image features into text embedding space
        X_proj = X @ self.W_proj    # (N, D_text)
        # L2 normalise projected features
        norms = np.linalg.norm(X_proj, axis=1, keepdims=True) + 1e-12
        X_proj_normed = X_proj / norms

        # Text embeddings for candidate classes
        S_cand = self.build_class_prototypes(class_names, candidate_class_ids)  # (C, D_text)

        # Cosine similarity
        return X_proj_normed @ S_cand.T   # (N, C)

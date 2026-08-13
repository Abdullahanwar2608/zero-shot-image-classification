"""
train/train_eval.py
───────────────────
Central training and evaluation loop for all ZSIC models.

Runs the full pipeline:
  1. DAP   (attribute-based baseline)
  2. ESZSL (embedding-based baseline)
  3. CLIP-Name (CLIP + class name prompt)
  4. LLM-CLIP  (our proposed method — CLIP + LLM descriptions)

Returns a list of ZSLResults objects consumed by the output reporter.
"""

import logging
import time
from typing import Dict, List, Optional

import numpy as np

from data.dataset_loader import GBUDataset
from evaluate.metrics import (
    ZSLResults,
    evaluate_czsl,
    evaluate_gzsl,
)
from models.baseline_dap   import DAPClassifier
from models.baseline_eszsl import ESZSLClassifier
from models.clip_zsic      import CLIPNameClassifier
from models.llm_clip       import LLMCLIPClassifier

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _all_candidate_ids(dataset: GBUDataset) -> np.ndarray:
    """All class IDs (seen + unseen), sorted."""
    return np.sort(
        np.concatenate([dataset.seen_classes, dataset.unseen_classes])
    )


def _run_czsl_gzsl(
    model_name: str,
    dataset: GBUDataset,
    pred_fn_czsl,   # callable(X, candidate_ids) → y_pred
    pred_fn_gzsl,   # callable(X, candidate_ids) → y_pred
) -> ZSLResults:
    """
    Generic CZSL + GZSL evaluation harness.

    Parameters
    ----------
    pred_fn_czsl : predict(X, unseen_ids) → predicted labels
    pred_fn_gzsl : predict(X, all_ids)    → predicted labels
    """
    results = ZSLResults(model_name=model_name, dataset=dataset.name)
    all_ids = _all_candidate_ids(dataset)

    # ── CZSL ─────────────────────────────────────────────────────────────────
    logger.info(f"  [CZSL] {model_name}: predicting on {len(dataset.test_unseen.features):,} unseen images…")
    y_pred_czsl = pred_fn_czsl(
        dataset.test_unseen.features,
        dataset.unseen_classes,
    )
    results.czsl = evaluate_czsl(
        dataset.test_unseen.labels,
        y_pred_czsl,
        dataset.unseen_classes,
    )
    logger.info(f"  [CZSL] {model_name}: {results.czsl}")

    # ── GZSL ─────────────────────────────────────────────────────────────────
    logger.info(f"  [GZSL] {model_name}: predicting on seen+unseen…")
    y_pred_gzsl_u = pred_fn_gzsl(dataset.test_unseen.features, all_ids)
    y_pred_gzsl_s = pred_fn_gzsl(dataset.test_seen.features,   all_ids)

    results.gzsl = evaluate_gzsl(
        y_true_unseen=dataset.test_unseen.labels,
        y_pred_unseen=y_pred_gzsl_u,
        y_true_seen=dataset.test_seen.labels,
        y_pred_seen=y_pred_gzsl_s,
        unseen_class_ids=dataset.unseen_classes,
        seen_class_ids=dataset.seen_classes,
    )
    logger.info(f"  [GZSL] {model_name}: {results.gzsl}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Individual model runners
# ─────────────────────────────────────────────────────────────────────────────

def run_dap(dataset: GBUDataset, cfg: dict) -> ZSLResults:
    logger.info("=" * 60)
    logger.info("Running DAP (Direct Attribute Prediction) …")
    t0 = time.time()

    clf = DAPClassifier(
        regularization=cfg.get("regularization", 0.1),
        max_iter=cfg.get("max_iter", 500),
    )
    clf.fit(
        dataset.train.features,
        dataset.train.labels,
        dataset.attributes,
    )

    results = _run_czsl_gzsl(
        "DAP",
        dataset,
        pred_fn_czsl=lambda X, ids: clf.predict(X, ids),
        pred_fn_gzsl=lambda X, ids: clf.predict(X, ids),
    )
    logger.info(f"DAP done in {time.time()-t0:.1f}s")
    return results


def run_eszsl(dataset: GBUDataset, cfg: dict) -> ZSLResults:
    logger.info("=" * 60)
    logger.info("Running ESZSL …")
    t0 = time.time()

    clf = ESZSLClassifier(
        alpha=cfg.get("alpha", 1.0),
        gamma=cfg.get("gamma", 1.0),
    )
    clf.fit(
        dataset.train.features,
        dataset.train.labels,
        dataset.seen_classes,
        dataset.attributes,
    )

    results = _run_czsl_gzsl(
        "ESZSL",
        dataset,
        pred_fn_czsl=lambda X, ids: clf.predict(X, ids),
        pred_fn_gzsl=lambda X, ids: clf.predict(X, ids),
    )
    logger.info(f"ESZSL done in {time.time()-t0:.1f}s")
    return results


def run_clip_name(
    dataset: GBUDataset,
    cfg: dict,
    projection_reg: float = 1.0,
) -> ZSLResults:
    logger.info("=" * 60)
    logger.info("Running CLIP-Name (zero-shot with class name prompts) …")
    t0 = time.time()

    clf = CLIPNameClassifier(
        config=cfg,
        text_template="a photo of a {classname}",
        projection_reg=projection_reg,
    )
    clf.fit_projection(
        dataset.train.features,
        dataset.train.labels,
        dataset.seen_classes,
        dataset.class_names,
    )

    cnames = dataset.class_names
    results = _run_czsl_gzsl(
        "CLIP-Name",
        dataset,
        pred_fn_czsl=lambda X, ids: clf.predict(X, ids, cnames),
        pred_fn_gzsl=lambda X, ids: clf.predict(X, ids, cnames),
    )
    logger.info(f"CLIP-Name done in {time.time()-t0:.1f}s")
    return results


def run_llm_clip(
    dataset: GBUDataset,
    cfg: dict,
    descriptions: Dict[str, List[str]],
    temperature: float = 0.07,
    projection_reg: float = 1.0,
) -> ZSLResults:
    logger.info("=" * 60)
    logger.info("Running LLM-CLIP (our method — description-based prototypes) …")
    t0 = time.time()

    clf = LLMCLIPClassifier(
        config=cfg,
        temperature=temperature,
        projection_reg=projection_reg,
    )
    clf.fit_projection_with_descriptions(
        dataset.train.features,
        dataset.train.labels,
        dataset.seen_classes,
        dataset.class_names,
        descriptions,
    )

    cnames = dataset.class_names
    results = _run_czsl_gzsl(
        "LLM-CLIP (Ours)",
        dataset,
        pred_fn_czsl=lambda X, ids: clf.predict_with_descriptions(X, ids, cnames, descriptions),
        pred_fn_gzsl=lambda X, ids: clf.predict_with_descriptions(X, ids, cnames, descriptions),
    )
    logger.info(f"LLM-CLIP done in {time.time()-t0:.1f}s")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Master runner
# ─────────────────────────────────────────────────────────────────────────────

def run_all_models(
    dataset: GBUDataset,
    config: dict,
    descriptions: Dict[str, List[str]],
    run_dap_flag: bool = True,
    run_eszsl_flag: bool = True,
    run_clip_name_flag: bool = True,
    run_llm_clip_flag: bool = True,
) -> List[ZSLResults]:
    """
    Run all selected models and return a list of ZSLResults.

    Parameters
    ----------
    dataset : GBUDataset
    config : full pipeline config dict
    descriptions : class_name → List[str] from LLM generator
    run_* flags : which models to include

    Returns
    -------
    List[ZSLResults]  — one per model, in run order
    """
    model_cfg   = config.get("models", {})
    clip_cfg    = model_cfg.get("clip", {})
    llm_reg     = model_cfg.get("llm_clip", {}).get("projection_regularization", 1.0)
    llm_temp    = model_cfg.get("llm_clip", {}).get("temperature", 0.07)

    all_results: List[ZSLResults] = []

    if run_dap_flag and model_cfg.get("run_dap", True):
        try:
            all_results.append(run_dap(dataset, model_cfg.get("dap", {})))
        except Exception as e:
            logger.error(f"DAP failed: {e}", exc_info=True)

    if run_eszsl_flag and model_cfg.get("run_eszsl", True):
        try:
            all_results.append(run_eszsl(dataset, model_cfg.get("eszsl", {})))
        except Exception as e:
            logger.error(f"ESZSL failed: {e}", exc_info=True)

    if run_clip_name_flag and model_cfg.get("run_clip_name", True):
        try:
            all_results.append(run_clip_name(dataset, clip_cfg, projection_reg=llm_reg))
        except Exception as e:
            logger.warning(f"CLIP-Name skipped (no text encoder?): {e}")

    if run_llm_clip_flag and model_cfg.get("run_llm_clip", True):
        try:
            all_results.append(
                run_llm_clip(dataset, clip_cfg, descriptions, temperature=llm_temp, projection_reg=llm_reg)
            )
        except Exception as e:
            logger.warning(f"LLM-CLIP skipped (no text encoder?): {e}")

    return all_results

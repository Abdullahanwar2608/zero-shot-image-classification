"""
run_pipeline.py
───────────────
Main entry point for the LLM-Enhanced Zero-Shot Image Classification pipeline.

Usage
─────
  python run_pipeline.py                          # full pipeline, AWA2, all models
  python run_pipeline.py --dataset CUB            # use CUB-200 dataset
  python run_pipeline.py --gemini-key <KEY>       # live LLM description generation
  python run_pipeline.py --no-clip                # run only attribute-based baselines
  python run_pipeline.py --no-download            # skip download (data already present)
  python run_pipeline.py --output-dir my_output   # custom output directory

Pipeline steps
──────────────
  1. Load configuration (config.yaml)
  2. Download GBU benchmark data (if needed)
  3. Load dataset (GBUDataset)
  4. Generate / load LLM descriptions
  5. Run models: DAP → ESZSL → CLIP-Name → LLM-CLIP
  6. Evaluate: CZSL + GZSL metrics
  7. Generate all output files
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import yaml
import numpy as np

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("pipeline")


# ── Argument parser ────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="LLM-Enhanced Zero-Shot Image Classification Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default=None,
                        choices=["AWA2", "CUB", "SUN"],
                        help="Dataset to use (overrides config.yaml)")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config file")
    parser.add_argument("--gemini-key", default=None,
                        help="Gemini API key (overrides config.yaml and env var)")
    parser.add_argument("--no-clip", action="store_true",
                        help="Skip CLIP-based models (run only DAP + ESZSL)")
    parser.add_argument("--no-download", action="store_true",
                        help="Skip auto-download (assume data is already present)")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (overrides config.yaml)")
    parser.add_argument("--dpi", type=int, default=None,
                        help="Plot DPI (overrides config.yaml)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    return parser.parse_args()


# ── Config loader ──────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def apply_cli_overrides(cfg: dict, args) -> dict:
    """Apply CLI argument overrides to the loaded config."""
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    if args.gemini_key:
        cfg["llm"]["api_key"] = args.gemini_key
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.dpi:
        cfg["output"]["dpi"] = args.dpi
    if args.seed:
        cfg["seed"] = args.seed
    if args.no_clip:
        cfg["models"]["run_clip_name"] = False
        cfg["models"]["run_llm_clip"]  = False
    return cfg


# ── Pretty printing ────────────────────────────────────────────────────────────

def print_banner():
    print()
    print("=" * 66)
    print("   LLM-Enhanced Zero-Shot Image Classification Pipeline")
    print("   Reference: Xu et al., TST 2026, doi:10.26599/TST.2025...")
    print("=" * 66)
    print()


def print_results_table(results_list):
    """Print a compact results table to the console."""
    print()
    print("-" * 70)
    print(f"  {'Model':<22} {'CZSL T1%':>9}  {'U%':>6}  {'S%':>6}  {'H%':>6}")
    print("-" * 70)
    for r in results_list:
        czsl_str = f"{r.czsl.accuracy*100:.2f}" if r.czsl else "  N/A "
        u_str    = f"{r.gzsl.U*100:.2f}"         if r.gzsl else "  N/A "
        s_str    = f"{r.gzsl.S*100:.2f}"         if r.gzsl else "  N/A "
        h_str    = f"{r.gzsl.H*100:.2f}"         if r.gzsl else "  N/A "
        marker = " <--" if "Ours" in r.model_name or "LLM" in r.model_name else ""
        print(f"  {r.model_name:<22} {czsl_str:>9}  {u_str:>6}  {s_str:>6}  {h_str:>6}{marker}")
    print("-" * 70)
    print("  (<-- = our proposed method)")
    print()


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    print_banner()
    args = parse_args()
    t_start = time.time()

    # ── 1. Config ──────────────────────────────────────────────────────────────
    logger.info(f"Loading config: {args.config}")
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)

    seed = cfg.get("seed", 42)
    np.random.seed(seed)

    dataset_name = cfg["dataset"]["name"]
    data_dir     = cfg["dataset"]["data_dir"]
    output_dir   = cfg.get("output_dir", "output")
    dpi          = cfg["output"].get("dpi", 150)

    logger.info(f"Dataset: {dataset_name} | Output: {output_dir}")

    # ── 2. Download data ───────────────────────────────────────────────────────
    if not args.no_download:
        from data.download_data import download_dataset, check_dataset
        from pathlib import Path as _P
        if not check_dataset(_P(data_dir), dataset_name):
            logger.info(f"Downloading {dataset_name} GBU benchmark data…")
            try:
                download_dataset(dataset_name, data_dir)
            except SystemExit:
                logger.warning(
                    "Auto-download failed. Please manually place res101.mat and "
                    f"att_splits.mat in data/raw/{dataset_name}/ and re-run."
                )
                sys.exit(1)
        else:
            logger.info(f"Dataset '{dataset_name}' already present — skipping download.")

    # ── 3. Load dataset ────────────────────────────────────────────────────────
    logger.info(f"Loading dataset {dataset_name}…")
    from data.dataset_loader import load_dataset
    try:
        dataset = load_dataset(
            dataset=dataset_name,
            data_dir=data_dir,
            split=cfg["dataset"].get("split", "PS"),
        )
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    print(f"\n  {dataset.summary()}\n")

    # ── 4. LLM descriptions ───────────────────────────────────────────────────
    logger.info("Loading / generating LLM class descriptions…")
    from llm.generate_descriptions import DescriptionGenerator
    desc_gen = DescriptionGenerator(
        config=cfg["llm"],
        n_descriptions=cfg["llm"].get("descriptions_per_class", 7),
    )
    descriptions = desc_gen.get_all_descriptions(dataset.class_names)
    logger.info(
        f"Descriptions ready: {len(descriptions)} classes, "
        f"~{sum(len(v) for v in descriptions.values()) // max(len(descriptions),1)} per class"
    )

    # ── 5 & 6. Train + evaluate ───────────────────────────────────────────────
    from train.train_eval import run_all_models
    results_list = run_all_models(
        dataset=dataset,
        config=cfg,
        descriptions=descriptions,
        run_dap_flag=True,
        run_eszsl_flag=True,
        run_clip_name_flag=not args.no_clip,
        run_llm_clip_flag=not args.no_clip,
    )

    # ── Print summary table ────────────────────────────────────────────────────
    print_results_table(results_list)

    # ── 7. Generate all outputs ───────────────────────────────────────────────
    logger.info("Generating output files…")
    from output.generate_outputs import generate_all_outputs
    generate_all_outputs(
        results_list=results_list,
        dataset=dataset,
        descriptions=descriptions,
        output_dir=output_dir,
        dpi=dpi,
    )

    elapsed = time.time() - t_start
    print(f"  ✅ Pipeline completed in {elapsed/60:.1f} minutes.")
    print()


if __name__ == "__main__":
    main()

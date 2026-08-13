"""
verify_setup.py
───────────────
Quick check that all required packages are installed and the project
structure is correct. Run this after `pip install -r requirements.txt`.

Usage:
    python verify_setup.py
"""

import sys
import importlib

REQUIRED = [
    ("numpy",       "numpy"),
    ("scipy",       "scipy"),
    ("sklearn",     "scikit-learn"),
    ("matplotlib",  "matplotlib"),
    ("seaborn",     "seaborn"),
    ("pandas",      "pandas"),
    ("tqdm",        "tqdm"),
    ("requests",    "requests"),
    ("yaml",        "pyyaml"),
    ("tabulate",    "tabulate"),
]

OPTIONAL = [
    ("open_clip",               "open-clip-torch   (for CLIP-based models)"),
    ("sentence_transformers",   "sentence-transformers (CLIP fallback)"),
    ("google.generativeai",     "google-generativeai   (for live LLM generation)"),
    ("torch",                   "torch                 (for CLIP-based models)"),
]

REQUIRED_FILES = [
    "config.yaml",
    "run_pipeline.py",
    "data/download_data.py",
    "data/dataset_loader.py",
    "llm/generate_descriptions.py",
    "llm/cached_descriptions.json",
    "models/baseline_dap.py",
    "models/baseline_eszsl.py",
    "models/clip_zsic.py",
    "models/llm_clip.py",
    "train/train_eval.py",
    "evaluate/metrics.py",
    "output/generate_outputs.py",
]


def check(label, module, optional=False):
    try:
        importlib.import_module(module)
        print(f"  [OK] {label}")
        return True
    except ImportError:
        tag = "[??] OPTIONAL" if optional else "[XX] MISSING"
        print(f"  {tag} {label}")
        return not optional


def main():
    print("\n=== ZSIC Project Setup Verification ===\n")

    print("Required packages:")
    ok = all(check(f"{pkg} ({install})", pkg) for pkg, install in REQUIRED)

    print("\nOptional packages (needed for CLIP/LLM features):")
    for pkg, label in OPTIONAL:
        check(label, pkg.split(".")[0] if "." in pkg else pkg, optional=True)

    from pathlib import Path
    print("\nProject files:")
    for f in REQUIRED_FILES:
        exists = Path(f).exists()
        tag = "[OK]" if exists else "[XX] MISSING"
        print(f"  {tag} {f}")
        if not exists:
            ok = False

    print()
    if ok:
        print("All required components are present. Ready to run:\n")
        print("   python run_pipeline.py\n")
    else:
        print("Some required components are missing.")
        print("   Run: python -m pip install -r requirements.txt\n")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

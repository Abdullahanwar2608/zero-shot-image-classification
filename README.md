# LLM-Enhanced Zero-Shot Image Classification — Codebase Guide

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (downloads AWA2 data automatically)
python run_pipeline.py

# 3. Run with Gemini API for live description generation
python run_pipeline.py --gemini-key YOUR_KEY

# 4. Run a specific dataset
python run_pipeline.py --dataset CUB

# 5. Run without CLIP (attribute-based baselines only)
python run_pipeline.py --no-clip
```

## Project Structure

```
zero-shot-image-classification/
├── config.yaml              ← All hyperparameters (edit here)
├── run_pipeline.py          ← Entry point
│
├── data/
│   ├── download_data.py     ← Auto-downloads GBU benchmark data
│   └── dataset_loader.py   ← Loads .mat files into GBUDataset
│
├── llm/
│   ├── generate_descriptions.py  ← Gemini API + caching
│   └── cached_descriptions.json ← Pre-generated descriptions
│
├── models/
│   ├── baseline_dap.py      ← Direct Attribute Prediction
│   ├── baseline_eszsl.py    ← Embarrassingly Simple ZSL
│   ├── clip_zsic.py         ← CLIP + class name (baseline)
│   └── llm_clip.py          ← LLM-CLIP (our method)
│
├── train/
│   └── train_eval.py        ← Training + CZSL/GZSL evaluation loop
│
├── evaluate/
│   └── metrics.py           ← ZSL metrics (top-1, H score, per-class)
│
└── output/                  ← All results generated here
    ├── results/
    │   ├── accuracy_table.csv
    │   └── plots/
    ├── reports/
    │   ├── performance_report.md
    │   └── failure_analysis.md
    └── guidelines/
        └── llm_auxiliary_guidelines.md
```

## Extending to New Datasets

1. Place `res101.mat` and `att_splits.mat` in `data/raw/<DATASET_NAME>/`
2. Add the dataset to `DATASET_INFO` in `data/dataset_loader.py`
3. Add class descriptions to `llm/cached_descriptions.json`
4. Run: `python run_pipeline.py --dataset <DATASET_NAME>`

## Extending to New Models

Implement a class with `fit()` and `predict(X, candidate_class_ids)` methods.
Register it in `train/train_eval.py → run_all_models()`.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| ResNet→CLIP linear projection | Bridges modality gap without raw images |
| Average pooling of descriptions | More robust prototype than single description |
| Temperature scaling (τ=0.07) | Sharpens cosine similarity distribution |
| Mean per-class accuracy | Follows GBU benchmark; balanced across classes |
| L2-normalised features | Required for meaningful cosine similarity |

## Reproducing Published Results

For comparison with published ESZSL numbers on AWA2:
- Expected CZSL ~75% (varies by split and feature version)
- We use PS (Proposed Split) as recommended by Xian et al.

## Citation

```bibtex
@article{xu2026survey,
  title={A Survey of Zero-Shot Image Classification: Concepts, Developments, and Challenges},
  author={Xu, S. and Wang, Y. and Zhu, X. and others},
  journal={Tsinghua Science and Technology},
  volume={31},
  number={6},
  pages={2792--2821},
  year={2026},
  doi={10.26599/TST.2025.9010131}
}
```

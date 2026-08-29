# ML Pipeline — RazorShield AI

Fraud-spike detection model: feature engineering, training, evaluation, and inference.

## Structure

```
ml/
├── data/
│   ├── raw/               # Raw source data (gitignored)
│   ├── processed/         # Cleaned & feature-engineered datasets (gitignored)
│   └── samples/           # Small synthetic samples for CI/testing (committed)
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Load & validate raw data
│   ├── features.py        # Feature engineering (train-safe, no leakage)
│   ├── train.py           # Model training script
│   ├── evaluate.py        # Metrics on held-out test set
│   └── inference.py       # Predict on new windows
├── models/                # Saved model artifacts (gitignored, except metadata)
│   └── .gitkeep
├── reports/
│   ├── metrics.json       # Official held-out test metrics
│   └── figures/           # Charts (gitignored, regenerated)
├── requirements.txt
└── README.md
```

## Workflow

1. Place raw data in `data/raw/`
2. Run `python src/train.py` — trains on train split, saves model
3. Run `python src/evaluate.py` — reports precision/recall/F1/confusion matrix on test split only
4. Model artifact used by `backend/app/services/detector.py` for inference

## Key Design Rules

- Train/validation/test split is performed **once** at the start of the pipeline.
- Features are fit **only** on the training set; transformations applied to val/test.
- No test-set statistics are used anywhere in feature engineering.

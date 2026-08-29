"""
ml/src/train.py
---------------
RazorShield AI -- Fraud-spike model training pipeline.

Loads ml/data/window_features.csv, verifies feature columns for data leakage,
trains three classifiers (Logistic Regression, Random Forest,
HistGradientBoostingClassifier) on the chronological train split, selects the
best model and operating threshold on the validation split, and saves the
complete inference artifact to backend/models/fraud_spike_model.joblib.

Usage (from project root):
    python -m ml.src.train

Then run:
    python -m ml.src.evaluate
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix,
)

# ── Encoding fix for Windows cp1252 terminals ──────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Path resolution ────────────────────────────────────────────────────────────
_FILE_DIR = Path(__file__).resolve().parent   # ml/src/
_ML_DIR   = _FILE_DIR.parent                  # ml/
_ROOT     = _ML_DIR.parent                    # project root

FEATURES_PATH = _ML_DIR  / "data" / "window_features.csv"
MODEL_PATH    = _ROOT    / "backend" / "models" / "fraud_spike_model.joblib"

# ────────────────────────────────────────────────────────────────────────────────
# FEATURE CONFIGURATION
#
# These are the ONLY columns passed to the model.
# Every column here must be available at prediction time WITHOUT knowing
# the current window's fraud labels.
# ────────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    # ── Current-window behavioral signals (observable; NOT fraud-derived) ──────
    "total_transaction_count",        # number of transactions in this window
    "total_transaction_amount",       # sum of amounts (no fraud info)
    "average_transaction_amount",     # mean amount
    "median_transaction_amount",      # median amount
    "maximum_transaction_amount",     # largest single transaction
    # ── Historical fraud baseline (prior windows only — strictly causal) ───────
    "previous_fraud_rate",            # fraud_rate[t-1]
    "rolling_mean_fraud_rate",        # mean fraud_rate over [t-12, t-1]
    "rolling_std_fraud_rate",         # std  fraud_rate over [t-12, t-1]
    # ── Historical transaction volume baseline ─────────────────────────────────
    "previous_transaction_count",     # count[t-1]
    "rolling_mean_transaction_count", # mean count over [t-12, t-1]
    "transaction_count_deviation",    # (count[t] - mean_count) / mean_count
]

TARGET_COL = "fraud_spike"

# Columns that would leak the current window's fraud label into the features.
# These are explicitly excluded and documented here for auditability.
EXCLUDED_LEAKING = {
    "fraud_transaction_count":
        "Directly counts current-window fraudulent transactions — IS the fraud signal.",
    "fraud_rate":
        "fraud_count / total_count — encodes current fraud label as a ratio.",
    "fraud_rate_deviation":
        "(fraud_rate[t] - rolling_mean) / rolling_std — uses fraud_rate[t], "
        "which is derived from fraud_transaction_count[t].",
}

# Threshold candidates evaluated on validation set
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)

RANDOM_STATE = 42


# ────────────────────────────────────────────────────────────────────────────────
# DATA LOADING AND SPLITTING
# ────────────────────────────────────────────────────────────────────────────────

def load_data(path: Path) -> pd.DataFrame:
    """Load window_features.csv and return only labeled rows."""
    print(f"\n>> Loading window features from:\n   {path}")
    if not path.exists():
        print(f"[ERROR] File not found: {path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(path)
    total = len(df)
    df = df[df[TARGET_COL].notna()].copy()  # drop warmup rows
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    print(f"   [OK] {total} total windows | {len(df)} labeled "
          f"(dropped {total - len(df)} warmup rows with NaN label)")
    return df


def split_data(df: pd.DataFrame) -> tuple:
    """Split by the pre-assigned 'split' column (no shuffling)."""
    train = df[df["split"] == "train"].copy()
    val   = df[df["split"] == "validation"].copy()
    test  = df[df["split"] == "test"].copy()
    return train, val, test


# ────────────────────────────────────────────────────────────────────────────────
# FEATURE VERIFICATION (anti-leakage audit)
# ────────────────────────────────────────────────────────────────────────────────

def verify_features(df: pd.DataFrame) -> None:
    SEP = "-" * 60
    print(f"\n{'='*60}")
    print("  FEATURE LEAKAGE AUDIT")
    print(f"{'='*60}")

    print(f"\n{SEP}")
    print("  INCLUDED Features")
    print(SEP)
    for i, col in enumerate(FEATURE_COLS, 1):
        in_df  = col in df.columns
        nan_ct = int(df[col].isna().sum()) if in_df else -1
        status = "[OK]" if in_df else "[MISSING!]"
        print(f"  {i:>2}. {col:<40} {status}  ({nan_ct} NaN)")

    print(f"\n{SEP}")
    print("  EXCLUDED (data-leaking) Columns")
    print(SEP)
    for col, reason in EXCLUDED_LEAKING.items():
        in_df = col in df.columns
        tag   = "present in CSV but EXCLUDED" if in_df else "not in CSV (OK)"
        print(f"  [EXCLUDED] {col}")
        print(f"             Reason : {reason}")
        print(f"             Status : {tag}")

    # Safety check: none of the excluded columns appear in FEATURE_COLS
    overlap = set(FEATURE_COLS) & set(EXCLUDED_LEAKING.keys())
    if overlap:
        print(f"\n[CRITICAL ERROR] Leaking columns found in FEATURE_COLS: {overlap}",
              file=sys.stderr)
        sys.exit(1)
    else:
        print(f"\n  [PASS] No leaking column is included in FEATURE_COLS.")

    # Check all feature cols exist
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"\n[ERROR] Missing feature columns: {missing}", file=sys.stderr)
        sys.exit(1)
    print(f"  [PASS] All {len(FEATURE_COLS)} feature columns present in CSV.")
    print(f"{'='*60}")


# ────────────────────────────────────────────────────────────────────────────────
# SPLIT SUMMARY
# ────────────────────────────────────────────────────────────────────────────────

def print_split_summary(train: pd.DataFrame,
                        val: pd.DataFrame,
                        test: pd.DataFrame) -> None:
    SEP = "-" * 60
    print(f"\n{SEP}")
    print("  Train / Validation / Test Summary")
    print(SEP)
    for name, subset in [("train", train), ("validation", val), ("test", test)]:
        n_pos = int(subset[TARGET_COL].sum())
        n_neg = len(subset) - n_pos
        pct   = n_pos / len(subset) * 100 if len(subset) else 0
        t_lo  = float(subset["window_start_sec"].min())
        t_hi  = float(subset["window_end_sec"].max())
        print(f"  {name:<12}: {len(subset):>4} windows | "
              f"{n_pos:>3} positive (spikes) | "
              f"{n_neg:>3} negative | "
              f"spike rate={pct:.2f}% | "
              f"t=[{t_lo/3600:.1f}h-{t_hi/3600:.1f}h]")
    print()


# ────────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITIONS
# ────────────────────────────────────────────────────────────────────────────────

def get_model_definitions() -> dict:
    """
    Return dict of model_name -> sklearn estimator.
    All models have been configured to handle class imbalance.

    - LR and RF: class_weight='balanced' (reweights during fitting).
    - HGB: sample_weight passed at fit() time via compute_sample_weight.
    """
    return {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
            solver="lbfgs",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            random_state=RANDOM_STATE,
            # sample_weight handled at fit() time
        ),
    }


def build_pipeline(model) -> Pipeline:
    """
    Preprocessing + model pipeline.
    Imputer handles any residual NaNs; scaler normalises for LR.
    (Scaling does not affect RF or HGB but is harmless.)
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("model",   model),
    ])


# ────────────────────────────────────────────────────────────────────────────────
# METRICS HELPER
# ────────────────────────────────────────────────────────────────────────────────

def compute_threshold_metrics(y_true: np.ndarray,
                              y_scores: np.ndarray,
                              threshold: float) -> dict:
    y_pred = (y_scores >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    prec   = precision_score(y_true, y_pred, zero_division=0)
    rec    = recall_score(y_true, y_pred, zero_division=0)
    f1     = f1_score(y_true, y_pred, zero_division=0)
    return {
        "threshold": threshold,
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
        "n_predicted_positive": int(tp + fp),
    }


def compute_ranking_metrics(y_true: np.ndarray,
                             y_scores: np.ndarray) -> dict:
    """ROC-AUC and PR-AUC — only meaningful if both classes are present."""
    result: dict = {}
    if len(np.unique(y_true)) < 2:
        result["roc_auc"] = float("nan")
        result["pr_auc"]  = float("nan")
        return result
    result["roc_auc"] = float(roc_auc_score(y_true, y_scores))
    result["pr_auc"]  = float(average_precision_score(y_true, y_scores))
    return result


# ────────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ────────────────────────────────────────────────────────────────────────────────

def train_and_select(train: pd.DataFrame,
                     val: pd.DataFrame) -> dict:
    """
    Train all models, sweep thresholds on validation, return the best
    model artifact (highest F1; ties broken by PR-AUC).
    """
    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values
    X_val   = val[FEATURE_COLS].values
    y_val   = val[TARGET_COL].values

    # Class weights for HGB (computed from training labels only)
    sample_weights_train = compute_sample_weight("balanced", y_train)

    model_defs = get_model_definitions()
    all_results = {}

    print(f"\n{'='*60}")
    print("  MODEL TRAINING")
    print(f"{'='*60}")

    for model_name, estimator in model_defs.items():
        print(f"\n>> Training {model_name}...")
        pipeline = build_pipeline(estimator)

        # HGB doesn't support class_weight in the constructor for older sklearn;
        # pass sample weights to fit() to be safe.
        fit_params: dict = {}
        if model_name == "HistGradientBoosting":
            # Pipeline fit_params use the step name prefix
            fit_params["model__sample_weight"] = sample_weights_train

        pipeline.fit(X_train, y_train, **fit_params)
        print(f"   [OK] Fitted.")

        val_scores = pipeline.predict_proba(X_val)[:, 1]
        ranking    = compute_ranking_metrics(y_val, val_scores)

        # Sweep thresholds
        threshold_results = [
            compute_threshold_metrics(y_val, val_scores, t)
            for t in THRESHOLDS
        ]

        # Best threshold: maximise F1, then PR-AUC as tiebreak
        best = max(
            threshold_results,
            key=lambda r: (r["f1"], ranking.get("pr_auc", 0.0))
        )

        all_results[model_name] = {
            "pipeline":           pipeline,
            "val_scores":         val_scores,
            "threshold_results":  threshold_results,
            "best_threshold":     best["threshold"],
            "best_val_metrics":   best,
            "ranking":            ranking,
        }

        print(f"   Val ROC-AUC : {ranking['roc_auc']:.4f}")
        print(f"   Val PR-AUC  : {ranking['pr_auc']:.4f}")
        print(f"   Best thresh : {best['threshold']:.2f}  "
              f"(P={best['precision']:.3f}, R={best['recall']:.3f}, "
              f"F1={best['f1']:.3f})")

    # ── Select the best model ──────────────────────────────────────────────────
    best_name = max(
        all_results,
        key=lambda n: (
            all_results[n]["best_val_metrics"]["f1"],
            all_results[n]["ranking"].get("pr_auc", 0.0),
        )
    )
    print(f"\n>> Selected model: {best_name}")
    print(f"   Threshold    : {all_results[best_name]['best_threshold']:.2f}")
    print(f"   Val F1       : {all_results[best_name]['best_val_metrics']['f1']:.4f}")

    return all_results, best_name


# ────────────────────────────────────────────────────────────────────────────────
# THRESHOLD TABLE (printed to stdout for validation)
# ────────────────────────────────────────────────────────────────────────────────

def print_threshold_table(model_name: str, result: dict) -> None:
    best_t   = result["best_threshold"]
    SEP      = "-" * 70

    print(f"\n{'='*70}")
    print(f"  THRESHOLD SWEEP — {model_name} (Validation Set)")
    print(f"{'='*70}")
    print(f"  {'Thresh':>6}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  "
          f"{'TP':>3}  {'FP':>3}  {'FN':>3}  {'TN':>4}  {'#Pred+':>6}")
    print(f"  {SEP}")

    for r in result["threshold_results"]:
        marker = "  <-- SELECTED" if r["threshold"] == best_t else ""
        print(f"  {r['threshold']:>6.2f}  "
              f"{r['precision']:>6.3f}  "
              f"{r['recall']:>6.3f}  "
              f"{r['f1']:>6.3f}  "
              f"{r['tp']:>3}  "
              f"{r['fp']:>3}  "
              f"{r['fn']:>3}  "
              f"{r['tn']:>4}  "
              f"{r['n_predicted_positive']:>6}"
              f"{marker}")
    print(f"{'='*70}")


# ────────────────────────────────────────────────────────────────────────────────
# SAVE ARTIFACT
# ────────────────────────────────────────────────────────────────────────────────

def save_artifact(result: dict,
                  model_name: str,
                  train: pd.DataFrame,
                  val: pd.DataFrame,
                  path: Path) -> dict:
    """Save the full inference artifact to disk."""
    best   = result[model_name]
    y_val  = val[TARGET_COL].values

    artifact = {
        "model_name":        model_name,
        "pipeline":          best["pipeline"],
        "threshold":         float(best["best_threshold"]),
        "feature_cols":      FEATURE_COLS,
        "excluded_leaking":  list(EXCLUDED_LEAKING.keys()),
        "val_metrics":       best["best_val_metrics"],
        "val_ranking":       best["ranking"],
        "val_y_true":        y_val,
        "val_y_scores":      best["val_scores"],
        "all_model_results": {
            name: {
                "best_threshold": r["best_threshold"],
                "best_val_f1":    r["best_val_metrics"]["f1"],
                "val_roc_auc":    r["ranking"]["roc_auc"],
                "val_pr_auc":     r["ranking"]["pr_auc"],
            }
            for name, r in result.items()
        },
        "training_date": datetime.now().isoformat(),
        "random_state":  RANDOM_STATE,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    size_mb = path.stat().st_size / 1_048_576
    print(f"\n[SAVED] Model artifact -> {path}  ({size_mb:.2f} MB)")
    return artifact


# ────────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  RazorShield AI -- Model Training Pipeline")
    print("=" * 60)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    df             = load_data(FEATURES_PATH)
    train, val, test = split_data(df)

    # Audit features for leakage (exits on failure)
    verify_features(df)

    # Print class distribution per split
    print_split_summary(train, val, test)

    # Train all models, select best via validation
    all_results, best_name = train_and_select(train, val)

    # Print full threshold table for the selected model
    print_threshold_table(best_name, all_results[best_name])

    # Print threshold tables for the other models too (informational)
    for name in all_results:
        if name != best_name:
            print_threshold_table(name, all_results[name])

    # Save artifact
    save_artifact(all_results, best_name, train, val, MODEL_PATH)

    print(f"\n{'='*60}")
    print("  TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"  Best model     : {best_name}")
    print(f"  Threshold      : {all_results[best_name]['best_threshold']:.2f}")
    print(f"  Val F1         : {all_results[best_name]['best_val_metrics']['f1']:.4f}")
    print(f"  Val Precision  : {all_results[best_name]['best_val_metrics']['precision']:.4f}")
    print(f"  Val Recall     : {all_results[best_name]['best_val_metrics']['recall']:.4f}")
    print(f"\n  Next step: python -m ml.src.evaluate")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

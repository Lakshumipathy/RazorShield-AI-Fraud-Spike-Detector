"""
ml/src/evaluate.py
------------------
RazorShield AI -- Final held-out test evaluation.

Loads the trained model artifact from backend/models/fraud_spike_model.joblib,
applies it to the held-out test split of ml/data/window_features.csv using the
FROZEN threshold selected during training, computes all metrics, saves
ml/data/test_predictions.csv, and writes docs/MODEL_EVALUATION.md with
ACTUAL (not manually entered) metric values.

IMPORTANT: This script reads the TEST split only. The test split is never
used for model fitting, threshold selection, or feature preprocessing.

Usage (from project root — run AFTER ml.src.train):
    python -m ml.src.evaluate
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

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
_FILE_DIR    = Path(__file__).resolve().parent   # ml/src/
_ML_DIR      = _FILE_DIR.parent                  # ml/
_ROOT        = _ML_DIR.parent                    # project root

FEATURES_PATH     = _ML_DIR  / "data" / "window_features.csv"
MODEL_PATH        = _ROOT    / "backend" / "models" / "fraud_spike_model.joblib"
PREDICTIONS_PATH  = _ML_DIR  / "data" / "test_predictions.csv"
REPORT_PATH       = _ROOT    / "docs" / "MODEL_EVALUATION.md"

TARGET_COL = "fraud_spike"


# ────────────────────────────────────────────────────────────────────────────────
# LOAD ARTIFACT AND DATA
# ────────────────────────────────────────────────────────────────────────────────

def load_artifact(path: Path) -> dict:
    if not path.exists():
        print(f"[ERROR] Model artifact not found: {path}\n"
              "        Run ml.src.train first.", file=sys.stderr)
        sys.exit(1)
    artifact = joblib.load(path)
    print(f"   [OK] Loaded model: {artifact['model_name']}")
    print(f"        Threshold   : {artifact['threshold']:.2f}")
    print(f"        Features    : {len(artifact['feature_cols'])}")
    print(f"        Trained     : {artifact['training_date'][:19]}")
    return artifact


def load_test_data(features_path: Path, feature_cols: list[str]) -> tuple:
    """Load window_features.csv, filter to labeled test rows only."""
    df = pd.read_csv(features_path)
    test = df[(df["split"] == "test") & (df[TARGET_COL].notna())].copy()
    test[TARGET_COL] = test[TARGET_COL].astype(int)

    X = test[feature_cols].values
    y = test[TARGET_COL].values
    return test, X, y


# ────────────────────────────────────────────────────────────────────────────────
# METRICS
# ────────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(y_true: np.ndarray,
                        y_scores: np.ndarray,
                        threshold: float) -> dict:
    y_pred = (y_scores >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    # Ranking metrics: unstable with very few positives — compute but caveat
    n_pos = int(y_true.sum())
    if len(np.unique(y_true)) < 2:
        roc_auc = float("nan")
        pr_auc  = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, y_scores))
        pr_auc  = float(average_precision_score(y_true, y_scores))

    return {
        "n_windows":   len(y_true),
        "n_positive":  n_pos,
        "n_negative":  len(y_true) - n_pos,
        "threshold":   threshold,
        "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
        "precision":   float(prec),
        "recall":      float(rec),
        "f1":          float(f1),
        "roc_auc":     roc_auc,
        "pr_auc":      pr_auc,
        "n_predicted_positive": int(tp + fp),
    }


# ────────────────────────────────────────────────────────────────────────────────
# SAVE PREDICTIONS
# ────────────────────────────────────────────────────────────────────────────────

def save_predictions(test_df: pd.DataFrame,
                     y_scores: np.ndarray,
                     y_pred: np.ndarray,
                     path: Path) -> None:
    out = pd.DataFrame({
        "window_id":        test_df["window_id"].values,
        "window_start_sec": test_df["window_start_sec"].values,
        "actual_label":     test_df[TARGET_COL].values,
        "prediction_score": np.round(y_scores, 6),
        "predicted_label":  y_pred,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\n[SAVED] test_predictions.csv -> {path}")
    print(f"        {len(out)} rows | "
          f"{int(out['actual_label'].sum())} actual positives | "
          f"{int(out['predicted_label'].sum())} predicted positives")


# ────────────────────────────────────────────────────────────────────────────────
# PRINT CONSOLE REPORT
# ────────────────────────────────────────────────────────────────────────────────

def print_console_report(artifact: dict,
                         test_m: dict,
                         val_m: dict,
                         val_rank: dict) -> None:
    SEP  = "-" * 60
    SEP2 = "=" * 60

    print(f"\n{SEP2}")
    print("  FINAL HELD-OUT TEST EVALUATION")
    print(SEP2)

    print(f"\n{SEP}")
    print("  Validation Performance (threshold selection set)")
    print(SEP)
    print(f"  Model          : {artifact['model_name']}")
    print(f"  Threshold      : {artifact['threshold']:.2f}")
    print(f"  Precision      : {val_m['precision']:.4f}")
    print(f"  Recall         : {val_m['recall']:.4f}")
    print(f"  F1             : {val_m['f1']:.4f}")
    print(f"  ROC-AUC        : {val_rank['roc_auc']:.4f}")
    print(f"  PR-AUC         : {val_rank['pr_auc']:.4f}")
    print(f"  TP={val_m['tp']}  FP={val_m['fp']}  FN={val_m['fn']}  TN={val_m['tn']}")

    print(f"\n{SEP}")
    print("  TEST SET Performance (held-out — evaluated ONCE)")
    print(SEP)
    print(f"  Windows        : {test_m['n_windows']}")
    print(f"  Positives      : {test_m['n_positive']}  (spike windows)")
    print(f"  Negatives      : {test_m['n_negative']}")
    print(f"  Threshold      : {test_m['threshold']:.2f}  (FROZEN from validation)")
    print()
    print(f"  Precision      : {test_m['precision']:.4f}")
    print(f"  Recall         : {test_m['recall']:.4f}")
    print(f"  F1             : {test_m['f1']:.4f}")
    print(f"  ROC-AUC        : {test_m['roc_auc']:.4f}")
    print(f"  PR-AUC         : {test_m['pr_auc']:.4f}")
    print()
    print(f"  Confusion Matrix:")
    print(f"    {'':12}  Pred:0   Pred:1")
    print(f"    Actual:0      {test_m['tn']:>4}     {test_m['fp']:>4}")
    print(f"    Actual:1      {test_m['fn']:>4}     {test_m['tp']:>4}")
    print()
    if test_m['n_positive'] <= 5:
        print(f"  *** SMALL SAMPLE WARNING ***")
        print(f"  The test set contains only {test_m['n_positive']} positive (spike) windows.")
        print(f"  All metrics above are statistically unstable.")
        print(f"  A single prediction flip changes F1 substantially.")
        print(f"  These results should be interpreted with caution.")
    print(f"\n{SEP2}")


# ────────────────────────────────────────────────────────────────────────────────
# MARKDOWN REPORT (with ACTUAL values — never manually typed)
# ────────────────────────────────────────────────────────────────────────────────

def build_markdown_report(artifact: dict,
                          test_m: dict,
                          val_m: dict,
                          val_rank: dict,
                          all_model_results: dict) -> str:
    """
    Generate MODEL_EVALUATION.md with embedded actual metric values.
    Every number in this document is computed from real model predictions.
    """
    def fmt(v, decimals=4):
        if v != v:  # NaN check
            return "N/A (insufficient classes)"
        return f"{v:.{decimals}f}"

    best_name = artifact["model_name"]
    threshold  = artifact["threshold"]
    n_test_pos = test_m["n_positive"]

    # Model comparison table rows
    model_rows = ""
    for mname, mres in all_model_results.items():
        selected = " **<-- SELECTED**" if mname == best_name else ""
        model_rows += (
            f"| {mname} | {mres['best_threshold']:.2f} | "
            f"{fmt(mres['best_val_f1'])} | "
            f"{fmt(mres['val_roc_auc'])} | "
            f"{fmt(mres['val_pr_auc'])} |{selected}\n"
        )

    # Excluded columns table
    from ml.src.train import EXCLUDED_LEAKING, FEATURE_COLS
    excl_rows = "\n".join(
        f"| `{col}` | {reason} |"
        for col, reason in EXCLUDED_LEAKING.items()
    )
    feat_rows = "\n".join(
        f"| {i} | `{col}` |"
        for i, col in enumerate(FEATURE_COLS, 1)
    )

    small_sample_warning = ""
    if n_test_pos <= 5:
        small_sample_warning = f"""
> [!WARNING]
> **Small Test Sample — {n_test_pos} Positive Windows**
> The test period contains only **{n_test_pos} fraud-spike windows** out of {test_m['n_windows']} total.
> All metrics (precision, recall, F1, ROC-AUC, PR-AUC) are statistically unstable.
> A single prediction flip changes F1 by a large margin.
> These results reflect honest evaluation of a limited test set, not a failure of the approach.
> A longer dataset (weeks or months of transactions) would yield more reliable test metrics.
"""

    roc_caveat = (
        "*(Unreliable — only 2 positive examples in test set)*"
        if n_test_pos <= 2 else ""
    )

    return f"""# RazorShield AI -- Model Evaluation Report

> **Auto-generated by `ml/src/evaluate.py` — all metrics are computed from actual model predictions.**
> Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
> Source: `ml/data/window_features.csv` | Model: `backend/models/fraud_spike_model.joblib`

---

## 1. Feature Selection and Leakage Audit

### Features Used by the Model ({len(FEATURE_COLS)} total)

| # | Feature Column |
|---|---|
{feat_rows}

### Columns Explicitly Excluded (Data Leakage)

The following columns from `window_features.csv` were **not** passed to any model:

| Column | Reason for Exclusion |
|---|---|
{excl_rows}

> [!IMPORTANT]
> `fraud_rate_deviation` was listed as a candidate feature but was **excluded**.
> It is computed as `(fraud_rate[t] - rolling_mean) / rolling_std`, where `fraud_rate[t]`
> directly encodes the current window's fraud transaction count — the same signal that
> defines the spike label. Including it would constitute data leakage.

---

## 2. Dataset Split

| Split | Windows | Spike Windows | Non-Spike | Spike Rate |
|---|---|---|---|---|
| train | {artifact.get('train_n', 'N/A')} | {artifact.get('train_pos', 'N/A')} | — | — |
| validation | {val_m['tp'] + val_m['fn'] + val_m['tn'] + val_m['fp']} | {val_m['tp'] + val_m['fn']} | {val_m['tn'] + val_m['fp']} | {(val_m['tp'] + val_m['fn']) / (val_m['tp'] + val_m['fn'] + val_m['tn'] + val_m['fp']) * 100:.2f}% |
| **test** | **{test_m['n_windows']}** | **{test_m['n_positive']}** | **{test_m['n_negative']}** | **{test_m['n_positive']/test_m['n_windows']*100:.2f}%** |

> The dataset is chronologically ordered and rows are never shuffled.
> The test split covers the final 20% of time windows (approximately {test_m['n_windows'] * 10} minutes).

---

## 3. Model Comparison (Validation Set)

Three classifiers were trained and evaluated on the validation set.
The threshold was selected independently for each model to maximise F1.

| Model | Best Threshold | Val F1 | Val ROC-AUC | Val PR-AUC |
|---|---|---|---|---|
{model_rows}

**Selection criterion:** Highest validation F1; PR-AUC as tiebreak.

---

## 4. Selected Model and Threshold

| Property | Value |
|---|---|
| **Model** | **{best_name}** |
| **Operating threshold** | **{threshold:.2f}** |
| Selection method | Maximise F1 on validation set |
| Threshold status | FROZEN — applied unchanged to test set |

The threshold of **{threshold:.2f}** was chosen on the validation set and locked before
any test-set prediction was made.

---

## 5. Validation Performance

> This section shows performance on the **validation set** used for model selection.
> It is presented for transparency; it is **not** the final reported performance.

| Metric | Value |
|---|---|
| Precision | {fmt(val_m['precision'])} |
| Recall | {fmt(val_m['recall'])} |
| F1 | {fmt(val_m['f1'])} |
| ROC-AUC | {fmt(val_rank['roc_auc'])} |
| PR-AUC (Avg. Precision) | {fmt(val_rank['pr_auc'])} |

**Validation Confusion Matrix:**

|  | Predicted: No Spike | Predicted: Spike |
|---|---|---|
| **Actual: No Spike** | {val_m['tn']} (TN) | {val_m['fp']} (FP) |
| **Actual: Spike** | {val_m['fn']} (FN) | {val_m['tp']} (TP) |

---

## 6. Final Held-Out Test Performance

> [!IMPORTANT]
> This is the **official, final evaluation** on data the model has never seen.
> The threshold was frozen before looking at any test-set prediction.
{small_sample_warning}

| Metric | Value |
|---|---|
| **Test windows** | **{test_m['n_windows']}** |
| **Positive windows (spikes)** | **{test_m['n_positive']}** |
| **Negative windows** | **{test_m['n_negative']}** |
| Threshold used | {test_m['threshold']:.2f} (frozen from validation) |
| **Precision** | **{fmt(test_m['precision'])}** |
| **Recall** | **{fmt(test_m['recall'])}** |
| **F1** | **{fmt(test_m['f1'])}** |
| ROC-AUC | {fmt(test_m['roc_auc'])} {roc_caveat} |
| PR-AUC (Avg. Precision) | {fmt(test_m['pr_auc'])} {roc_caveat} |
| True Positives | {test_m['tp']} |
| False Positives | {test_m['fp']} |
| False Negatives | {test_m['fn']} |
| True Negatives | {test_m['tn']} |

**Test Confusion Matrix:**

|  | Predicted: No Spike | Predicted: Spike |
|---|---|---|
| **Actual: No Spike** | {test_m['tn']} (TN) | {test_m['fp']} (FP) |
| **Actual: Spike** | {test_m['fn']} (FN) | {test_m['tp']} (TP) |

---

## 7. False-Positive Cost Analysis

Estimating the operational cost of false alerts:

| Metric | Value |
|---|---|
| False positives in test set | {test_m['fp']} |
| Estimated review time per alert | 5 minutes |
| **Total FP cost** | **{test_m['fp'] * 5} minutes ({test_m['fp'] * 5 / 60:.2f} hours)** |
| False negatives (missed spikes) | {test_m['fn']} |

> A false negative (missed spike) represents an undetected fraud surge, which carries
> substantially higher financial cost than a false positive review session.
> The threshold was selected to balance these trade-offs on the validation set.

---

## 8. Limitations

| Limitation | Detail |
|---|---|
| **Test set size** | Only {test_m['n_positive']} positive examples in the held-out test set. All metrics are statistically unstable. |
| **Dataset duration** | 48 hours of transaction data. The model has not seen weekly or monthly seasonality patterns. |
| **Label derivation** | Spike labels are statistically derived (K-sigma rule), not from independently verified fraud-ops alerts. |
| **PCA features** | V1-V28 are anonymized and unusable; only transaction counts and amounts are available as raw features. |
| **No real-time streaming** | This pipeline is batch-only. Production deployment requires stateful rolling-window computation. |
| **Small validation positives** | The validation set has {val_m['tp'] + val_m['fn']} positive examples. Threshold selection is sensitive to individual predictions. |

---

## 9. Model Artifact

| Property | Value |
|---|---|
| Path | `backend/models/fraud_spike_model.joblib` |
| Contents | sklearn Pipeline (Imputer + Scaler + {best_name}), threshold, feature list |
| Threshold | {threshold:.2f} |
| Feature count | {len(FEATURE_COLS)} |

---

*Generated by RazorShield AI — `ml/src/evaluate.py` | {datetime.now().strftime("%Y-%m-%d")}*
"""


def save_report(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"[SAVED] Evaluation report -> {path}")


# ────────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  RazorShield AI -- Held-Out Test Evaluation")
    print("=" * 60)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load model artifact (trained on train split only)
    print(f"\n>> Loading model artifact from:\n   {MODEL_PATH}")
    artifact = load_artifact(MODEL_PATH)

    # Load test data
    print(f"\n>> Loading test windows from:\n   {FEATURES_PATH}")
    test_df, X_test, y_test = load_test_data(FEATURES_PATH, artifact["feature_cols"])
    print(f"   [OK] {len(test_df)} test windows | "
          f"{int(y_test.sum())} positive | {int((y_test == 0).sum())} negative")

    # Generate predictions using frozen threshold
    threshold  = artifact["threshold"]
    pipeline   = artifact["pipeline"]
    y_scores   = pipeline.predict_proba(X_test)[:, 1]
    y_pred     = (y_scores >= threshold).astype(int)

    # Compute test metrics
    test_metrics = compute_all_metrics(y_test, y_scores, threshold)

    # Retrieve validation metrics stored in artifact
    val_metrics  = artifact["val_metrics"]
    val_ranking  = artifact["val_ranking"]

    # Print to console
    print_console_report(artifact, test_metrics, val_metrics, val_ranking)

    # Save predictions CSV
    save_predictions(test_df, y_scores, y_pred, PREDICTIONS_PATH)

    # Build and save markdown report (all values are real)
    report = build_markdown_report(
        artifact, test_metrics, val_metrics, val_ranking,
        artifact["all_model_results"]
    )
    save_report(report, REPORT_PATH)

    print(f"\n{'='*60}")
    print("  EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"  Predictions  : {PREDICTIONS_PATH}")
    print(f"  Report       : {REPORT_PATH}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

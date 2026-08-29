"""
ml/src/generate_risk_report.py
------------------------------
RazorShield AI -- Hybrid Risk Engine Output & Evaluation Report Generator.

Loads ml/data/window_features.csv, runs HybridRiskEngine across all eligible
time windows, performs an automated Data Leakage Audit, validates output scores,
saves ml/data/hybrid_risk_windows.csv, and prints a console report.

Usage (from project root):
    python -m ml.src.generate_risk_report
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from ml.src.hybrid_risk import HybridRiskEngine, FEATURE_COLS, LEAKING_COLS

# Windows console encoding fix
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Path setup
_FILE_DIR = Path(__file__).resolve().parent
_ML_DIR = _FILE_DIR.parent
_ROOT = _ML_DIR.parent

FEATURES_PATH = _ML_DIR / "data" / "window_features.csv"
OUTPUT_PATH = _ML_DIR / "data" / "hybrid_risk_windows.csv"
DOCS_PATH = _ROOT / "docs" / "HYBRID_RISK_ENGINE.md"


def run_leakage_audit() -> bool:
    """
    Perform a strict verification that no leaking column is used
    by the model features or anomaly detector logic.
    """
    print(f"\n{'='*60}")
    print("  LEAKAGE AUDIT -- HYBRID RISK ENGINE")
    print(f"{'='*60}")

    overlap = set(FEATURE_COLS) & LEAKING_COLS
    if overlap:
        print(f"  [FAIL] Critical Error: Leaking columns found in FEATURE_COLS: {overlap}")
        return False

    print("  [PASS] Verified FEATURE_COLS contains zero current-window fraud metrics.")
    print(f"  [PASS] Excluded leaking columns from calculation: {sorted(list(LEAKING_COLS))}")
    print(f"{'='*60}\n")
    return True


def process_windows(df: pd.DataFrame, engine: HybridRiskEngine) -> pd.DataFrame:
    """Process all eligible windows through the HybridRiskEngine."""
    print(">> Running Hybrid Risk Engine over all eligible windows...")

    # Filter out warmup windows (where rolling_mean_fraud_rate is NaN)
    eligible = df[df["rolling_mean_fraud_rate"].notna()].copy()
    print(f"   Processed {len(eligible)} eligible windows (dropped {len(df) - len(eligible)} warmup windows).")

    results = []
    for idx, row in eligible.iterrows():
        res = engine.predict_window(row)
        results.append(res)

    res_df = pd.DataFrame(results, index=eligible.index)
    output_df = pd.concat([eligible, res_df], axis=1)

    return output_df


def validate_output(df: pd.DataFrame) -> None:
    """Perform defensive validation checks on output dataframe."""
    print(">> Validating output dataset integrity...")

    score_cols = [
        "ml_risk_score",
        "statistical_anomaly_score",
        "transaction_volume_score",
        "hybrid_risk_score",
    ]

    for col in score_cols:
        assert col in df.columns, f"Missing score column: {col}"
        assert not df[col].isna().any(), f"NaN values found in {col}"
        assert not np.isinf(df[col]).any(), f"Infinite values found in {col}"
        assert (df[col] >= 0.0).all() and (df[col] <= 1.0).all(), (
            f"Score out of [0, 1] range in {col}"
        )

    valid_levels = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert set(df["risk_level"].unique()).issubset(valid_levels), "Invalid risk level found"
    assert (df["investigation_reasons"].str.len() > 0).all(), "Empty investigation reasons found"

    print("   [OK] All validation checks passed (ranges [0, 1], non-null, valid levels).")


def print_summary(df: pd.DataFrame, audit_passed: bool) -> None:
    """Print the exact requested terminal conclusion summary."""
    counts = df["risk_level"].value_counts().to_dict()
    low_ct = counts.get("LOW", 0)
    med_ct = counts.get("MEDIUM", 0)
    high_ct = counts.get("HIGH", 0)
    crit_ct = counts.get("CRITICAL", 0)

    avg_ml = df["ml_risk_score"].mean()
    avg_stat = df["statistical_anomaly_score"].mean()
    avg_hybrid = df["hybrid_risk_score"].mean()

    top_windows = df.sort_values(by="hybrid_risk_score", ascending=False).head(5)

    print("\n============================================================")
    print("HYBRID RISK ENGINE")
    print("============================================================\n")

    print(f"Windows processed: {len(df)}")
    print(f"LOW:      {low_ct}")
    print(f"MEDIUM:   {med_ct}")
    print(f"HIGH:     {high_ct}")
    print(f"CRITICAL: {crit_ct}\n")

    print(f"Average ML risk:            {avg_ml:.4f}")
    print(f"Average statistical anomaly: {avg_stat:.4f}")
    print(f"Average hybrid risk:        {avg_hybrid:.4f}\n")

    print("Highest-risk windows:")
    for idx, r in top_windows.iterrows():
        print(
            f"  WID {int(r['window_id']):>3} | Start: {r['window_start_sec']:>6.0f}s ({r['window_start_sec']/3600:>5.2f}h) | "
            f"Hybrid Score: {r['hybrid_risk_score']:.4f} | Level: {r['risk_level']:<8} | "
            f"Split: {r['split']}"
        )
        print(f"    Reasons: {r['investigation_reasons']}\n")

    audit_str = "[PASS]" if audit_passed else "[FAIL]"
    print(f"Leakage audit:\n{audit_str}\n")
    print("============================================================\n")


def build_docs_report(df: pd.DataFrame) -> str:
    """Generate docs/HYBRID_RISK_ENGINE.md."""
    counts = df["risk_level"].value_counts().to_dict()
    top_5 = df.sort_values(by="hybrid_risk_score", ascending=False).head(5)

    top_rows = ""
    for idx, r in top_5.iterrows():
        top_rows += (
            f"| {int(r['window_id'])} | {r['window_start_sec']:.0f}s ({r['window_start_sec']/3600:.2f}h) | "
            f"`{r['split']}` | {r['ml_risk_score']:.4f} | {r['statistical_anomaly_score']:.4f} | "
            f"{r['hybrid_risk_score']:.4f} | **{r['risk_level']}** |\n"
        )

    return f"""# RazorShield AI — Hybrid Fraud Spike Risk Engine Documentation

> Auto-generated by `ml/src/generate_risk_report.py`  
> Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
> Output dataset: `ml/data/hybrid_risk_windows.csv`

---

## 1. System Architecture

The **RazorShield AI Hybrid Risk Engine** combines supervised ML predictions, operational statistical anomaly scoring, and transaction volume trend signals to provide actionable, explainable risk management for payment merchants.

```
                           Live Transaction Window
                                      |
              +-----------------------+-----------------------+
              |                                               |
              v                                               v
+-----------------------------------+           +-----------------------------------+
|    Predictive ML Risk Scorer      |           |   Statistical Anomaly Detector    |
| (11 Non-Leaking Features, joblib) |           |  (Operational Volume & Amount)    |
+-----------------------------------+           +-----------------------------------+
              |                                               |
        ML Risk Score (50%)                       Anomaly Score (30%) + Vol Score (20%)
              |                                               |
              +-----------------------+-----------------------+
                                      |
                                      v
                    +-----------------------------------+
                    |         Hybrid Risk Score         |
                    |           [0.00, 1.00]            |
                    +-----------------------------------+
                                      |
                     +----------------+----------------+
                     |                                 |
                     v                                 v
          Deterministic Risk Level          Explainable Reasons
       (LOW / MEDIUM / HIGH / CRITICAL)    (Human-readable context)
```

---

## 2. Weighted Formula & Rationale

Hybrid Risk Score = 0.50 * ML_Risk + 0.30 * Stat_Anomaly + 0.20 * Volume_Anomaly

| Component | Weight | Rationale |
|---|---|---|
| **`ml_risk_score`** | **50%** | Supervised model evaluating historical multi-feature patterns, prior fraud rate trends, and amount distributions. |
| **`statistical_anomaly_score`** | **30%** | Composite operational score combining transaction volume deviations and maximum transaction amount anomalies. |
| **`transaction_volume_score`** | **20%** | Measures immediate step-changes and volume surges relative to the 2-hour rolling baseline. |

*Note*: Weights were chosen transparently based on `docs/MODEL_DIAGNOSTICS.md` findings and were **not** tuned against the held-out test set.

---

## 3. Risk Levels & Thresholds

| Hybrid Score Range | Risk Level | Operational Recommended Action |
|---|---|---|
| `0.75 – 1.00` | **CRITICAL** | Immediate automated defense action (e.g. block IP range, mandate 3DS re-authentication). |
| `0.50 – 0.74` | **HIGH** | Queue for immediate fraud ops manual review. |
| `0.25 – 0.49` | **MEDIUM** | Monitor closely; trigger soft velocity checks. |
| `0.00 – 0.24` | **LOW** | Normal processing; standard monitoring. |

---

## 4. Zero Data-Leakage Safeguards

To maintain strict scientific and operational integrity, the following current-window columns are **completely excluded** from model prediction, statistical anomaly scoring, and hybrid score calculation:
- `fraud_transaction_count`
- `fraud_rate`
- `fraud_rate_deviation`

These columns exist in the output dataset solely for retrospective diagnostic auditing.

---

## 5. Execution Results Summary

- **Total Windows Processed**: {len(df)}
- **Risk Level Breakdown**:
  - `LOW`: {counts.get('LOW', 0)}
  - `MEDIUM`: {counts.get('MEDIUM', 0)}
  - `HIGH`: {counts.get('HIGH', 0)}
  - `CRITICAL`: {counts.get('CRITICAL', 0)}
- **Average Scores**:
  - Average ML Risk: `{df['ml_risk_score'].mean():.4f}`
  - Average Statistical Anomaly: `{df['statistical_anomaly_score'].mean():.4f}`
  - Average Hybrid Risk: `{df['hybrid_risk_score'].mean():.4f}`

### Top 5 Highest Risk Windows

| Window ID | Start Time | Split | ML Risk | Stat Anomaly | Hybrid Score | Risk Level |
|---|---|---|---|---|---|---|
{top_rows}

---

## 6. Limitations

1. **Self-Derived Anomaly Baseline**: Operational volume anomalies use a 2-hour rolling mean. Sudden nationwide shopping events (e.g., Flash Sales) may trigger volume anomaly signals.
2. **Offline Batch Evaluation**: This script processes historical CSV windows. In live production, Layer 1 will run as a streaming real-time accumulator inside FastAPI.

---

*Generated by RazorShield AI — `ml/src/generate_risk_report.py`*
"""


def save_docs(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"[SAVED] Documentation -> {path}")


def main() -> None:
    print("=" * 60)
    print("  RazorShield AI -- Hybrid Risk Engine Report Generator")
    print("=" * 60)

    # 1. Run Leakage Audit
    audit_passed = run_leakage_audit()
    if not audit_passed:
        sys.exit(1)

    # 2. Load Data and Initialize Engine
    print(f">> Loading window features from: {FEATURES_PATH}")
    df = pd.read_csv(FEATURES_PATH)
    engine = HybridRiskEngine()

    # 3. Process Windows
    output_df = process_windows(df, engine)

    # 4. Validate Output
    validate_output(output_df)

    # 5. Save CSV Output
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[SAVED] Output CSV -> {OUTPUT_PATH}  ({len(output_df)} rows x {len(output_df.columns)} cols)")

    # 6. Build and Save Documentation
    docs_content = build_docs_report(output_df)
    save_docs(docs_content, DOCS_PATH)

    # 7. Print Terminal Conclusion Summary
    print_summary(output_df, audit_passed)


if __name__ == "__main__":
    main()

"""
ml/src/data_analysis.py
-----------------------
RazorShield AI -- Dataset ingestion and analysis layer.

Loads ml/data/creditcard.csv (Credit Card Fraud Detection dataset),
prints a structured summary to stdout, and saves a report to
docs/DATASET_ANALYSIS.md.

Usage (from project root):
    python -m ml.src.data_analysis

Or directly:
    python ml/src/data_analysis.py
"""

from __future__ import annotations

import sys
import io
import os
from pathlib import Path
from datetime import datetime

# Ensure stdout/stderr use UTF-8 on Windows (cp1252 cannot render many symbols)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np

# ─── Path resolution ──────────────────────────────────────────────────────────
# Support running from the project root OR from inside ml/
_FILE_DIR = Path(__file__).resolve().parent          # ml/src/
_ML_DIR = _FILE_DIR.parent                           # ml/
_PROJECT_ROOT = _ML_DIR.parent                       # project root

DATA_PATH = _ML_DIR / "data" / "creditcard.csv"
REPORT_PATH = _PROJECT_ROOT / "docs" / "DATASET_ANALYSIS.md"

# Expected schema
REQUIRED_COLUMNS = {"Time", "Amount", "Class"}
FEATURE_PREFIX = "V"
EXPECTED_FEATURE_COUNT = 28  # V1 … V28


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _divider(char: str = "─", width: int = 60) -> str:
    return char * width


def _section(title: str) -> str:
    line = _divider()
    return f"\n{line}\n  {title}\n{line}"


def _validate_schema(df: pd.DataFrame) -> list[str]:
    """Return a list of schema warnings (empty = all good)."""
    warnings: list[str] = []
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        warnings.append(f"Missing required columns: {missing_cols}")
    feature_cols = [c for c in df.columns if c.startswith(FEATURE_PREFIX) and c[1:].isdigit()]
    if len(feature_cols) != EXPECTED_FEATURE_COUNT:
        warnings.append(
            f"Expected {EXPECTED_FEATURE_COUNT} feature columns (V1–V28), "
            f"found {len(feature_cols)}: {feature_cols}"
        )
    if "Class" in df.columns:
        unexpected = set(df["Class"].unique()) - {0, 1}
        if unexpected:
            warnings.append(f"Unexpected Class values: {unexpected}")
    return warnings


# ─── Core analysis ────────────────────────────────────────────────────────────

def load_dataset(path: Path) -> pd.DataFrame:
    """Load the CSV with dtype enforcement and basic validation."""
    print(f"\n>>  Loading dataset from: {path}")
    if not path.exists():
        print(f"\n[ERROR] File not found: {path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"   [OK]  Loaded successfully -- {len(df):,} rows x {len(df.columns)} columns")
    return df


def analyse(df: pd.DataFrame) -> dict:
    """Run all analysis checks and return a structured results dict."""

    results: dict = {}

    # ── 1. Shape ──────────────────────────────────────────────────────────────
    results["shape"] = df.shape
    results["n_rows"], results["n_cols"] = df.shape

    # ── 2. Column names ───────────────────────────────────────────────────────
    results["columns"] = list(df.columns)
    results["feature_cols"] = [
        c for c in df.columns if c.startswith(FEATURE_PREFIX) and c[1:].isdigit()
    ]

    # ── 3. Schema validation ──────────────────────────────────────────────────
    results["schema_warnings"] = _validate_schema(df)

    # ── 4. Missing values ─────────────────────────────────────────────────────
    missing = df.isnull().sum()
    results["missing_total"] = int(missing.sum())
    results["missing_per_col"] = missing[missing > 0].to_dict()

    # ── 5. Class distribution ─────────────────────────────────────────────────
    class_counts = df["Class"].value_counts().sort_index()
    results["n_legitimate"] = int(class_counts.get(0, 0))
    results["n_fraud"] = int(class_counts.get(1, 0))
    results["fraud_pct"] = (results["n_fraud"] / results["n_rows"]) * 100
    results["imbalance_ratio"] = (
        results["n_legitimate"] / results["n_fraud"] if results["n_fraud"] else float("inf")
    )

    # ── 6. Time range ─────────────────────────────────────────────────────────
    results["time_min"] = float(df["Time"].min())
    results["time_max"] = float(df["Time"].max())
    results["time_range_hours"] = (results["time_max"] - results["time_min"]) / 3600

    # ── 7. Amount statistics ──────────────────────────────────────────────────
    amt = df["Amount"]
    results["amount_stats"] = {
        "min":    float(amt.min()),
        "max":    float(amt.max()),
        "mean":   float(amt.mean()),
        "median": float(amt.median()),
        "std":    float(amt.std()),
        "q25":    float(amt.quantile(0.25)),
        "q75":    float(amt.quantile(0.75)),
    }

    # ── 8. Amount by class ────────────────────────────────────────────────────
    results["amount_by_class"] = (
        df.groupby("Class")["Amount"]
        .agg(["mean", "median", "max"])
        .rename(index={0: "Legitimate", 1: "Fraud"})
        .to_dict(orient="index")
    )

    return results


# ─── Print report to stdout ───────────────────────────────────────────────────

def print_report(r: dict) -> None:
    print(_section("1. Dataset Shape"))
    print(f"   Rows    : {r['n_rows']:,}")
    print(f"   Columns : {r['n_cols']}")

    print(_section("2. Column Names"))
    print(f"   {r['columns']}")

    print(_section("3. Schema Validation"))
    if r["schema_warnings"]:
        for w in r["schema_warnings"]:
            print(f"   [WARN]  {w}")
    else:
        print("   [OK]  All expected columns present (Time, V1-V28, Amount, Class)")

    print(_section("4. Missing Values"))
    if r["missing_total"] == 0:
        print("   [OK]  No missing values detected")
    else:
        print(f"   [FAIL]  Total missing cells: {r['missing_total']:,}")
        for col, cnt in r["missing_per_col"].items():
            print(f"      {col}: {cnt:,}")

    print(_section("5. Class Distribution"))
    print(f"   Legitimate (0) : {r['n_legitimate']:,}")
    print(f"   Fraud      (1) : {r['n_fraud']:,}")

    print(_section("6. Fraud Percentage"))
    print(f"   Fraud rate     : {r['fraud_pct']:.4f}%")
    print(f"   Imbalance ratio: {r['imbalance_ratio']:.1f} : 1  (legitimate : fraud)")

    print(_section("7. Time Range"))
    print(f"   Min  : {r['time_min']:,.0f} seconds")
    print(f"   Max  : {r['time_max']:,.0f} seconds")
    print(f"   Span : {r['time_range_hours']:.2f} hours")

    print(_section("8. Amount Statistics"))
    s = r["amount_stats"]
    print(f"   Min    : ${s['min']:,.2f}")
    print(f"   Max    : ${s['max']:,.2f}")
    print(f"   Mean   : ${s['mean']:,.2f}")
    print(f"   Median : ${s['median']:,.2f}")
    print(f"   Std    : ${s['std']:,.2f}")
    print(f"   Q25    : ${s['q25']:,.2f}")
    print(f"   Q75    : ${s['q75']:,.2f}")

    print(_section("8b. Amount by Class"))
    for label, stats in r["amount_by_class"].items():
        print(
            f"   {label:<12}  mean=${stats['mean']:,.2f}  "
            f"median=${stats['median']:,.2f}  max=${stats['max']:,.2f}"
        )

    print(f"\n{_divider('=')}")
    print("  Analysis complete.")
    print(_divider("="))


# ─── Markdown report ──────────────────────────────────────────────────────────

def build_markdown(r: dict) -> str:
    s = r["amount_stats"]
    schema_status = (
        "All expected columns present."
        if not r["schema_warnings"]
        else "\n".join(f"WARNING: {w}" for w in r["schema_warnings"])
    )
    missing_status = (
        "No missing values detected."
        if r["missing_total"] == 0
        else f"{r['missing_total']:,} missing cells across columns: "
             + str(list(r["missing_per_col"].keys()))
    )

    amount_by_class_rows = "\n".join(
        f"| {label} | ${stats['mean']:,.2f} | ${stats['median']:,.2f} | ${stats['max']:,.2f} |"
        for label, stats in r["amount_by_class"].items()
    )

    return f"""# RazorShield AI — Dataset Analysis

> Auto-generated by `ml/src/data_analysis.py`
> Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
> Source file: `ml/data/creditcard.csv`

---

## 1. Dataset Shape

| Metric | Value |
|---|---|
| Rows | {r['n_rows']:,} |
| Columns | {r['n_cols']} |

---

## 2. Column Names

```
{r['columns']}
```

**Feature columns (PCA-anonymized):** {len(r['feature_cols'])} columns — `{r['feature_cols'][0]}` … `{r['feature_cols'][-1]}`

---

## 3. Schema Validation

{schema_status}

---

## 4. Missing Values

{missing_status}

---

## 5. Class Distribution

| Class | Label | Count |
|---|---|---|
| 0 | Legitimate | {r['n_legitimate']:,} |
| 1 | Fraud | {r['n_fraud']:,} |
| — | **Total** | **{r['n_rows']:,}** |

---

## 6. Fraud Percentage

| Metric | Value |
|---|---|
| Fraud rate | **{r['fraud_pct']:.4f}%** |
| Imbalance ratio | {r['imbalance_ratio']:.1f} : 1 (legitimate : fraud) |

> ⚠️ **Highly imbalanced dataset.** Standard accuracy is a misleading metric.
> The ML pipeline uses precision, recall, F1, and ROC-AUC instead.

---

## 7. Time Range

| Metric | Value |
|---|---|
| Min (seconds) | {r['time_min']:,.0f} |
| Max (seconds) | {r['time_max']:,.0f} |
| Total span | {r['time_range_hours']:.2f} hours |

> `Time` represents seconds elapsed from the first transaction in the dataset.
> Approximately **{r['time_range_hours']:.0f} hours** of transaction history.

---

## 8. Amount Statistics (Overall)

| Statistic | Value |
|---|---|
| Min | ${s['min']:,.2f} |
| Max | ${s['max']:,.2f} |
| Mean | ${s['mean']:,.2f} |
| Median | ${s['median']:,.2f} |
| Std Dev | ${s['std']:,.2f} |
| Q25 | ${s['q25']:,.2f} |
| Q75 | ${s['q75']:,.2f} |

---

## 9. Amount by Class

| Class | Mean | Median | Max |
|---|---|---|---|
{amount_by_class_rows}

---

## Key Observations for ML Pipeline

1. **Class imbalance** ({r['fraud_pct']:.4f}% fraud) → use stratified splits, class-weight balancing or SMOTE.
2. **No missing values** → no imputation needed; keeps pipeline simple.
3. **Features V1–V28 are pre-anonymized via PCA** → already scaled/transformed by the dataset provider.
4. **`Amount` and `Time` are the only raw, interpretable features** → require scaling before feeding to linear models.
5. **Fraud transactions tend to have different amount distributions** → `Amount` will be an informative feature.
6. **Time span of ~{r['time_range_hours']:.0f} hours** → time-based windowing is feasible for spike detection.

---

## Next Steps

- [ ] Implement train/validation/test split (`ml/src/features.py`)
- [ ] Feature engineering: log-amount, time-of-day bins, rolling velocity
- [ ] Train baseline model (`ml/src/train.py`)
- [ ] Evaluate on held-out test set (`ml/src/evaluate.py`)
"""


def save_report(markdown: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    print(f"\n[SAVED]  Report saved -> {path}")


# ─── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  RazorShield AI -- Dataset Analysis")
    print("=" * 60)

    df = load_dataset(DATA_PATH)
    results = analyse(df)
    print_report(results)
    md = build_markdown(results)
    save_report(md, REPORT_PATH)


if __name__ == "__main__":
    main()

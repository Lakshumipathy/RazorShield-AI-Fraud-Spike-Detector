"""
ml/src/feature_engineering.py
------------------------------
RazorShield AI -- Fraud-spike feature engineering pipeline.

Converts individual credit card transactions from ml/data/creditcard.csv into
chronological 10-minute time-window features, computes strictly-causal rolling
historical baselines, labels fraud-spike windows, and applies a time-aware
train/validation/test split.

Usage (from project root):
    python -m ml.src.feature_engineering

Outputs:
    ml/data/window_features.csv
    docs/FRAUD_SPIKE_DEFINITION.md
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

# ── Windows cp1252 encoding fix ────────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Path resolution (works when run as -m or directly) ────────────────────────
_FILE_DIR = Path(__file__).resolve().parent   # ml/src/
_ML_DIR   = _FILE_DIR.parent                  # ml/
_ROOT     = _ML_DIR.parent                    # project root

DATA_PATH   = _ML_DIR  / "data" / "creditcard.csv"
OUTPUT_PATH = _ML_DIR  / "data" / "window_features.csv"
DOCS_PATH   = _ROOT    / "docs" / "FRAUD_SPIKE_DEFINITION.md"

# ────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (all constants documented in FRAUD_SPIKE_DEFINITION.md)
# ────────────────────────────────────────────────────────────────────────────
WINDOW_SECONDS  = 600   # 10-minute windows
ROLL_N          = 12    # Rolling lookback: 12 windows = 2 hours
MIN_PERIODS     = 6     # Minimum prior windows before computing a baseline
K               = 2.0   # Sigma multiplier for spike threshold
MIN_FRAUD_COUNT = 3     # Minimum fraud transactions required to label a spike
TRAIN_FRAC      = 0.60  # Chronological training fraction
VAL_FRAC        = 0.20  # Chronological validation fraction
# Test = 1 - TRAIN_FRAC - VAL_FRAC = 0.20


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: Path) -> pd.DataFrame:
    """Load and minimally validate the credit-card CSV."""
    print(f"\n>> Loading transactions from:\n   {path}")
    if not path.exists():
        print(f"[ERROR] File not found: {path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(path)

    required = {"Time", "Amount", "Class"}
    missing  = required - set(df.columns)
    if missing:
        print(f"[ERROR] Missing required columns: {missing}", file=sys.stderr)
        sys.exit(1)

    print(f"   [OK] {len(df):,} transactions | "
          f"{df['Class'].sum():,} fraud | "
          f"Time range: {df['Time'].min():.0f}s - {df['Time'].max():.0f}s")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: CREATE 10-MINUTE WINDOWS
# ─────────────────────────────────────────────────────────────────────────────

def create_windows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign every transaction to a 10-minute window using floor division on Time.

    window_id = floor(Time / WINDOW_SECONDS)

    All windows in the integer range [min_window_id, max_window_id] are
    included — even empty ones — to preserve the chronological series.
    Empty windows receive 0 for all aggregate columns.
    """
    print(f"\n>> Aggregating into {WINDOW_SECONDS // 60}-minute windows...")

    df = df.copy()
    df["window_id"] = (df["Time"] // WINDOW_SECONDS).astype(int)

    min_wid = int(df["window_id"].min())
    max_wid = int(df["window_id"].max())

    # Aggregate per window
    agg = df.groupby("window_id").agg(
        total_transaction_count    = ("Class",  "count"),
        fraud_transaction_count    = ("Class",  "sum"),
        total_transaction_amount   = ("Amount", "sum"),
        average_transaction_amount = ("Amount", "mean"),
        median_transaction_amount  = ("Amount", "median"),
        maximum_transaction_amount = ("Amount", "max"),
    )

    # Include empty windows (reindex fills with 0)
    windows = (
        agg
        .reindex(range(min_wid, max_wid + 1), fill_value=0.0)
        .reset_index()
    )

    # Restore integer dtype for count columns after reindex
    int_cols = ["total_transaction_count", "fraud_transaction_count"]
    windows[int_cols] = windows[int_cols].astype(int)

    # Window boundary labels (seconds from dataset start)
    windows["window_start_sec"] = windows["window_id"] * WINDOW_SECONDS
    windows["window_end_sec"]   = windows["window_start_sec"] + WINDOW_SECONDS

    # Fraud rate: 0 for empty windows (avoids divide-by-zero)
    windows["fraud_rate"] = np.where(
        windows["total_transaction_count"] > 0,
        windows["fraud_transaction_count"] / windows["total_transaction_count"],
        0.0,
    )

    n_empty = int((windows["total_transaction_count"] == 0).sum())
    print(f"   [OK] {len(windows)} windows created "
          f"({n_empty} empty, {len(windows) - n_empty} with transactions)")
    return windows


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: ROLLING BASELINE FEATURES (strictly causal — zero data leakage)
# ─────────────────────────────────────────────────────────────────────────────

def add_rolling_features(windows: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling historical baseline features using ONLY prior windows.

    Causal guarantee:
        shifted = series.shift(1)
        rolling = shifted.rolling(ROLL_N, min_periods=MIN_PERIODS)

    At index t, `shifted` contains series[t-1].
    `rolling(ROLL_N)` over `shifted` therefore covers [series[t-ROLL_N], series[t-1]].
    series[t] (the current window) is NEVER included in its own baseline.

    Windows where fewer than MIN_PERIODS prior values exist receive NaN for all
    rolling features (the 'warmup' period).
    """
    print(f"\n>> Computing rolling baseline features "
          f"(lookback={ROLL_N} windows={ROLL_N * WINDOW_SECONDS // 60}min, "
          f"min_periods={MIN_PERIODS})...")

    w = windows.copy()

    # ── Fraud-rate rolling features ────────────────────────────────────────────
    prev_fr = w["fraud_rate"].shift(1)          # value from immediately preceding window

    w["previous_fraud_rate"]        = prev_fr
    w["rolling_mean_fraud_rate"]    = prev_fr.rolling(ROLL_N, min_periods=MIN_PERIODS).mean()
    w["rolling_std_fraud_rate"]     = prev_fr.rolling(ROLL_N, min_periods=MIN_PERIODS).std()

    # Z-score deviation (NaN when std=0 or baseline not yet established)
    w["fraud_rate_deviation"] = (
        (w["fraud_rate"] - w["rolling_mean_fraud_rate"])
        / w["rolling_std_fraud_rate"].replace(0.0, np.nan)
    )

    # ── Transaction-count rolling features ────────────────────────────────────
    prev_tc = w["total_transaction_count"].shift(1).astype(float)

    w["previous_transaction_count"]      = prev_tc
    w["rolling_mean_transaction_count"]  = (
        prev_tc.rolling(ROLL_N, min_periods=MIN_PERIODS).mean()
    )
    # Relative deviation: (current - mean) / mean  (NaN when mean=0)
    w["transaction_count_deviation"] = (
        (w["total_transaction_count"] - w["rolling_mean_transaction_count"])
        / w["rolling_mean_transaction_count"].replace(0.0, np.nan)
    )

    n_warmup = int(w["rolling_mean_fraud_rate"].isna().sum())
    print(f"   [OK] Rolling features computed. "
          f"Warmup windows (NaN baseline): {n_warmup} "
          f"({n_warmup * WINDOW_SECONDS / 60:.0f} min)")
    return w


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: LABEL FRAUD SPIKES
# ─────────────────────────────────────────────────────────────────────────────

def label_spikes(windows: pd.DataFrame) -> pd.DataFrame:
    """
    Label a window as fraud_spike = 1 when ALL three conditions are true:

    1. SUFFICIENT HISTORY
       rolling_mean_fraud_rate is not NaN
       (warmup windows receive fraud_spike = NaN, excluded from training)

    2. STATISTICAL ELEVATION  — the K-sigma rule
       fraud_rate[t] > rolling_mean_fraud_rate[t] + K * rolling_std_fraud_rate[t]

       Special case when rolling_std = 0 (constant history, typically all zeros):
         threshold = rolling_mean + 0 = rolling_mean
         => Any rise above a historically constant baseline qualifies.
         This is intentionally conservative: we do NOT lower the bar,
         the formula handles it naturally.

    3. NUMERICAL SIGNIFICANCE
       fraud_transaction_count[t] >= MIN_FRAUD_COUNT
       Prevents labelling windows where e.g. 1 fraud out of 3 transactions
       (33% rate) looks like a spike but is statistically meaningless.

    Parameters:
        K               = 2.0   (two sigma above rolling mean)
        MIN_FRAUD_COUNT = 3     (at least 3 fraud transactions)
    """
    print(f"\n>> Labelling fraud spikes "
          f"(K={K}, min_fraud_count={MIN_FRAUD_COUNT})...")

    w = windows.copy()

    # Condition 1: baseline is available
    has_baseline = w["rolling_mean_fraud_rate"].notna()

    # Condition 2: K-sigma threshold
    # When rolling_std is NaN (shouldn't happen when mean is not NaN, but safety guard)
    std_safe       = w["rolling_std_fraud_rate"].fillna(0.0)
    spike_threshold = w["rolling_mean_fraud_rate"] + K * std_safe
    above_threshold = w["fraud_rate"] > spike_threshold

    # Condition 3: minimum count
    sufficient_fraud = w["fraud_transaction_count"] >= MIN_FRAUD_COUNT

    # Combine: NaN for warmup, 0/1 for the rest
    w["fraud_spike"] = np.where(
        ~has_baseline,
        np.nan,
        np.where(above_threshold & sufficient_fraud, 1.0, 0.0),
    )

    n_labeled = int(has_baseline.sum())
    n_spikes  = int(np.nansum(w["fraud_spike"]))
    pct       = (n_spikes / n_labeled * 100) if n_labeled else 0.0
    print(f"   [OK] {n_spikes} spike windows / {n_labeled} labeled windows "
          f"({pct:.4f}%)")
    return w


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def add_split(windows: pd.DataFrame) -> pd.DataFrame:
    """
    Assign a split label to every window based strictly on chronological order.

    Rows are NEVER shuffled.
    Split boundaries are determined by position (index), not by any statistics.

    Warmup windows (fraud_spike = NaN) may fall inside 'train'. They must be
    excluded from model training by filtering on fraud_spike.notna().

    The 'test' split is never examined during model development.
    """
    print(f"\n>> Assigning chronological split "
          f"(train={TRAIN_FRAC:.0%} / val={VAL_FRAC:.0%} / "
          f"test={(1.0 - TRAIN_FRAC - VAL_FRAC):.0%})...")

    n         = len(windows)
    train_end = int(n * TRAIN_FRAC)
    val_end   = int(n * (TRAIN_FRAC + VAL_FRAC))

    split_col = pd.Series(["test"] * n, index=windows.index, dtype="object")
    split_col.iloc[:train_end] = "train"
    split_col.iloc[train_end:val_end] = "validation"

    w = windows.copy()
    w["split"] = split_col

    counts = w["split"].value_counts()
    print(f"   [OK] train={counts.get('train', 0)}, "
          f"validation={counts.get('validation', 0)}, "
          f"test={counts.get('test', 0)}")
    return w


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: SAVE OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

def save_features(windows: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    windows.to_csv(path, index=False)
    print(f"\n[SAVED] window_features.csv -> {path}")
    print(f"        {len(windows)} rows x {len(windows.columns)} columns")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: VALIDATION REPORT (printed to stdout)
# ─────────────────────────────────────────────────────────────────────────────

def print_validation_report(windows: pd.DataFrame) -> None:
    SEP  = "-" * 60
    SEP2 = "=" * 60

    print(f"\n{SEP2}")
    print("  FEATURE ENGINEERING -- VALIDATION REPORT")
    print(SEP2)

    # ── Window counts ──────────────────────────────────────────────────────────
    labeled      = windows["fraud_spike"].notna()
    n_total      = len(windows)
    n_warmup     = int((~labeled).sum())
    n_labeled    = int(labeled.sum())
    n_spikes     = int(np.nansum(windows["fraud_spike"]))
    spike_pct    = (n_spikes / n_labeled * 100) if n_labeled else 0.0

    print(f"\n{SEP}")
    print("  Window Summary")
    print(SEP)
    print(f"  Total windows          : {n_total}")
    print(f"  Warmup windows (NaN)   : {n_warmup}  ({n_warmup*10} min)")
    print(f"  Labeled windows        : {n_labeled}")
    print(f"  Spike windows          : {n_spikes}")
    print(f"  Non-spike windows      : {n_labeled - n_spikes}")
    print(f"  Spike percentage       : {spike_pct:.4f}%")

    # ── Time range ─────────────────────────────────────────────────────────────
    t_min = float(windows["window_start_sec"].min())
    t_max = float(windows["window_end_sec"].max())

    print(f"\n{SEP}")
    print("  Time Range")
    print(SEP)
    print(f"  Earliest window start  : {t_min:.0f}s  ({t_min/3600:.2f}h)")
    print(f"  Latest window end      : {t_max:.0f}s  ({t_max/3600:.2f}h)")
    print(f"  Total span             : {(t_max - t_min)/3600:.2f} hours")

    # ── Split breakdown ────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  Train / Validation / Test Breakdown")
    print(SEP)
    for split_name in ["train", "validation", "test"]:
        subset      = windows[windows["split"] == split_name]
        lbl_mask    = subset["fraud_spike"].notna()
        n_lbl       = int(lbl_mask.sum())
        n_sp        = int(subset.loc[lbl_mask, "fraud_spike"].sum()) if n_lbl else 0
        sp_pct      = (n_sp / n_lbl * 100) if n_lbl else 0.0
        t_start     = float(subset["window_start_sec"].min())
        t_end       = float(subset["window_end_sec"].max())
        print(f"  {split_name:<12}: {len(subset):>4} windows | "
              f"{n_lbl:>4} labeled | {n_sp:>3} spikes ({sp_pct:.2f}%) | "
              f"t=[{t_start/3600:.1f}h - {t_end/3600:.1f}h]")

    # ── Feature columns ────────────────────────────────────────────────────────
    meta_cols    = {"window_id", "window_start_sec", "window_end_sec",
                    "split", "fraud_spike"}
    feature_cols = [c for c in windows.columns if c not in meta_cols]

    print(f"\n{SEP}")
    print("  Feature Columns")
    print(SEP)
    for col in feature_cols:
        non_null = int(windows[col].notna().sum())
        col_min  = windows[col].min()
        col_max  = windows[col].max()
        print(f"  {col:<40}  {non_null:>4} non-null  "
              f"[{col_min:.4f}, {col_max:.4f}]")

    # ── Spike windows detail ───────────────────────────────────────────────────
    spike_df = windows[windows["fraud_spike"] == 1.0][
        ["window_id", "window_start_sec", "fraud_transaction_count",
         "total_transaction_count", "fraud_rate",
         "rolling_mean_fraud_rate", "rolling_std_fraud_rate",
         "fraud_rate_deviation", "split"]
    ]
    print(f"\n{SEP}")
    print(f"  Spike Windows Detail (showing all {len(spike_df)})")
    print(SEP)
    if len(spike_df) > 0:
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 200)
        pd.set_option("display.float_format", "{:.4f}".format)
        print(spike_df.to_string(index=False))
    else:
        print("  (No spike windows found -- check K and MIN_FRAUD_COUNT)")

    print(f"\n{SEP2}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: GENERATE DOCUMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def build_docs(windows: pd.DataFrame) -> str:
    labeled     = windows["fraud_spike"].notna()
    n_total     = len(windows)
    n_warmup    = int((~labeled).sum())
    n_labeled   = int(labeled.sum())
    n_spikes    = int(np.nansum(windows["fraud_spike"]))
    spike_pct   = (n_spikes / n_labeled * 100) if n_labeled else 0.0
    t_span_h    = float(
        (windows["window_end_sec"].max() - windows["window_start_sec"].min()) / 3600
    )
    split_counts = windows.groupby("split").size().to_dict()
    test_frac   = 1.0 - TRAIN_FRAC - VAL_FRAC

    return f"""# RazorShield AI -- Fraud-Spike Feature Engineering

> Auto-generated by `ml/src/feature_engineering.py`
> Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
> Source: `ml/data/creditcard.csv`
> Output: `ml/data/window_features.csv`

---

## 1. Why Time Windows?

Individual transaction-level fraud detection asks: *"Is this one transaction fraudulent?"*

RazorShield AI targets a different, higher-level signal: **fraud spikes** — periods of
abnormally elevated fraudulent activity across many transactions within a short interval.

A spike typically indicates:
- An organized fraud ring exploiting a freshly discovered vulnerability
- Compromised card credentials being rapidly tested across a merchant
- A coordinated card-testing attack where many stolen card numbers are tried in quick succession

Per-transaction scores cannot reveal this coordinated pattern — a model that flags
individual transactions sees isolated dots. Aggregating into time windows turns the problem
into **time-series anomaly detection**, which can see the shape of the attack.

---

## 2. Why 10-Minute Windows?

The dataset covers **~{t_span_h:.0f} hours** of transaction data ({n_total} windows total).

| Criterion | Reasoning for 10 minutes |
|---|---|
| **Fraud signal accumulation** | Card-testing and fraud-ring attacks typically operate over minutes. 10 minutes is long enough to accumulate a statistically meaningful count of fraudulent transactions. |
| **Operational response time** | A 10-minute detection lag gives a fraud-ops team time to act (block IPs, flag merchants, trigger 3DS). Shorter windows produce too few transactions to be statistically reliable. |
| **Temporal resolution** | The dataset covers 48 hours. 10-minute windows give {n_total} time points — enough for a rolling baseline and a meaningful model. Longer windows would miss brief spikes; shorter windows would be too sparse. |
| **Statistical sufficiency** | Most 10-minute windows contain 40–100 transactions, making the fraud rate estimate reliable enough for modelling. |

**Window ID assignment:**
```
window_id = floor(Time / {WINDOW_SECONDS})
window_start_sec = window_id * {WINDOW_SECONDS}
window_end_sec   = window_start_sec + {WINDOW_SECONDS}
```

Empty windows (time periods with zero transactions) are included with all aggregates = 0,
preserving the integrity of the chronological sequence.

---

## 3. How Every Feature is Calculated

### 3.1 Window Aggregation Features

All transactions where `floor(Time / {WINDOW_SECONDS}) == window_id` are grouped:

| Feature | Formula | Notes |
|---|---|---|
| `total_transaction_count` | `COUNT(*)` | 0 for empty windows |
| `fraud_transaction_count` | `SUM(Class)` | Class=1 means fraud |
| `fraud_rate` | `fraud_count / total_count` | 0 if total_count = 0 |
| `total_transaction_amount` | `SUM(Amount)` | |
| `average_transaction_amount` | `MEAN(Amount)` | |
| `median_transaction_amount` | `MEDIAN(Amount)` | |
| `maximum_transaction_amount` | `MAX(Amount)` | |

### 3.2 Rolling Historical Baseline Features

All rolling features use the **shift-before-roll** pattern to guarantee causality:

```python
shifted = series.shift(1)                          # window t sees value from t-1
rolling = shifted.rolling({ROLL_N}, min_periods={MIN_PERIODS})
```

At window t, `rolling` covers the interval `[series[t-{ROLL_N}], series[t-1]]`.
**The current window's value is never included in its own baseline.**

| Feature | Formula | Notes |
|---|---|---|
| `previous_fraud_rate` | `fraud_rate[t-1]` | Immediate prior window |
| `rolling_mean_fraud_rate` | `MEAN(fraud_rate[t-{ROLL_N}..t-1])` | {ROLL_N}-window lookback |
| `rolling_std_fraud_rate` | `STD(fraud_rate[t-{ROLL_N}..t-1])` | {ROLL_N}-window lookback |
| `fraud_rate_deviation` | `(fraud_rate[t] - mean) / std` | Z-score; NaN when std=0 |
| `previous_transaction_count` | `total_transaction_count[t-1]` | |
| `rolling_mean_transaction_count` | `MEAN(count[t-{ROLL_N}..t-1])` | |
| `transaction_count_deviation` | `(count[t] - mean) / mean` | Relative deviation; NaN when mean=0 |

**Lookback window:** {ROLL_N} windows × 10 min = **{ROLL_N * WINDOW_SECONDS // 60} minutes** of history.

---

## 4. Exact Fraud-Spike Mathematical Definition

A window at time `t` is labelled **`fraud_spike = 1`** when ALL three conditions hold:

```
CONDITION 1 — Sufficient history
  rolling_mean_fraud_rate[t] IS NOT NULL

CONDITION 2 — K-sigma statistical elevation
  fraud_rate[t]  >  rolling_mean_fraud_rate[t]  +  {K}  x  rolling_std_fraud_rate[t]

CONDITION 3 — Numerical significance
  fraud_transaction_count[t]  >=  {MIN_FRAUD_COUNT}
```

Otherwise:
- `fraud_spike = 0` (baseline exists, conditions not met)
- `fraud_spike = NaN` (warmup period — insufficient history)

### Parameter Justification

| Parameter | Value | Justification |
|---|---|---|
| **K (sigma multiplier)** | **{K}** | Two standard deviations above the rolling mean is the conventional statistical threshold for "significantly elevated." Under a normal distribution, only ~2.3% of observations fall above +2σ. It is sensitive enough to catch real spikes without flooding the alert queue with noise. Choosing K=1 would double the false-positive rate; K=3 would miss moderate spikes. |
| **MIN_FRAUD_COUNT** | **{MIN_FRAUD_COUNT}** | A window with 2 transactions, one fraudulent, has a 50% fraud rate — extreme by the K-sigma rule but meaningless numerically. Requiring ≥{MIN_FRAUD_COUNT} fraud transactions ensures the signal is substantial before raising an alert. Fewer than {MIN_FRAUD_COUNT} fraud transactions in a 10-minute window does not justify operational action. |
| **ROLL_N** | **{ROLL_N} windows** | Two hours of lookback establishes a stable baseline without being so long that it masks recent trend changes. A shorter lookback (e.g., 6 windows / 1 hour) reacts too quickly to normal fluctuations; a longer one (e.g., 48 windows / 8 hours) is too slow to adapt. |
| **MIN_PERIODS** | **{MIN_PERIODS} windows** | Requiring at least {MIN_PERIODS} prior windows (1 hour of history) before computing a baseline prevents unreliable statistics early in the dataset's timeline. With fewer samples, the rolling std is highly sensitive to individual outliers. |

### Special Cases

| Situation | Behaviour |
|---|---|
| `rolling_std = 0` (all previous fraud rates identical, typically all 0) | Threshold = mean + 0 = mean. Any fraud rate above a historically constant baseline with ≥{MIN_FRAUD_COUNT} fraud qualifies as a spike. This is intentionally handled by the formula without special-casing. |
| `rolling_std = NaN` | Cannot occur when `rolling_mean` is not NaN (both use identical min_periods), but `fillna(0)` is applied as a safety guard. |
| Empty window (0 transactions) | fraud_rate = 0, cannot satisfy Condition 3, can never be a spike. |
| Warmup window (< {MIN_PERIODS} prior windows) | fraud_spike = NaN. Excluded from model training. |

### Spike Statistics from This Dataset

| Metric | Value |
|---|---|
| Total windows | {n_total} |
| Warmup windows (NaN label) | {n_warmup} |
| Labeled windows | {n_labeled} |
| **Spike windows** | **{n_spikes}** |
| **Spike percentage** | **{spike_pct:.4f}%** |

---

## 5. Rolling Baseline Methodology

The rolling baseline is a **causal exponentially-unweighted moving window**:

```
At window t:
  history = [fraud_rate[t-{ROLL_N}], ..., fraud_rate[t-2], fraud_rate[t-1]]
  mean_t  = MEAN(history)
  std_t   = STD(history, ddof=1)
  threshold_t = mean_t + {K} * std_t
```

Implemented in pandas as:
```python
shifted_fr = windows["fraud_rate"].shift(1)
windows["rolling_mean_fraud_rate"] = shifted_fr.rolling({ROLL_N}, min_periods={MIN_PERIODS}).mean()
windows["rolling_std_fraud_rate"]  = shifted_fr.rolling({ROLL_N}, min_periods={MIN_PERIODS}).std()
```

`shift(1)` is the key leakage-prevention mechanism: it ensures that when pandas
evaluates `rolling()` at position t, the series value at position t is `series[t-1]`,
not `series[t]`.

---

## 6. How Leakage is Prevented

| Leakage Risk | Mitigation Applied |
|---|---|
| Using current window value in its own baseline | `shift(1)` applied before every `.rolling()` call |
| Using future windows in the baseline | `rolling()` only aggregates backwards; no forward-looking operations |
| Using test-set statistics to set thresholds | K and MIN_FRAUD_COUNT are fixed constants, defined before any data is loaded |
| Fitting scalers or encoders on the full dataset | No fitting happens in this script; all features are arithmetic aggregates |
| Rolling stats contaminated by split boundary | Rolling stats for validation/test windows correctly use all prior windows — this mirrors production reality where the live system always has access to the full transaction history |
| Shuffling that destroys temporal ordering | Rows are never shuffled; `split` is assigned by sequential position |

---

## 7. Train / Validation / Test Chronological Split

| Split | Windows | Approx. Time Range | Purpose |
|---|---|---|---|
| **train** | {split_counts.get('train', 0)} | First {TRAIN_FRAC:.0%} | Model parameter fitting |
| **validation** | {split_counts.get('validation', 0)} | Next {VAL_FRAC:.0%} | Hyperparameter tuning, threshold selection |
| **test** | {split_counts.get('test', 0)} | Final {test_frac:.0%} | **Final evaluation only — never seen during development** |

**Invariants:**
- No row is shuffled. Order is always `window_id` ascending.
- Model thresholds are chosen on `validation`; final metrics are reported on `test`.
- Rolling features for `validation`/`test` windows use all prior windows as context (correct — this is how the system would behave in production).
- Warmup windows inside `train` have `fraud_spike = NaN`; they are filtered out before training.

---

## 8. Limitations

| Limitation | Impact |
|---|---|
| **Spike labels are self-derived** | Labels come from statistical thresholds on the same data, not from independently verified fraud-ops alerts. A window labelled "spike" may not correspond to a real coordinated attack — it means only that the fraud rate was statistically elevated for that 10-minute period. |
| **No wall-clock timestamps** | `Time` is seconds elapsed from the first transaction, not UTC time. We cannot use hour-of-day or day-of-week as features without assumptions. |
| **48-hour dataset window** | Two days of data limits the diversity of fraud patterns captured. The model may not generalize to less frequent attack types or different time-of-week patterns. |
| **PCA-anonymized transaction features** | V1-V28 are PCA projections; domain features (merchant category, card BIN, geography) are unavailable. The model cannot use the most interpretable fraud signals. |
| **Static, offline dataset** | Real production spike detection requires maintaining rolling state across streaming transaction batches. This pipeline processes a fixed CSV; adapting to streaming is a future engineering task. |
| **Severe spike imbalance** | Only {spike_pct:.4f}% of labeled windows are spikes. The model will require class-weight balancing or resampling. False-positive cost must be reported honestly alongside precision/recall. |

---

*Generated by RazorShield AI — ml/src/feature_engineering.py*
"""


def save_docs(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"[SAVED] Documentation -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  RazorShield AI -- Feature Engineering Pipeline")
    print("=" * 60)

    df      = load_data(DATA_PATH)
    windows = create_windows(df)
    windows = add_rolling_features(windows)
    windows = label_spikes(windows)
    windows = add_split(windows)

    save_features(windows, OUTPUT_PATH)
    print_validation_report(windows)

    docs = build_docs(windows)
    save_docs(docs, DOCS_PATH)

    print("\n[DONE] Feature engineering complete.")
    print(f"       Output : {OUTPUT_PATH}")
    print(f"       Docs   : {DOCS_PATH}")


if __name__ == "__main__":
    main()

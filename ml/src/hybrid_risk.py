"""
ml/src/hybrid_risk.py
---------------------
RazorShield AI -- Leakage-Safe Hybrid Fraud Spike Risk Engine.

Combines:
  1. Supervised ML Probability (ml_risk_score) via frozen model artifact.
  2. Operational Statistical Anomaly Score (statistical_anomaly_score).
  3. Transaction Volume Anomaly Score (transaction_volume_score).

Outputs a bounded [0.0, 1.0] hybrid_risk_score, deterministic risk levels
(LOW, MEDIUM, HIGH, CRITICAL), and human-readable investigation reasons.

LEAKAGE SAFEGUARD:
  Neither ML score, statistical anomaly, nor hybrid risk calculation uses
  current-window fraud_transaction_count, fraud_rate, or fraud_rate_deviation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import joblib

from ml.src.anomaly_detector import StatisticalAnomalyDetector

# Windows encoding fix
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Path setup
_FILE_DIR = Path(__file__).resolve().parent
_ML_DIR = _FILE_DIR.parent
_ROOT = _ML_DIR.parent

MODEL_PATH = _ROOT / "backend" / "models" / "fraud_spike_model.joblib"

# 11 Model features (must match train.py exactly)
FEATURE_COLS = [
    "total_transaction_count",
    "total_transaction_amount",
    "average_transaction_amount",
    "median_transaction_amount",
    "maximum_transaction_amount",
    "previous_fraud_rate",
    "rolling_mean_fraud_rate",
    "rolling_std_fraud_rate",
    "previous_transaction_count",
    "rolling_mean_transaction_count",
    "transaction_count_deviation",
]

# Explicitly excluded leaking columns
LEAKING_COLS = {"fraud_transaction_count", "fraud_rate", "fraud_rate_deviation"}

# Hybrid Weights Rationale:
#  - ML Risk (0.50): Evaluates historical context and multi-feature interaction.
#  - Statistical Anomaly (0.30): Operational composite of amount and volume spikes.
#  - Volume Anomaly (0.20): Direct transaction volume deviation / step change.
WEIGHT_ML = 0.50
WEIGHT_STAT_ANOMALY = 0.30
WEIGHT_VOLUME_ANOMALY = 0.20

# Risk Thresholds
#  0.00 – 0.24 : LOW
#  0.25 – 0.49 : MEDIUM
#  0.50 – 0.74 : HIGH
#  0.75 – 1.00 : CRITICAL
RISK_THRESHOLDS = [
    (0.75, "CRITICAL"),
    (0.50, "HIGH"),
    (0.25, "MEDIUM"),
    (0.00, "LOW"),
]


class HybridRiskEngine:
    """
    Leakage-safe Hybrid Risk Engine combining ML model predictions,
    operational statistical anomaly scores, and explainable reason generation.
    """

    def __init__(self, model_artifact_path: Path = MODEL_PATH) -> None:
        self.artifact_path = model_artifact_path
        self.artifact = self._load_artifact(model_artifact_path)
        self.pipeline = self.artifact["pipeline"]
        self.feature_cols = self.artifact.get("feature_cols", FEATURE_COLS)
        self.ml_threshold = self.artifact.get("threshold", 0.15)
        self.anomaly_detector = StatisticalAnomalyDetector()

    def _load_artifact(self, path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run python -m ml.src.train first."
            )
        return joblib.load(path)

    @staticmethod
    def map_risk_level(score: float) -> str:
        """Map a continuous [0.0, 1.0] hybrid score to a risk level category."""
        score_clean = float(np.clip(score, 0.0, 1.0))
        for cutoff, level in RISK_THRESHOLDS:
            if score_clean >= cutoff:
                return level
        return "LOW"

    @staticmethod
    def generate_investigation_reasons(
        row: pd.Series,
        ml_score: float,
        stat_anomaly_score: float,
        vol_score: float,
        hybrid_score: float,
    ) -> List[str]:
        """
        Generate plain-English, non-offensive investigation reasons based on
        observable non-leaking features.
        """
        reasons: List[str] = []

        # 1. ML Model Signal
        if ml_score >= 0.50:
            reasons.append(
                f"ML model assigns high fraud-spike risk score ({ml_score:.2f})."
            )
        elif ml_score >= 0.25:
            reasons.append(
                f"ML model assigns elevated fraud-spike risk score ({ml_score:.2f})."
            )

        # 2. Volume Deviation Signals
        count_dev = row.get("transaction_count_deviation", 0.0)
        if not pd.isna(count_dev) and not np.isinf(count_dev):
            if count_dev > 0.30:
                reasons.append(
                    f"Transaction volume is significantly above recent baseline (+{count_dev * 100:.1f}%)."
                )
            elif count_dev < -0.25:
                reasons.append(
                    f"Transaction volume experienced a sharp dip relative to historical mean ({count_dev * 100:.1f}%)."
                )

        # 3. Volume Step-Change Signal
        prev_count = row.get("previous_transaction_count", 0.0)
        curr_count = row.get("total_transaction_count", 0.0)
        if (
            prev_count > 0
            and not pd.isna(prev_count)
            and not pd.isna(curr_count)
        ):
            step_pct = ((curr_count - prev_count) / prev_count) * 100.0
            if step_pct >= 40.0:
                reasons.append(
                    f"Transaction count increased sharply compared with previous window (+{step_pct:.1f}%)."
                )

        # 4. Historical Fraud Baseline Signal (Prior Window Context)
        prev_fr = row.get("previous_fraud_rate", 0.0)
        if not pd.isna(prev_fr) and prev_fr >= 0.0030:
            reasons.append(
                f"Historical fraud-rate baseline is elevated ({prev_fr * 100:.2f}% in prior window)."
            )

        # 5. Maximum Transaction Amount Anomaly
        max_amt = row.get("maximum_transaction_amount", 0.0)
        if not pd.isna(max_amt) and max_amt >= 3500.0:
            reasons.append(
                f"Maximum transaction amount (${max_amt:,.2f}) is unusually elevated."
            )

        # Fallback for normal windows
        if not reasons:
            reasons.append(
                "Transaction activity is within its normal historical operational range."
            )

        return reasons

    def predict_window(self, row: pd.Series) -> Dict[str, Any]:
        """
        Compute all risk scores, risk level, and investigation reasons for a single window.
        Guarantees no data leakage.
        """
        # Extract features for ML model
        X_vec = np.array([[row.get(col, 0.0) for col in self.feature_cols]], dtype=float)
        # Handle residual NaNs defensively
        X_vec = np.nan_to_num(X_vec, nan=0.0, posinf=0.0, neginf=0.0)

        # 1. ML Risk Score
        ml_score = float(self.pipeline.predict_proba(X_vec)[0, 1])
        ml_score = float(np.clip(ml_score, 0.0, 1.0))

        # 2. Statistical & Volume Anomaly Scores
        anomaly_res = self.anomaly_detector.compute_scores(row)
        stat_anomaly_score = anomaly_res["statistical_anomaly_score"]
        vol_score = anomaly_res["transaction_volume_score"]

        # 3. Hybrid Risk Score
        hybrid_score = (
            WEIGHT_ML * ml_score
            + WEIGHT_STAT_ANOMALY * stat_anomaly_score
            + WEIGHT_VOLUME_ANOMALY * vol_score
        )
        hybrid_score = float(np.clip(hybrid_score, 0.0, 1.0))

        # 4. Risk Level & Reasons
        risk_level = self.map_risk_level(hybrid_score)
        reasons = self.generate_investigation_reasons(
            row, ml_score, stat_anomaly_score, vol_score, hybrid_score
        )

        return {
            "ml_risk_score": ml_score,
            "statistical_anomaly_score": stat_anomaly_score,
            "transaction_volume_score": vol_score,
            "hybrid_risk_score": hybrid_score,
            "risk_level": risk_level,
            "investigation_reasons": " | ".join(reasons),
        }

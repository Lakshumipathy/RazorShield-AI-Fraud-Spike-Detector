"""
backend/investigation/investigator.py
--------------------------------------
RazorShield AI -- Investigation Assistant Core Engine.

Loads pre-computed hybrid risk window features from ml/data/hybrid_risk_windows.csv
(or window_features.csv with HybridRiskEngine fallback) and provides structured,
explainable investigation reports for any given window_id.

GUARANTEE (Zero Data Leakage):
  Does NOT use current-window fraud_transaction_count, fraud_rate, or
  fraud_rate_deviation for score computation or signal generation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

# Windows console encoding fix
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_FILE_DIR = Path(__file__).resolve().parent    # backend/investigation
_BACKEND_DIR = _FILE_DIR.parent                # backend
_ROOT = _BACKEND_DIR.parent                    # project root

HYBRID_CSV_PATH = _ROOT / "ml" / "data" / "hybrid_risk_windows.csv"
FEATURES_CSV_PATH = _ROOT / "ml" / "data" / "window_features.csv"

# Deterministic Recommendation Mappings
RECOMMENDATIONS = {
    "LOW": "Continue monitoring; no immediate investigation required.",
    "MEDIUM": "Monitor the window and review supporting transaction activity.",
    "HIGH": "Prioritize this window for fraud investigation and review unusual transaction patterns.",
    "CRITICAL": "Immediate investigation recommended. Review the underlying transactions and relevant fraud signals.",
}

# Standard System Limitations
STANDARD_LIMITATIONS = [
    "This system identifies anomalous fraud-spike risk, not confirmed fraud.",
    "Model predictions are based on aggregated 10-minute transaction-window features.",
    "Underlying transaction-level investigation is required for confirmation.",
    "Current dataset is historical and may not represent live production traffic.",
]


class FraudInvestigator:
    """
    Core Investigator service for generating explainable fraud-spike investigation reports.
    """

    def __init__(self, data_path: Path = HYBRID_CSV_PATH) -> None:
        self.data_path = data_path
        self._df: Optional[pd.DataFrame] = None

    def _load_data(self) -> pd.DataFrame:
        """Load and cache the hybrid risk windows dataset."""
        if self._df is not None:
            return self._df

        path = self.data_path
        if not path.exists():
            # Fallback to feature dataset if hybrid report hasn't been generated yet
            path = FEATURES_CSV_PATH
            if not path.exists():
                raise FileNotFoundError(f"Neither {HYBRID_CSV_PATH} nor {FEATURES_CSV_PATH} exists.")

        df = pd.read_csv(path)
        self._df = df
        return df

    def investigate(self, window_id: int) -> Dict[str, Any]:
        """
        Generate a complete investigation report dictionary for a given window_id.

        Raises KeyError / ValueError if window_id is not found.
        """
        df = self._load_data()
        match = df[df["window_id"] == window_id]

        if match.empty:
            raise KeyError(f"Window ID {window_id} not found in dataset.")

        row = match.iloc[0]

        # Extract & format attributes
        wid = int(row["window_id"])
        start_sec = float(row.get("window_start_sec", wid * 600))
        time_hours = round(start_sec / 3600.0, 2)

        risk_level = str(row.get("risk_level", "LOW"))
        hybrid_score = round(float(row.get("hybrid_risk_score", 0.0)), 4)
        ml_score = round(float(row.get("ml_risk_score", 0.0)), 4)
        stat_anomaly_score = round(float(row.get("statistical_anomaly_score", 0.0)), 4)
        vol_score = round(float(row.get("transaction_volume_score", 0.0)), 4)

        # Split signals string into list
        raw_reasons = str(row.get("investigation_reasons", "Transaction activity is within normal range."))
        signals = [s.strip() for s in raw_reasons.split("|") if s.strip()]

        # Baseline comparison dictionary
        curr_count = int(row.get("total_transaction_count", 0))
        roll_count = round(float(row.get("rolling_mean_transaction_count", 0.0)), 2)
        count_dev = round(float(row.get("transaction_count_deviation", 0.0)), 4)
        prev_count = int(row.get("previous_transaction_count", 0))

        curr_amount = round(float(row.get("total_transaction_amount", 0.0)), 2)
        avg_amount = round(float(row.get("average_transaction_amount", 0.0)), 2)
        med_amount = round(float(row.get("median_transaction_amount", 0.0)), 2)
        max_amount = round(float(row.get("maximum_transaction_amount", 0.0)), 2)

        baseline_comp = {
            "current_transaction_count": curr_count,
            "rolling_mean_transaction_count": roll_count,
            "transaction_count_deviation": count_dev,
            "previous_transaction_count": prev_count,
            "current_total_amount": curr_amount,
            "average_transaction_amount": avg_amount,
            "median_transaction_amount": med_amount,
            "maximum_transaction_amount": max_amount,
        }

        recommendation = RECOMMENDATIONS.get(
            risk_level, RECOMMENDATIONS["LOW"]
        )

        return {
            "window_id": wid,
            "time_hours": time_hours,
            "risk_level": risk_level,
            "hybrid_risk_score": hybrid_score,
            "ml_risk_score": ml_score,
            "statistical_anomaly_score": stat_anomaly_score,
            "transaction_volume_score": vol_score,
            "signals": signals,
            "baseline_comparison": baseline_comp,
            "recommendation": recommendation,
            "limitations": STANDARD_LIMITATIONS,
        }

    def get_summary(self) -> Dict[str, Any]:
        """Get high-level summary metrics across all processed windows."""
        df = self._load_data()
        counts = df["risk_level"].value_counts().to_dict()

        total = len(df)
        avg_risk = round(float(df["hybrid_risk_score"].mean()), 4)

        top_row = df.sort_values(by="hybrid_risk_score", ascending=False).iloc[0]
        highest_window = {
            "window_id": int(top_row["window_id"]),
            "time_hours": round(float(top_row.get("window_start_sec", 0)) / 3600.0, 2),
            "hybrid_risk_score": round(float(top_row["hybrid_risk_score"]), 4),
            "risk_level": str(top_row["risk_level"]),
        }

        return {
            "total_windows": total,
            "low_count": int(counts.get("LOW", 0)),
            "medium_count": int(counts.get("MEDIUM", 0)),
            "high_count": int(counts.get("HIGH", 0)),
            "critical_count": int(counts.get("CRITICAL", 0)),
            "average_risk": avg_risk,
            "highest_risk_window": highest_window,
        }

    def get_all_windows(self) -> List[Dict[str, Any]]:
        """Return all windows sorted by hybrid_risk_score DESC."""
        df = self._load_data()
        sorted_df = df.sort_values(by="hybrid_risk_score", ascending=False)

        windows = []
        for idx, row in sorted_df.iterrows():
            wid = int(row["window_id"])
            start_sec = float(row.get("window_start_sec", wid * 600))
            time_hours = round(start_sec / 3600.0, 2)
            score = round(float(row.get("hybrid_risk_score", 0.0)), 4)
            level = str(row.get("risk_level", "LOW"))

            windows.append({
                "window_id": wid,
                "time_hours": time_hours,
                "risk_level": level,
                "hybrid_risk_score": score,
            })

        return windows

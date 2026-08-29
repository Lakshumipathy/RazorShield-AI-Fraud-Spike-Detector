"""
ml/src/anomaly_detector.py
--------------------------
RazorShield AI -- Legitimate Operational Statistical Anomaly Detector.

Computes a normalized statistical anomaly score [0.0, 1.0] and transaction volume
anomaly score [0.0, 1.0] using ONLY non-leaking operational signals.

GUARANTEE (Zero Data Leakage):
  Does NOT use:
    - fraud_transaction_count
    - fraud_rate
    - fraud_rate_deviation
  for current-window anomaly calculations.

Signals used:
  - total_transaction_count
  - total_transaction_amount
  - average_transaction_amount
  - maximum_transaction_amount
  - previous_transaction_count
  - rolling_mean_transaction_count
  - transaction_count_deviation
"""

from __future__ import annotations

import sys
from typing import Dict, Any, Union
import numpy as np
import pandas as pd

# Windows cp1252 encoding guard
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class StatisticalAnomalyDetector:
    """
    Statistical Anomaly Detector for operational transaction metrics.
    Converts volume and amount deviations into bounded [0, 1] anomaly scores.
    """

    def __init__(self, volume_std_threshold: float = 2.0, amount_std_threshold: float = 2.0) -> None:
        self.volume_std_threshold = volume_std_threshold
        self.amount_std_threshold = amount_std_threshold

    @staticmethod
    def _sigmoid(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Numerically stable sigmoid function."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10.0, 10.0)))

    def calculate_volume_anomaly_score(self, row: pd.Series) -> float:
        """
        Calculate transaction volume anomaly score in [0.0, 1.0].
        Measures volume surge or extreme deviation relative to historical baseline.
        """
        count_dev = row.get("transaction_count_deviation", 0.0)
        if pd.isna(count_dev) or np.isinf(count_dev):
            count_dev = 0.0

        # Calculate step change relative to previous window
        prev_count = row.get("previous_transaction_count", 0.0)
        curr_count = row.get("total_transaction_count", 0.0)
        
        step_ratio = 0.0
        if prev_count > 0 and not pd.isna(prev_count):
            step_ratio = (curr_count - prev_count) / prev_count

        if pd.isna(step_ratio) or np.isinf(step_ratio):
            step_ratio = 0.0

        # Score increases when volume surges significantly above baseline or jumps abruptly
        # Sigmoidal scaling mapping Z-score/deviation to [0, 1]
        score_dev = float(self._sigmoid((abs(count_dev) - 0.25) * 4.0))
        score_step = float(self._sigmoid((step_ratio - 0.3) * 3.0))

        volume_score = float(np.clip(0.6 * score_dev + 0.4 * score_step, 0.0, 1.0))
        return volume_score

    def calculate_amount_anomaly_score(self, row: pd.Series) -> float:
        """
        Calculate transaction amount anomaly score in [0.0, 1.0].
        Measures unusual maximum transaction size or amount distribution spikes.
        """
        max_amt = row.get("maximum_transaction_amount", 0.0)
        avg_amt = row.get("average_transaction_amount", 0.0)

        if pd.isna(max_amt) or np.isinf(max_amt):
            max_amt = 0.0
        if pd.isna(avg_amt) or np.isinf(avg_amt):
            avg_amt = 0.0

        # Ratio of max transaction amount to average transaction amount in this window
        max_to_avg = (max_amt / avg_amt) if avg_amt > 0 else 1.0
        if pd.isna(max_to_avg) or np.isinf(max_to_avg):
            max_to_avg = 1.0

        # Maximum amount threshold ($3,500 represents top ~10% across dataset)
        max_amt_score = float(self._sigmoid((max_amt - 3500.0) / 1000.0))
        spread_score = float(self._sigmoid((max_to_avg - 40.0) / 15.0))

        amount_score = float(np.clip(0.6 * max_amt_score + 0.4 * spread_score, 0.0, 1.0))
        return amount_score

    def compute_scores(self, row: pd.Series) -> Dict[str, float]:
        """
        Compute both statistical_anomaly_score and transaction_volume_score in [0.0, 1.0].
        Defensive against NaN and infinite values.
        """
        vol_score = self.calculate_volume_anomaly_score(row)
        amt_score = self.calculate_amount_anomaly_score(row)

        # Composite statistical anomaly score
        stat_anomaly = float(np.clip(0.6 * vol_score + 0.4 * amt_score, 0.0, 1.0))

        return {
            "transaction_volume_score": vol_score,
            "statistical_anomaly_score": stat_anomaly,
        }

"""
backend/investigation/test_investigator.py
-------------------------------------------
RazorShield AI -- Command-line test harness for FraudInvestigator.

Usage (from project root):
    python -m backend.investigation.test_investigator --window-id 233

Or test all key benchmark windows (233, 14, 44, 152, 12):
    python -m backend.investigation.test_investigator --all
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

from backend.investigation.investigator import FraudInvestigator

# Windows cp1252 fix
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def format_report(report: dict) -> str:
    """Format an investigation report dictionary into a readable CLI report."""
    bc = report["baseline_comparison"]
    signals = report["signals"]
    limitations = report["limitations"]

    signals_text = "\n".join(f"  {i}. {sig}" for i, sig in enumerate(signals, 1))
    limitations_text = "\n".join(f"  - {lim}" for lim in limitations)

    lines = [
        "------------------------------------------------------------",
        "RAZORSHIELD AI -- INVESTIGATION REPORT",
        "------------------------------------------------------------",
        f"Window            : {report['window_id']}",
        f"Time              : {report['time_hours']:.2f}h",
        f"Risk Level        : {report['risk_level']}",
        f"Hybrid Risk Score : {report['hybrid_risk_score']:.4f}",
        "",
        "WHY WAS THIS WINDOW FLAGGED?",
        signals_text,
        "",
        "RISK SIGNALS",
        f"  ML Risk Score             : {report['ml_risk_score']:.4f}",
        f"  Statistical Anomaly Score : {report['statistical_anomaly_score']:.4f}",
        f"  Transaction Volume Score  : {report['transaction_volume_score']:.4f}",
        f"  Hybrid Risk Score         : {report['hybrid_risk_score']:.4f}",
        "",
        "BASELINE COMPARISON",
        f"  Current transaction count     : {bc['current_transaction_count']:,}",
        f"  Rolling mean transaction count: {bc['rolling_mean_transaction_count']:,}",
        f"  Transaction count deviation   : {bc['transaction_count_deviation']:+.4f} ({bc['transaction_count_deviation']*100:+.1f}%)",
        f"  Previous transaction count    : {bc['previous_transaction_count']:,}",
        f"  Current total amount          : ${bc['current_total_amount']:,.2f}",
        f"  Average transaction amount    : ${bc['average_transaction_amount']:,.2f}",
        f"  Median transaction amount     : ${bc['median_transaction_amount']:,.2f}",
        f"  Maximum transaction amount    : ${bc['maximum_transaction_amount']:,.2f}",
        "",
        "INVESTIGATION RECOMMENDATION",
        f"  Priority          : {report['risk_level']}",
        f"  Recommended action: {report['recommendation']}",
        "",
        "SYSTEM LIMITATIONS",
        limitations_text,
        "------------------------------------------------------------\n",
    ]

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test RazorShield AI FraudInvestigator")
    parser.add_argument("--window-id", type=int, default=233, help="Window ID to investigate (default: 233)")
    parser.add_argument("--all", action="store_true", help="Test all key benchmark windows (233, 14, 44, 152, 12)")

    args = parser.parse_args()
    investigator = FraudInvestigator()

    target_windows = [args.window_id] if not args.all else [233, 14, 44, 152, 12]

    for wid in target_windows:
        try:
            report = investigator.investigate(wid)
            print(format_report(report))
        except KeyError as e:
            print(f"[ERROR] {e}", file=sys.stderr)


if __name__ == "__main__":
    main()

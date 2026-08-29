"""
backend/tests/test_api.py
--------------------------
Pytest test suite for RazorShield AI FastAPI Backend & FraudInvestigator.

Tests:
  1. GET /health
  2. GET /api/summary
  3. GET /api/windows
  4. GET /api/windows/233
  5. Invalid window ID -> 404
  6. Investigation output schema
  7. Risk score range [0, 1]
  8. Valid risk levels
"""

import pytest
from fastapi.testclient import TestClient
from backend.api import app
from backend.investigation.investigator import FraudInvestigator

client = TestClient(app)


def test_health_endpoint():
    """1. Test /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "RazorShield AI"


def test_api_summary_endpoint():
    """2. Test /api/summary endpoint."""
    response = client.get("/api/summary")
    assert response.status_code == 200
    data = response.json()

    assert "total_windows" in data
    assert "low_count" in data
    assert "medium_count" in data
    assert "high_count" in data
    assert "critical_count" in data
    assert "average_risk" in data
    assert "highest_risk_window" in data

    assert data["total_windows"] == 282
    assert data["low_count"] + data["medium_count"] + data["high_count"] + data["critical_count"] == 282

    # Check risk score range
    assert 0.0 <= data["average_risk"] <= 1.0


def test_api_windows_endpoint():
    """3. Test /api/windows listing endpoint."""
    response = client.get("/api/windows")
    assert response.status_code == 200
    data = response.json()

    assert isinstance(data, list)
    assert len(data) == 282

    # Check sorting: hybrid_risk_score DESC
    scores = [w["hybrid_risk_score"] for w in data]
    assert scores == sorted(scores, reverse=True)


def test_api_window_233():
    """4. Test /api/windows/233 endpoint."""
    response = client.get("/api/windows/233")
    assert response.status_code == 200
    data = response.json()

    assert data["window_id"] == 233
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert 0.0 <= data["hybrid_risk_score"] <= 1.0
    assert len(data["signals"]) > 0
    assert "baseline_comparison" in data
    assert len(data["limitations"]) > 0


def test_invalid_window_id_404():
    """5. Test invalid window ID returns 404."""
    response = client.get("/api/windows/99999")
    assert response.status_code == 404
    data = response.json()
    assert "detail" in data
    assert "not found" in data["detail"].lower()


def test_investigation_output_schema():
    """6. Test investigation output schema structure via FraudInvestigator directly."""
    investigator = FraudInvestigator()
    report = investigator.investigate(14)

    required_keys = {
        "window_id",
        "time_hours",
        "risk_level",
        "hybrid_risk_score",
        "ml_risk_score",
        "statistical_anomaly_score",
        "transaction_volume_score",
        "signals",
        "baseline_comparison",
        "recommendation",
        "limitations",
    }
    assert required_keys.issubset(report.keys())

    bc = report["baseline_comparison"]
    bc_keys = {
        "current_transaction_count",
        "rolling_mean_transaction_count",
        "transaction_count_deviation",
        "previous_transaction_count",
        "current_total_amount",
        "average_transaction_amount",
        "median_transaction_amount",
        "maximum_transaction_amount",
    }
    assert bc_keys.issubset(bc.keys())


def test_risk_score_range():
    """7. Test all score bounds [0.0, 1.0]."""
    investigator = FraudInvestigator()
    for wid in [14, 44, 152, 233, 280]:
        report = investigator.investigate(wid)
        assert 0.0 <= report["hybrid_risk_score"] <= 1.0
        assert 0.0 <= report["ml_risk_score"] <= 1.0
        assert 0.0 <= report["statistical_anomaly_score"] <= 1.0
        assert 0.0 <= report["transaction_volume_score"] <= 1.0


def test_valid_risk_levels():
    """8. Test all risk levels belong to set {LOW, MEDIUM, HIGH, CRITICAL}."""
    investigator = FraudInvestigator()
    valid_levels = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    for wid in [12, 14, 44, 152, 184, 231, 233, 253]:
        report = investigator.investigate(wid)
        assert report["risk_level"] in valid_levels

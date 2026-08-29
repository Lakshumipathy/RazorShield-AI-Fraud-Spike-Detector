"""
backend/api.py
--------------
RazorShield AI -- FastAPI REST Backend Service.

Exposes RESTful endpoints for real-time fraud-spike monitoring, alert triage,
summary metrics, and detailed window investigations.

Endpoints:
  GET /health                -- Health check
  GET /api/summary           -- Aggregated risk breakdown
  GET /api/windows           -- List all windows sorted by hybrid risk score DESC
  GET /api/windows/{window_id} -- Detailed investigation report for a specific window

Usage:
  uvicorn backend.api:app --reload --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any, List

from fastapi import FastAPI, HTTPException, Path as APIPath, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.investigation.investigator import FraudInvestigator

# Windows cp1252 fix
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Initialize FastAPI App
app = FastAPI(
    title="RazorShield AI -- Fraud-Spike Detector & Investigation API",
    description="Defense-only fraud-spike risk management API for Razorpay AI Buildathon.",
    version="1.0.0",
)

# CORS Configuration for React/Vite Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Investigator Instance
investigator = FraudInvestigator()


# ─── Pydantic Response Schemas ────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "RazorShield AI"


class WindowSummaryItem(BaseModel):
    window_id: int
    time_hours: float
    risk_level: str
    hybrid_risk_score: float


class HighestRiskWindow(BaseModel):
    window_id: int
    time_hours: float
    hybrid_risk_score: float
    risk_level: str


class SummaryResponse(BaseModel):
    total_windows: int
    low_count: int
    medium_count: int
    high_count: int
    critical_count: int
    average_risk: float
    highest_risk_window: HighestRiskWindow


class BaselineComparison(BaseModel):
    current_transaction_count: int
    rolling_mean_transaction_count: float
    transaction_count_deviation: float
    previous_transaction_count: int
    current_total_amount: float
    average_transaction_amount: float
    median_transaction_amount: float
    maximum_transaction_amount: float


class InvestigationResponse(BaseModel):
    window_id: int
    time_hours: float
    risk_level: str
    hybrid_risk_score: float
    ml_risk_score: float
    statistical_anomaly_score: float
    transaction_volume_score: float
    signals: List[str]
    baseline_comparison: BaselineComparison
    recommendation: str
    limitations: List[str]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "service": "RazorShield AI"}


@app.get("/api/summary", response_model=SummaryResponse)
def get_summary() -> Dict[str, Any]:
    """Get aggregated risk summary across all time windows."""
    try:
        return investigator.get_summary()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate summary: {str(e)}")


@app.get("/api/windows", response_model=List[WindowSummaryItem])
def get_windows(
    risk_level: str = Query(None, description="Filter by risk level (LOW, MEDIUM, HIGH, CRITICAL)")
) -> List[Dict[str, Any]]:
    """List all time windows sorted by hybrid_risk_score descending."""
    try:
        windows = investigator.get_all_windows()
        if risk_level:
            level_upper = risk_level.upper()
            windows = [w for w in windows if w["risk_level"] == level_upper]
        return windows
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch windows: {str(e)}")


@app.get("/api/windows/{window_id}", response_model=InvestigationResponse)
def get_window_investigation(
    window_id: int = APIPath(..., description="The integer window ID to investigate", ge=0)
) -> Dict[str, Any]:
    """Get complete, explainable investigation report for a specific window."""
    try:
        return investigator.investigate(window_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"Window ID {window_id} not found in historical transaction dataset."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Investigation failed: {str(e)}")

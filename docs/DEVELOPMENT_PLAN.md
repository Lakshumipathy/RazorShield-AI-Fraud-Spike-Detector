# RazorShield AI — Development Plan

> **Buildathon Track 02: AI Risk Manager — Fraud-Spike Detector**
> Revised: 2026-08-28

---

## 0. Project Goal

Detect abnormal spikes in fraudulent payment activity with honest, reproducible ML metrics (precision, recall, F1, false-positive cost) on a strictly held-out test set, and surface actionable defensive recommendations through an LLM investigation assistant.

---

## 1. High-Level Phases

| Phase | Name | Output |
|---|---|---|
| **1** | Data & ML Pipeline | Trained model, evaluation report |
| **2** | Backend API | FastAPI app, SQLite, LLM service |
| **3** | Frontend Dashboard | React + Vite + Recharts UI |
| **4** | Integration & Polish | End-to-end working system |
| **5** | Evaluation & Demo | Final metrics, demo video/screenshots |

---

## 2. Phase 1 — Data & ML Pipeline

### 2.1 Dataset Strategy

We will use the **IEEE-CIS Fraud Detection** dataset (Kaggle) as our primary data source.
It contains real anonymized card transaction features, making it ideal for spike detection.

Fallback: If dataset access is unavailable, we generate a realistic synthetic dataset using
`scikit-learn make_classification` with parameters calibrated to known fraud base rates (~1–3%).

**Data Split (performed once, before any feature engineering):**
```
80% Train  →  feature fitting, model training
10% Validation  →  hyperparameter tuning
10% Test  →  final metrics only (never touched during training)
```

A random seed is fixed and documented to ensure reproducibility.

### 2.2 Feature Engineering

All features are derived only from **training set statistics** (fitted scalers, encoders, frequency tables).
These fitted transformers are serialized alongside the model.

Planned features:
- **Temporal**: hour-of-day, day-of-week, is_weekend
- **Amount-based**: log-transform of amount, z-score vs. rolling 24h window per card
- **Velocity**: txn count per card in last 1h / 6h / 24h
- **Card features**: card type, expiry distance
- **Merchant features**: txn frequency per merchant, merchant risk category
- **Device/IP**: device fingerprint frequency, IP country mismatch flag

### 2.3 Model

Primary: **Gradient Boosting (scikit-learn `HistGradientBoostingClassifier`)**
- Handles missing values natively
- Fast training
- Outputs calibrated probabilities for threshold tuning

Comparison baseline: Logistic Regression (for interpretability)

Threshold tuning: default 0.5 is replaced by a threshold chosen to maximize F1 on the validation set.

### 2.4 Spike Detection Logic

Beyond per-transaction scoring, we aggregate predictions into **time windows** (e.g., 5-minute bins)
and flag a "spike" when:

```
spike_score(window) = fraud_predictions / total_transactions_in_window
```

If `spike_score > threshold` (tuned on validation), a spike alert is raised.
This is the core defense signal that powers the dashboard.

### 2.5 Evaluation (on held-out test set ONLY)

Metrics to report:
- Confusion matrix
- Precision / Recall / F1 (binary fraud class)
- ROC-AUC
- **False-positive cost**: estimated in minutes of manual review time per false alert
  (e.g., assume 5 min/review × false positive count → total FP cost in hours)
- PR-AUC (precision-recall curve area under curve)

Output saved to: `ml/reports/metrics.json`

### 2.6 Files to Implement

```
ml/src/data_loader.py     — load raw CSV, validate schema
ml/src/features.py        — FeaturePipeline class (fit/transform, no leakage)
ml/src/train.py           — CLI: split data, fit pipeline, save model
ml/src/evaluate.py        — CLI: load test set, load model, print & save metrics
ml/src/inference.py       — InferenceEngine: predict single window or batch
ml/data/samples/          — 500-row synthetic sample for CI
```

---

## 3. Phase 2 — Backend API

### 3.1 FastAPI App Structure

```
backend/app/
├── main.py           # App factory, middleware, startup
├── config.py         # Pydantic Settings (reads .env)
├── database.py       # Async SQLite via aiosqlite / SQLModel
├── models/
│   ├── alert.py      # Alert ORM model
│   └── transaction.py
├── routers/
│   ├── alerts.py     # GET /alerts, POST /alerts/{id}/resolve
│   ├── transactions.py  # POST /transactions/ingest (batch)
│   └── metrics.py    # GET /metrics/model (serves metrics.json)
├── services/
│   ├── detector.py   # Loads InferenceEngine, scores windows
│   ├── llm.py        # LLMService abstraction (OpenAI / Gemini)
│   └── recommender.py # Maps spike features → defensive actions
└── schemas/
    ├── alert.py
    └── transaction.py
```

### 3.2 Core API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/transactions/ingest` | Ingest a batch of transactions, trigger spike detection |
| `GET` | `/api/v1/alerts` | List all alerts (paginated, filterable by status) |
| `GET` | `/api/v1/alerts/{id}` | Get alert detail + LLM explanation |
| `POST` | `/api/v1/alerts/{id}/resolve` | Mark alert resolved |
| `GET` | `/api/v1/metrics/model` | Serve model evaluation metrics |
| `GET` | `/api/v1/health` | Health check |

### 3.3 LLM Service Abstraction

`services/llm.py` exposes a single interface:

```python
class LLMService:
    async def explain_alert(self, alert: Alert, context: dict) -> str:
        """Return plain-English explanation of why this alert fired."""
```

The concrete provider (OpenAI, Gemini) is selected from config.
This abstraction means swapping LLM providers requires zero changes to business logic.

The prompt is carefully designed to be **defense-only**:
- Explain what signals triggered the alert
- Summarize the fraud risk in plain terms
- Do NOT suggest how fraud could be made harder to detect (offensive information)

### 3.4 Defensive Recommender

Rule-based engine (`recommender.py`) that maps alert features to actions:

| Condition | Recommended Action |
|---|---|
| spike_score > 0.8 | Block new transactions from flagged IPs for 30 min |
| same_card_velocity > 10/hour | Require 3DS re-verification |
| merchant_risk = HIGH | Trigger manual review queue |
| geographic_anomaly | Flag for fraud ops team |

### 3.5 Database Schema

**alerts** table:
- id, created_at, window_start, window_end
- spike_score, transaction_count, fraud_count
- llm_explanation, recommended_actions (JSON)
- status (OPEN / INVESTIGATING / RESOLVED)

**transactions** table (for ingested batch data):
- id, transaction_id, timestamp, amount, card_hash
- merchant_id, is_flagged, fraud_probability

---

## 4. Phase 3 — Frontend Dashboard

### 4.1 Pages

| Page | Route | Description |
|---|---|---|
| Dashboard | `/` | Live spike chart, summary cards (open alerts, model F1) |
| Alerts | `/alerts` | Paginated list, filter by status |
| Investigation | `/alerts/:id` | Full alert detail + LLM explanation panel |
| Model Metrics | `/metrics` | Confusion matrix, precision/recall/F1 display |

### 4.2 Key Components

- **SpikeChart** — Recharts AreaChart showing transactions per minute with fraud-flagged overlay
- **AlertCard** — Status badge, spike score, top signals, action buttons
- **MetricsPanel** — Confusion matrix grid, metric badges (precision/recall/F1)
- **ExplanationPanel** — LLM explanation in readable card format with recommended actions

### 4.3 Design System

Theme: Dark mode, deep navy/slate background, amber/orange for alerts, green for resolved.
Typography: Inter (Google Fonts).
Animations: Tailwind transitions on alert cards, pulse on new/open alerts.

---

## 5. Phase 4 — Integration & Polish

- Wire frontend API service to FastAPI endpoints
- Implement WebSocket or polling for real-time alert updates
- Add loading skeletons and error boundaries
- End-to-end test with synthetic data ingestion

---

## 6. Phase 5 — Evaluation & Demo

- Run final `evaluate.py` on held-out test set → commit `metrics.json`
- Record a 3-minute demo video showing:
  1. Ingesting a batch with a spike
  2. Alert appearing on dashboard
  3. Clicking into investigation — LLM explanation
  4. Resolving alert
  5. Metrics page showing honest precision/recall
- Write final competition submission description

---

## 7. Architecture Decision Records (ADRs)

| # | Decision | Rationale |
|---|---|---|
| ADR-001 | SQLite initially | Simplicity; swap to PostgreSQL post-buildathon |
| ADR-002 | HistGradientBoosting as primary | Handles NaNs, fast, no preprocessing required for trees |
| ADR-003 | LLM via abstraction layer | Provider-agnostic; avoids vendor lock-in |
| ADR-004 | Spike-window aggregation | Per-transaction scoring alone misses coordinated fraud bursts |
| ADR-005 | Threshold tuning on val set | Maximizes F1 without touching test set (avoids leakage) |
| ADR-006 | Defense-only LLM prompt | Complies with buildathon rules; no offensive capability |

---

## 8. Risk & Mitigation

| Risk | Mitigation |
|---|---|
| Dataset access blocked | Synthetic fallback generator in `data_loader.py` |
| LLM API quota exceeded | Cache responses in SQLite; fallback to template explanation |
| Model precision too low | Lower spike threshold + add manual review recommendation |
| High false-positive cost | Report it honestly; recommend threshold calibration |

---

## 9. Development Sequence

```
Phase 1: ML Pipeline
  ├─ ml/src/data_loader.py
  ├─ ml/src/features.py
  ├─ ml/src/train.py
  └─ ml/src/evaluate.py

Phase 2: Backend
  ├─ backend/app/main.py
  ├─ backend/app/config.py
  ├─ backend/app/database.py
  ├─ backend/app/models/
  ├─ backend/app/routers/
  └─ backend/app/services/

Phase 3: Frontend
  ├─ frontend/ (Vite scaffold)
  ├─ src/components/
  └─ src/pages/

Phase 4: Integration
  └─ End-to-end wiring

Phase 5: Evaluation & Submission
  └─ Final metrics, demo, README polish
```

---

## 10. File Structure (Full)

```
razorshield/
├── README.md
├── .gitignore
│
├── backend/
│   ├── .env.example
│   ├── .gitignore
│   ├── requirements.txt
│   ├── README.md
│   └── app/
│       ├── main.py
│       ├── config.py
│       ├── database.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── alert.py
│       │   └── transaction.py
│       ├── routers/
│       │   ├── __init__.py
│       │   ├── alerts.py
│       │   ├── transactions.py
│       │   └── metrics.py
│       ├── services/
│       │   ├── __init__.py
│       │   ├── detector.py
│       │   ├── llm.py
│       │   └── recommender.py
│       └── schemas/
│           ├── __init__.py
│           ├── alert.py
│           └── transaction.py
│
├── ml/
│   ├── .gitignore
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   │   ├── raw/           (gitignored)
│   │   ├── processed/     (gitignored)
│   │   └── samples/       ← synthetic CSV committed
│   ├── notebooks/
│   │   ├── 01_eda.ipynb
│   │   ├── 02_feature_engineering.ipynb
│   │   └── 03_model_evaluation.ipynb
│   ├── src/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   ├── features.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── inference.py
│   ├── models/
│   │   └── .gitkeep
│   └── reports/
│       ├── metrics.json   ← written after final eval
│       └── figures/       (gitignored)
│
├── frontend/
│   ├── .env.example
│   ├── .gitignore
│   ├── README.md
│   ├── index.html
│   ├── vite.config.js
│   ├── tailwind.config.js
│   ├── package.json
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── index.css
│       ├── components/
│       │   ├── Navbar.jsx
│       │   ├── AlertCard.jsx
│       │   ├── MetricBadge.jsx
│       │   └── SpikeChart.jsx
│       ├── pages/
│       │   ├── Dashboard.jsx
│       │   ├── Alerts.jsx
│       │   ├── Investigation.jsx
│       │   └── Metrics.jsx
│       ├── services/
│       │   └── api.js
│       └── hooks/
│           └── useAlerts.js
│
└── docs/
    ├── DEVELOPMENT_PLAN.md   ← this file
    └── API_SPEC.md           ← written in Phase 2
```

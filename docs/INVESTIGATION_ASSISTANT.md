# RazorShield AI — Investigation Assistant Documentation

> **AI Risk Manager — Investigation Assistant & FastAPI Backend Service**  
> Generated at: 2026-08-28 19:56:00  
> Source Files: `backend/investigation/investigator.py`, `backend/api.py`

---

## 1. Architecture

The **RazorShield AI Investigation Assistant** bridges machine learning risk models, operational statistical anomaly detectors, and human merchant fraud analysts. It transforms numeric model probability vectors and time-series anomaly metrics into structured, explainable investigation reports.

```
+-----------------------------------------------------------------------------------+
|                              RazorShield AI REST API                              |
|                   FastAPI Endpoints (/api/summary, /api/windows)                  |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                                 FraudInvestigator                                 |
|                       (backend/investigation/investigator.py)                     |
+-----------------------------------------------------------------------------------+
     |                                    |                                    |
     v                                    v                                    v
+-----------------------+    +--------------------------+    +----------------------+
| 1. Risk Signal Engine |    | 2. Baseline Comparer     |    | 3. Recommendation    |
| (Non-Leaking Context) |    | (Volume & Amount Stats)  |    |    (Deterministic)   |
+-----------------------+    +--------------------------+    +----------------------+
```

---

## 2. Investigation Workflow

1. **Ingestion & Alert Triage**: The system processes 10-minute payment windows and ranks them by `hybrid_risk_score` descending via `GET /api/windows`.
2. **Investigation Selection**: An analyst or automated defense webhook selects a flagged `window_id` and queries `GET /api/windows/{window_id}`.
3. **Contextual Signal Generation**: The investigator extracts observable non-leaking signals (volume step-changes, maximum transaction amount anomalies, lagged fraud rate trends).
4. **Baseline Comparison**: The window's metrics are compared against its 2-hour rolling mean baseline to contextualize the anomaly.
5. **Deterministic Action Recommendation**: The system maps the hybrid score to a clear operational recommendation (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).

---

## 3. Available API Endpoints

| Method | Endpoint | Description | Sample Response |
|---|---|---|---|
| `GET` | `/health` | Service health check | `{"status": "ok", "service": "RazorShield AI"}` |
| `GET` | `/api/summary` | Aggregated risk breakdown & highest risk window | `{ total_windows: 282, low_count: 201, ... }` |
| `GET` | `/api/windows` | Paginated/filtered list of all windows (sorted by score DESC) | `[ { window_id: 14, hybrid_risk_score: 0.7865, ... } ]` |
| `GET` | `/api/windows/{window_id}` | Complete structured investigation report | `{ window_id: 233, risk_level: "HIGH", signals: [...], ... }` |

---

## 4. Risk Signals

Investigation signals are derived strictly from observable non-leaking operational metrics:

- **ML Risk Signal**: ML model probability assigns high ($\ge 0.50$) or elevated ($\ge 0.25$) risk score.
- **Volume Surge Signal**: Transaction count is $>30\%$ above recent 2-hour rolling baseline.
- **Volume Dip Signal**: Transaction count experienced a sharp dip ($<-25\%$) relative to historical mean (characteristic of off-peak fraud attacks).
- **Volume Step-Change Signal**: Transaction count increased by $\ge 40\%$ compared with immediate prior window.
- **Historical Fraud Baseline Signal**: Lagged fraud rate in prior window ($t-1$) was elevated ($\ge 0.30\%$).
- **Maximum Transaction Amount Anomaly**: Maximum single transaction size exceeds $\$3,500.00$.

---

## 5. Baseline Comparison Metrics

Every report exposes structured baseline statistics comparing the target window against its 2-hour historical context:

```json
"baseline_comparison": {
    "current_transaction_count": 1509,
    "rolling_mean_transaction_count": 1338.25,
    "transaction_count_deviation": 0.1276,
    "previous_transaction_count": 1421,
    "current_total_amount": 124110.84,
    "average_transaction_amount": 82.25,
    "median_transaction_amount": 20.41,
    "maximum_transaction_amount": 6982.67
}
```

---

## 6. Deterministic Recommendation Logic

Recommendation text is mapped strictly by `risk_level`:

| Risk Level | Score Range | Deterministic Recommendation |
|---|---|---|
| **`LOW`** | `0.00 – 0.24` | "Continue monitoring; no immediate investigation required." |
| **`MEDIUM`** | `0.25 – 0.49` | "Monitor the window and review supporting transaction activity." |
| **`HIGH`** | `0.50 – 0.74` | "Prioritize this window for fraud investigation and review unusual transaction patterns." |
| **`CRITICAL`** | `0.75 – 1.00` | "Immediate investigation recommended. Review the underlying transactions and relevant fraud signals." |

---

## 7. System Limitations

Every report includes transparent limitation disclaimers:
1. This system identifies anomalous fraud-spike risk, not confirmed fraud.
2. Model predictions are based on aggregated 10-minute transaction-window features.
3. Underlying transaction-level investigation is required for confirmation.
4. Current dataset is historical and may not represent live production traffic.

---

## 8. Example Investigation Report (Window 233)

```text
------------------------------------------------------------
RAZORSHIELD AI -- INVESTIGATION REPORT
------------------------------------------------------------
Window            : 233
Time              : 38.83h
Risk Level        : HIGH
Hybrid Risk Score : 0.7449

WHY WAS THIS WINDOW FLAGGED?
  1. ML model assigns high fraud-spike risk score (0.99).
  2. Maximum transaction amount ($6,982.67) is unusually elevated.

RISK SIGNALS
  ML Risk Score             : 0.9947
  Statistical Anomaly Score : 0.4632
  Transaction Volume Score  : 0.5478
  Hybrid Risk Score         : 0.7449

BASELINE COMPARISON
  Current transaction count     : 1,509
  Rolling mean transaction count: 1,338.25
  Transaction count deviation   : +0.1276 (+12.8%)
  Previous transaction count    : 1,421
  Current total amount          : $124,110.84
  Average transaction amount    : $82.25
  Median transaction amount     : $20.41
  Maximum transaction amount    : $6,982.67

INVESTIGATION RECOMMENDATION
  Priority          : HIGH
  Recommended action: Prioritize this window for fraud investigation and review unusual transaction patterns.

SYSTEM LIMITATIONS
  - This system identifies anomalous fraud-spike risk, not confirmed fraud.
  - Model predictions are based on aggregated 10-minute transaction-window features.
  - Underlying transaction-level investigation is required for confirmation.
  - Current dataset is historical and may not represent live production traffic.
------------------------------------------------------------
```

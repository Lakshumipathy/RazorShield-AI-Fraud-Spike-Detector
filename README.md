# 🛡️ RazorShield AI
## AI Fraud-Spike Detection & Investigation Assistant

RazorShield AI is a defense-oriented fraud monitoring system designed to detect unusual fraud spikes in transaction activity and assist investigators in analyzing high-risk transaction windows.

The system combines machine learning, statistical anomaly detection, and explainable risk signals to generate a hybrid fraud-spike risk score.

---

# 🚀 Project Overview

Financial platforms process thousands of transactions continuously. Detecting unusual fraud activity quickly is important for preventing potential financial losses.

RazorShield AI analyzes transaction data in chronological 10-minute windows and identifies periods that demonstrate elevated fraud-spike risk.

The system provides:

- 🤖 Machine Learning Fraud-Spike Detection
- 📊 Statistical Anomaly Detection
- ⚠️ Hybrid Risk Scoring
- 🔍 Investigation Reports
- 📈 Interactive Risk Dashboard
- 🔌 FastAPI Backend
- 🧪 Automated API Testing

---

# 🎯 Problem Statement

Traditional fraud detection systems often focus on identifying individual fraudulent transactions.

However, detecting sudden increases or unusual patterns in fraud activity can also be important.

RazorShield AI focuses on identifying:

> **Unusual transaction windows that demonstrate elevated fraud-spike risk.**

The system aggregates transactions into time windows and analyzes transaction behavior compared with historical patterns.

---

# 🏗️ System Architecture

```text
Credit Card Transaction Dataset
            │
            ▼
┌───────────────────────────┐
│ Feature Engineering       │
│                           │
│ • Transaction Count       │
│ • Transaction Amount      │
│ • Historical Baselines    │
│ • Rolling Statistics      │
└──────────────┬────────────┘
               │
               ▼
┌───────────────────────────┐
│ Machine Learning Models   │
│                           │
│ • Logistic Regression     │
│ • Random Forest           │
│ • HistGradientBoosting    │
└──────────────┬────────────┘
               │
               ▼
┌───────────────────────────┐
│ Hybrid Risk Engine        │
│                           │
│ ML Risk                   │
│ + Statistical Anomaly     │
│ + Volume Anomaly          │
└──────────────┬────────────┘
               │
               ▼
┌───────────────────────────┐
│ Investigation Assistant   │
│                           │
│ • Risk Explanations       │
│ • Baseline Comparison     │
│ • Recommendations         │
└──────────────┬────────────┘
               │
               ▼
        RazorShield Dashboard


        
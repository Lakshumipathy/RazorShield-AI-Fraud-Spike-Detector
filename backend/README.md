# Backend — RazorShield AI

FastAPI application serving the fraud-spike detection API.

## Structure

```
backend/
├── app/
│   ├── main.py            # FastAPI app entry point
│   ├── config.py          # Settings (env vars, DB URL, LLM keys)
│   ├── database.py        # SQLite connection & session management
│   ├── models/            # SQLModel ORM models
│   │   ├── alert.py
│   │   └── transaction.py
│   ├── routers/           # Route handlers
│   │   ├── alerts.py
│   │   ├── transactions.py
│   │   └── metrics.py
│   ├── services/          # Business logic
│   │   ├── detector.py    # Calls ML inference endpoint
│   │   ├── llm.py         # LLM abstraction (explain alerts)
│   │   └── recommender.py # Defensive action recommender
│   └── schemas/           # Pydantic request/response schemas
│       ├── alert.py
│       └── transaction.py
├── tests/
│   └── test_alerts.py
├── requirements.txt
└── .env.example
```

## Running

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

# Phase 5 — Model Deployment & API Integration (MLOps)

**Goal:** operationalise the trained models as a production-ready API service that
hospital dashboards and internal systems can call — with schema validation and
versioned prediction logging. (No further model tuning here; the focus is readiness.)

## What this phase delivers
| Artifact | Purpose |
|---|---|
| `app.py` | FastAPI service (Model A + Model B endpoints) |
| `test_api.py` | TestClient smoke + validation tests (no server needed) |
| `outputs/feature_reference.json` | Frozen serving thresholds (band edges, dept medians) |
| `outputs/prediction_log.jsonl` | Append-only audit log of every prediction |

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + which models are loaded |
| GET | `/version` | API / model / data versions |
| POST | `/predict/visit-risk` | Model A → Low/Medium/High + probabilities |
| POST | `/predict/claim-outcome` | Model B → Paid/Pending/Rejected + probabilities |
| GET | `/docs` | Auto-generated OpenAPI / Swagger UI |

## How to run
```bash
# from the repo root
uvicorn phase5_deployment_api.app:app --reload
# open http://127.0.0.1:8000/docs

# or run the offline tests
python phase5_deployment_api/test_api.py
```

### Example request
```bash
curl -X POST http://127.0.0.1:8000/predict/claim-outcome \
  -H "Content-Type: application/json" \
  -d '{"age":67,"gender":"M","city":"Hyderabad","insurance_provider":"SecureLife",
       "chronic_flag":1,"department":"Cardiology","visit_type":"ICU",
       "length_of_stay_hours":52,"billed_amount":64000,"visit_date":"2025-12-01",
       "doctor_id":142,"prior_visits":3,"risk_score":"High"}'
```

## Production-readiness features
- **Schema validation** — Pydantic enforces domain enums (gender, city, insurer,
  department, visit_type, risk_score) and numeric bounds. Bad/missing fields →
  HTTP 422 *before* the model is ever called (verified in `test_api.py`).
- **Deterministic serving** — `common/serving.py` rebuilds the Phase 2 engineered
  features at request time from a frozen reference, so train/serve features match.
- **Versioned audit logging** — every prediction is appended to
  `prediction_log.jsonl` with `request_id`, UTC timestamp, model/data version,
  algorithm, full input and output. This is the substrate Phase 6 monitors for drift.
- **Lazy model loading** with a clear 503 if artifacts are missing (run Phase 3 first).

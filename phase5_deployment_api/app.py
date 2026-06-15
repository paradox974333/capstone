"""
Phase 5 - Model Deployment & API Integration (MLOps).

A FastAPI service that exposes the two trained models for hospital dashboards and
internal systems. Focus is production readiness, not further tuning:

  * strict request validation via Pydantic (domain enums, bounds),
  * deterministic serving-time feature construction (common/serving.py),
  * versioned, audited prediction logging (JSONL) for every request,
  * health and version endpoints for ops.

Run:
  uvicorn phase5_deployment_api.app:app --reload     # from repo root
  # then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, serving  # noqa: E402

LOG_PATH = config.PHASE5 / "outputs" / "prediction_log.jsonl"

app = FastAPI(
    title="Hospital Operations & Revenue Risk Intelligence API",
    description="Serves Visit-Risk (Model A) and Claim-Outcome (Model B) predictions.",
    version=config.MODEL_VERSION,
)

# ---------------------------------------------------------------------------
# Lazy model loading (so the module imports even before training has run)
# ---------------------------------------------------------------------------
_MODELS: dict[str, dict] = {}


def get_model(key: str) -> dict:
    if key not in _MODELS:
        path = config.MODEL_A_PATH if key == "A" else config.MODEL_B_PATH
        if not path.exists():
            raise HTTPException(503, f"Model {key} artifact not found - run Phase 3 first.")
        _MODELS[key] = joblib.load(path)
    return _MODELS[key]


# ---------------------------------------------------------------------------
# Request / response schemas (schema validation = the MLOps guardrail)
# ---------------------------------------------------------------------------
class VisitRiskRequest(BaseModel):
    age: int = Field(..., ge=0, le=120)
    gender: Literal["M", "F"]
    city: Literal["Hyderabad", "Pune", "Chennai", "Bangalore", "Mumbai", "Delhi"]
    insurance_provider: Literal["SecureLife", "HealthPlus", "CareOne", "MediCareX"]
    chronic_flag: Literal[0, 1]
    department: Literal["Cardiology", "Orthopedics", "ICU", "General", "ER", "Neurology"]
    visit_type: Literal["ER", "OPD", "ICU"]
    length_of_stay_hours: float = Field(..., ge=0, le=2000)
    billed_amount: float = Field(..., ge=0)
    visit_date: str = Field(..., description="ISO date YYYY-MM-DD")
    doctor_id: Optional[int] = None
    prior_visits: int = Field(0, ge=0)
    days_since_registration: Optional[int] = Field(None, ge=0)


class ClaimOutcomeRequest(VisitRiskRequest):
    # Claim outcome can additionally use the assigned visit risk (known pre-billing)
    risk_score: Literal["Low", "Medium", "High"]


class PredictionResponse(BaseModel):
    request_id: str
    model: str
    target: str
    prediction: str
    probabilities: dict
    model_version: str
    data_version: str
    timestamp: str


# ---------------------------------------------------------------------------
# Prediction logging (audit trail with versioning metadata)
# ---------------------------------------------------------------------------
def log_prediction(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _predict(key: str, payload: dict) -> PredictionResponse:
    bundle = get_model(key)
    X = serving.build_feature_frame(payload)
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(X)[0]
    classes = list(pipe.named_steps["clf"].classes_)
    probs = {c: round(float(p), 4) for c, p in zip(classes, proba)}
    pred = max(probs, key=probs.get)

    resp = PredictionResponse(
        request_id=str(uuid.uuid4()),
        model=f"Model {key}",
        target=bundle["target"],
        prediction=pred,
        probabilities=probs,
        model_version=bundle["model_version"],
        data_version=bundle["data_version"],
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    log_prediction({
        "request_id": resp.request_id,
        "timestamp": resp.timestamp,
        "model": resp.model,
        "target": resp.target,
        "model_version": resp.model_version,
        "data_version": resp.data_version,
        "algorithm": bundle["algorithm"],
        "input": payload,
        "prediction": pred,
        "probabilities": probs,
    })
    return resp


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(_MODELS.keys()),
            "time": datetime.now(timezone.utc).isoformat()}


@app.get("/version")
def version():
    return {"api_version": config.MODEL_VERSION, "data_version": config.DATA_VERSION,
            "models": {"A": "visit_risk", "B": "claim_outcome"}}


@app.post("/predict/visit-risk", response_model=PredictionResponse)
def predict_visit_risk(req: VisitRiskRequest):
    return _predict("A", req.model_dump())


@app.post("/predict/claim-outcome", response_model=PredictionResponse)
def predict_claim_outcome(req: ClaimOutcomeRequest):
    return _predict("B", req.model_dump())

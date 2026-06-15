"""
Phase 5 - API smoke tests using FastAPI's TestClient (no server required).

Run:  python phase5_deployment_api/test_api.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase5_deployment_api.app import app  # noqa: E402

client = TestClient(app)

VISIT = {
    "age": 67, "gender": "M", "city": "Hyderabad", "insurance_provider": "SecureLife",
    "chronic_flag": 1, "department": "Cardiology", "visit_type": "ICU",
    "length_of_stay_hours": 52.0, "billed_amount": 64000.0, "visit_date": "2025-12-01",
    "doctor_id": 142, "prior_visits": 3,
}
CLAIM = {**VISIT, "risk_score": "High"}


def main() -> None:
    passed = 0

    r = client.get("/health"); assert r.status_code == 200, r.text
    print("health:", r.json()["status"]); passed += 1

    r = client.get("/version"); assert r.status_code == 200, r.text
    print("version:", r.json()); passed += 1

    r = client.post("/predict/visit-risk", json=VISIT)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] in ("Low", "Medium", "High")
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3  # 4-dp rounding
    print("visit-risk ->", body["prediction"], body["probabilities"]); passed += 1

    r = client.post("/predict/claim-outcome", json=CLAIM)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] in ("Paid", "Pending", "Rejected")
    print("claim-outcome ->", body["prediction"], body["probabilities"]); passed += 1

    # Validation must reject an out-of-domain value
    bad = {**VISIT, "gender": "X"}
    r = client.post("/predict/visit-risk", json=bad)
    assert r.status_code == 422, f"expected 422, got {r.status_code}"
    print("schema validation rejected bad gender (422 OK)"); passed += 1

    # Missing required field
    incomplete = {k: v for k, v in VISIT.items() if k != "age"}
    r = client.post("/predict/visit-risk", json=incomplete)
    assert r.status_code == 422
    print("schema validation rejected missing field (422 OK)"); passed += 1

    print(f"\nAll {passed} API tests passed.")


if __name__ == "__main__":
    main()

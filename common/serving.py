"""
Serving-time feature construction.

The API receives the *raw* business fields a hospital system would have at request
time and must reproduce exactly the engineered features the models were trained on
(Phase 2). To do that deterministically in production we persist a small reference
artifact (quantile edges for the billed-amount band, per-department median cost) so
the API does not depend on the full training data at runtime.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

REFERENCE_PATH = config.PHASE5 / "outputs" / "feature_reference.json"

AGE_BINS = [0, 18, 35, 50, 65, 120]
AGE_LABELS = ["0-18", "19-35", "36-50", "51-65", "65+"]
LOS_BINS = [-0.1, 6, 24, 48, 1e9]
LOS_LABELS = ["<6h", "6-24h", "24-48h", "48h+"]
BILLED_LABELS = ["Q1-low", "Q2", "Q3", "Q4-high"]


def build_reference() -> dict:
    """Derive the serving reference from the Phase 2 master feature table."""
    df = pd.read_csv(config.MASTER_FEATURES_CSV)
    edges = df["billed_amount"].quantile([0, 0.25, 0.5, 0.75, 1.0]).tolist()
    dept_median = df.groupby("department")["billed_amount"].median().round(2).to_dict()
    ref = {
        "billed_quantile_edges": edges,
        "dept_median_cost": dept_median,
        "default_days_since_registration": int(df["days_since_registration"].median()),
    }
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_PATH.write_text(json.dumps(ref, indent=2))
    return ref


def load_reference() -> dict:
    if REFERENCE_PATH.exists():
        return json.loads(REFERENCE_PATH.read_text())
    return build_reference()


def _band(value, edges, labels):
    e = sorted(set(edges))
    v = min(max(value, e[0]), e[-1])
    return str(pd.cut([v], bins=e, labels=labels[: len(e) - 1], include_lowest=True)[0])


def build_feature_frame(payload: dict, reference: dict | None = None) -> pd.DataFrame:
    """Turn a raw request dict into a one-row DataFrame with every engineered feature.

    Works for both models; Model B simply consumes the extra `risk_score` column when
    present. Missing optional fields fall back to safe defaults.
    """
    ref = reference or load_reference()
    p = dict(payload)

    visit_date = pd.Timestamp(p["visit_date"])
    prior_visits = int(p.get("prior_visits", 0) or 0)
    days_since_reg = p.get("days_since_registration")
    if days_since_reg is None:
        days_since_reg = ref["default_days_since_registration"]

    dept_median = ref["dept_median_cost"].get(p["department"],
                                              float(np.median(list(ref["dept_median_cost"].values()))))

    row = {
        "age": p["age"],
        "gender": p["gender"],
        "city": p["city"],
        "insurance_provider": p["insurance_provider"],
        "chronic_flag": int(p["chronic_flag"]),
        "department": p["department"],
        "visit_type": p["visit_type"],
        "length_of_stay_hours": float(p["length_of_stay_hours"]),
        "billed_amount": float(p["billed_amount"]),
        "doctor_id": p.get("doctor_id", -1),
        "prior_visits": prior_visits,
        "is_returning_patient": int(prior_visits > 0),
        "days_since_registration": int(days_since_reg),
        "visit_month": int(visit_date.month),
        "visit_dayofweek": int(visit_date.dayofweek),
        "is_weekend": int(visit_date.dayofweek >= 5),
        "above_dept_median_cost": int(float(p["billed_amount"]) > dept_median),
        "age_band": _band(p["age"], AGE_BINS, AGE_LABELS),
        "los_band": _band(float(p["length_of_stay_hours"]), LOS_BINS, LOS_LABELS),
        "billed_band": _band(float(p["billed_amount"]), ref["billed_quantile_edges"], BILLED_LABELS),
    }
    if "risk_score" in p and p["risk_score"] is not None:
        row["risk_score"] = p["risk_score"]
    return pd.DataFrame([row])

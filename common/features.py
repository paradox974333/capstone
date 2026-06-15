"""
Shared feature contracts and the temporal train/test split.

Centralising this guarantees that Phase 3 (training), Phase 4 (evaluation),
Phase 5 (the API) and Phase 6 (drift monitoring) all agree on exactly which
columns each model consumes - and, critically, which columns are banned to
prevent target leakage.
"""
from __future__ import annotations

import pandas as pd

from . import config

# Columns realised only AFTER claim adjudication -> never valid as Model B inputs.
POST_OUTCOME_COLUMNS = ["approved_amount", "payment_days", "revenue_leakage"]

# ---------------------------------------------------------------------------
# Model A : Visit Risk Classification  (target = risk_score, Low/Medium/High)
# Inputs: operational & clinical indicators known at / around the visit.
# `claim_status` and all post-outcome fields are excluded (they occur later).
# ---------------------------------------------------------------------------
MODEL_A_TARGET = "risk_score"
MODEL_A_NUMERIC = [
    "age", "length_of_stay_hours", "billed_amount", "prior_visits",
    "days_since_registration", "visit_month", "visit_dayofweek",
    "is_weekend", "is_returning_patient", "above_dept_median_cost", "chronic_flag",
]
MODEL_A_CATEGORICAL = [
    "gender", "city", "insurance_provider", "department", "visit_type",
    "age_band", "los_band", "billed_band",
]

# ---------------------------------------------------------------------------
# Model B : Claim Outcome Classification (target = claim_status, Paid/Pending/Rejected)
# Inputs: everything known BEFORE the claim is adjudicated. `risk_score` IS allowed
# (it is assigned at the visit, before billing). Post-outcome fields are banned.
# ---------------------------------------------------------------------------
MODEL_B_TARGET = "claim_status"
MODEL_B_NUMERIC = [
    "age", "length_of_stay_hours", "billed_amount", "prior_visits",
    "days_since_registration", "visit_month", "visit_dayofweek",
    "is_weekend", "is_returning_patient", "above_dept_median_cost", "chronic_flag",
]
MODEL_B_CATEGORICAL = [
    "gender", "city", "insurance_provider", "department", "visit_type",
    "age_band", "los_band", "billed_band", "risk_score",
]


def feature_columns(model: str) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature lists for 'A' or 'B'."""
    if model.upper() == "A":
        return MODEL_A_NUMERIC, MODEL_A_CATEGORICAL
    if model.upper() == "B":
        return MODEL_B_NUMERIC, MODEL_B_CATEGORICAL
    raise ValueError("model must be 'A' or 'B'")


def target_column(model: str) -> str:
    return MODEL_A_TARGET if model.upper() == "A" else MODEL_B_TARGET


def assert_no_leakage(model: str) -> None:
    """Fail loudly if a banned post-outcome column ever enters a feature list."""
    num, cat = feature_columns(model)
    leaked = set(POST_OUTCOME_COLUMNS) & set(num + cat)
    if leaked:
        raise AssertionError(f"Leakage: post-outcome columns in Model {model}: {leaked}")


def load_master() -> pd.DataFrame:
    df = pd.read_csv(config.MASTER_FEATURES_CSV, parse_dates=["visit_date", "billing_date"])
    return df


def temporal_split(df: pd.DataFrame, date_col: str = "visit_date"):
    """Train on visits strictly before TEMPORAL_CUTOFF; test on/after.

    This honours "train on the past, score the future" and prevents temporal leakage.
    """
    cutoff = pd.Timestamp(config.TEMPORAL_CUTOFF)
    train = df[df[date_col] < cutoff].copy()
    test = df[df[date_col] >= cutoff].copy()
    return train, test

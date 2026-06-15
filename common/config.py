"""
Shared configuration for the Hospital Operations & Revenue Risk Intelligence Platform.

Every phase imports paths and constants from here so that the raw data lives in a
single place and the project remains reproducible regardless of which phase folder
a script is launched from.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

# Raw datasets (provided): patients, visits, billing
PATIENTS_CSV = ROOT / "patients.csv"
VISITS_CSV = ROOT / "visits.csv"
BILLING_CSV = ROOT / "billing.csv"

# Phase directories
PHASE1 = ROOT / "phase1_sql_analytics"
PHASE2 = ROOT / "phase2_eda"
PHASE3 = ROOT / "phase3_model_development"
PHASE4 = ROOT / "phase4_evaluation_explainability"
PHASE5 = ROOT / "phase5_deployment_api"
PHASE6 = ROOT / "phase6_monitoring_governance"
PHASE7 = ROOT / "phase7_executive_presentation"

# Canonical analytics database produced in Phase 1 and reused downstream
HOSPITAL_DB = PHASE1 / "outputs" / "hospital.db"

# Curated, analysis-ready feature table produced in Phase 2 and reused by Phase 3+
MASTER_FEATURES_CSV = PHASE2 / "outputs" / "master_features.csv"

# Trained model artifacts (Phase 3) consumed by Phases 4, 5 and 6
MODEL_A_PATH = PHASE3 / "outputs" / "model_a_visit_risk.joblib"
MODEL_B_PATH = PHASE3 / "outputs" / "model_b_claim_outcome.joblib"

# ---------------------------------------------------------------------------
# Business constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# Temporal validation cut-off. The data spans 2025-01-20 .. 2026-01-20.
# Everything strictly before the cut-off is used for training; everything on/after
# is held out for testing. This mirrors "train on the past, score the future".
TEMPORAL_CUTOFF = "2025-10-01"

# Target label orderings (kept consistent across all phases / the API)
RISK_CLASSES = ["Low", "Medium", "High"]
CLAIM_CLASSES = ["Paid", "Pending", "Rejected"]

# Business-critical positive classes (what we must not miss)
RISK_CRITICAL_CLASS = "High"       # missing a High-risk visit is operationally costly
CLAIM_CRITICAL_CLASS = "Rejected"  # missing a Rejected claim is revenue leakage

# Domain vocabularies (used for schema validation in the API and drift checks)
GENDERS = ["M", "F"]
CITIES = ["Hyderabad", "Pune", "Chennai", "Bangalore", "Mumbai", "Delhi"]
INSURANCE_PROVIDERS = ["SecureLife", "HealthPlus", "CareOne", "MediCareX"]
DEPARTMENTS = ["Cardiology", "Orthopedics", "ICU", "General", "ER", "Neurology"]
VISIT_TYPES = ["ER", "OPD", "ICU"]

# Model + data versioning surfaced in API responses and audit logs
MODEL_VERSION = "1.0.0"
DATA_VERSION = "2026-01-20"

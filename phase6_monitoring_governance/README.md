# Phase 6 — Monitoring, Drift Detection & Governance

**Goal:** long-term system reliability, governance and compliance — data validation,
feature & prediction drift monitoring, audit logging, and a documented retraining
strategy for responsible AI in healthcare.

## What this phase delivers
| Artifact | Purpose |
|---|---|
| `monitoring.py` | Validation + PSI drift detection + audit logging |
| `governance.md` | Roles, assumptions, limitations, retraining playbook |
| `outputs/validation_report.json` | Pass/fail data-contract checks |
| `outputs/feature_drift_model_*.{csv,png}` | Per-feature PSI |
| `outputs/prediction_drift_model_*.png` | Prediction-distribution drift |
| `outputs/drift_report.md` | Consolidated, interpreted drift report |
| `outputs/audit_log.jsonl` | Append-only governance audit trail |

## How to run
```bash
python monitoring.py   # requires Phase 2 features + Phase 3 models
```

## Method
- **Reference window** = visits before the cutoff (what the models learned).
  **Current window** = visits on/after the cutoff (stand-in production traffic).
- **Data validation** — domain membership, ranges, non-null predictors. Result: **PASS**.
- **Drift** — Population Stability Index per feature and on predictions
  (<0.10 stable, 0.10–0.25 moderate, >0.25 significant).

## Findings
- **Prediction drift is negligible** (Model A PSI ≈ 0.024, Model B ≈ 0.002).
- **Stable clinical/financial inputs** (department, visit_type, billed_amount, age,
  LOS, insurer) all PSI < 0.1.
- **Expected, explainable drift** in calendar/history features (`visit_month`,
  `prior_visits`, `days_since_registration`) — the monitor correctly catches it; in
  production this is the trigger for **rolling-window retraining**, documented in
  `governance.md`, not a data-quality alarm.

This phase proves the platform can be *operated*, not just built — closing the MLOps
loop from deployment (Phase 5) back to data and models.

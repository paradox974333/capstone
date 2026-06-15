# Phase 6 - Monitoring & Drift Report

Run at: 2026-06-15T10:30:20.147552+00:00

## Data validation
- Overall: **PASS** (15 checks, 0 failed)


## Drift detection (reference = pre-cutoff, current = post-cutoff)

### Model A (risk_score)
- Prediction drift PSI: **0.0235** (stable)
- Features with moderate+ drift: 4 / 19
- Top feature PSI: visit_month = 21.5921 (significant)

### Model B (claim_status)
- Prediction drift PSI: **0.0018** (stable)
- Features with moderate+ drift: 4 / 20
- Top feature PSI: visit_month = 21.5921 (significant)

## Interpretation
PSI thresholds: <0.10 stable, 0.10-0.25 moderate, >0.25 significant.

- **Calendar / patient-history features drift by construction.** `visit_month`, `prior_visits`, `days_since_registration` and `is_returning_patient` show large PSI simply because the current window covers later months and more accumulated visits than the training window. The monitor correctly flags this; in production it is the signal to **retrain on a rolling window** rather than a data-quality alarm.
- **The genuine clinical / financial inputs are stable** (department, visit_type, billed_amount, age, length_of_stay, insurer all PSI < 0.1), and **prediction drift is negligible** for both models (PSI < 0.03).
- This run establishes the **baseline + tooling** that would flag genuine concept drift in production and trigger the retraining playbook in `governance.md`.

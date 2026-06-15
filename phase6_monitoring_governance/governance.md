# Phase 6 — Governance, Assumptions, Limitations & Retraining Strategy

This document is the governance backbone for deploying the Hospital Operations &
Revenue Risk Intelligence Platform responsibly in a regulated healthcare setting.

## 1. Roles & accountability
| Role | Responsibility |
|---|---|
| Model owner (Analytics & AI team) | Performance, drift response, retraining |
| Clinical sponsor | Sign-off that Model A is used as *support*, not a care gate |
| Finance sponsor | Sign-off that Model B is used for *triage*, not auto-denial |
| Data engineering | Data-contract integrity (validation checks in `monitoring.py`) |
| Compliance / DPO | Audit-log retention, fairness review, patient-data governance |

## 2. Data contract & validation
Every incoming batch is validated (`monitoring.py::validate`) for:
- **Domain membership** — gender, city, insurer, department, visit_type must be in
  the approved vocabularies (`common/config.py`).
- **Ranges** — age ∈ [0,120], length_of_stay ≥ 0, billed_amount ≥ 0, chronic_flag ∈ {0,1}.
- **Non-null predictors** — core model inputs may not be missing.

A FAIL blocks scoring and raises a data-quality ticket.

## 3. Drift monitoring
- **Metric:** Population Stability Index (PSI). Bands: <0.10 stable, 0.10–0.25
  moderate, >0.25 significant.
- **Scope:** every model feature **and** the prediction distribution.
- **Cadence:** run on each production batch / nightly; results appended to
  `outputs/audit_log.jsonl`.
- **Known, expected drift:** calendar and patient-history features (`visit_month`,
  `prior_visits`, `days_since_registration`) drift across time windows *by
  construction*. These are handled by rolling-window retraining, not treated as
  anomalies. Concept drift is judged primarily from **prediction drift** and drift in
  the stable clinical/financial inputs.

## 4. Assumptions
- The three source tables share consistent keys (enforced by Phase 1 FKs).
- `approved_amount` / `payment_days` are *structurally* missing for pending claims,
  not errors, and are **never** used as Model B inputs (leakage contract).
- The temporal cutoff (2025-10-01) approximates "train on the past, score the future".
- Synthetic dataset: feature→target signal is weak (Phase 2). Predictions are
  probabilistic decision-support, not deterministic truth.

## 5. Limitations (must be communicated to users)
- **Low predictive signal** in the current fields → metrics near majority-class
  baseline. The platform's value is in workflow, calibration, fairness and monitoring,
  plus a clear data-collection roadmap — not headline accuracy.
- **Fairness gaps** exist for Model A across city/age (Phase 4). Until closed, Model A
  output must not influence individual patient care decisions, only aggregate resource
  planning.
- Models are **not** medical devices and provide **no** clinical diagnosis.

## 6. Retraining strategy (playbook)
| Trigger | Action |
|---|---|
| Prediction PSI > 0.25, or ≥ N stable-input features moderate+ | Investigate, retrain on latest rolling window |
| Validation FAIL rate rises | Fix upstream data contract before retraining |
| New high-signal fields available (denial reason codes, prior-auth, coding completeness) | Re-engineer features, retrain, re-run Phase 4 fairness |
| Scheduled | Quarterly refresh + full Phase 4 evaluation & model-card update |

Retraining re-runs Phases 2→4 and bumps `MODEL_VERSION`; the API surfaces the new
version and the audit log records the transition.

## 7. Audit & compliance
- `outputs/audit_log.jsonl` (Phase 6) records every monitoring run.
- `phase5_deployment_api/outputs/prediction_log.jsonl` records every prediction with
  versioning metadata — supporting regulatory traceability and post-hoc review.
- Recommended retention: per local healthcare data-retention regulation; logs contain
  operational inputs and should be access-controlled.

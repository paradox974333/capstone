# Hospital Operations & Revenue Risk Intelligence Platform
### Healthcare Business Capstone — Applied AI & Machine Learning

An end-to-end, industry-aligned platform for a multi-specialty, multi-city hospital
network. It turns fragmented patient / visit / billing data into a unified
**operations & revenue-risk intelligence** system spanning SQL analytics, Python EDA,
machine-learning classification, evaluation & explainability, API deployment, and
production monitoring & governance.

> **Headline result:** the network leaks **~₹134.6M of ₹521.8M billed (~26%)**.
> Model B flags **~72% of would-be Rejected claims *before* submission**, and a
> conservative scenario estimates **~₹24M annual revenue uplift** — with much larger
> upside once denial-reason / prior-auth fields are captured and the models retrained.

## Repository layout — one folder per phase, outputs inside each
```
capstone/
├── patients.csv · visits.csv · billing.csv   # provided raw data
├── common/                                    # shared config, features, modeling, serving
├── phase1_sql_analytics/                      # SQL BI foundation  → outputs/
├── phase2_eda/                                # EDA + features     → outputs/
├── phase3_model_development/                  # Models A & B       → outputs/
├── phase4_evaluation_explainability/          # metrics, XAI, fairness, model cards
├── phase5_deployment_api/                     # FastAPI service    → outputs/
├── phase6_monitoring_governance/              # drift, validation, governance
├── phase7_executive_presentation/             # exec narrative + charts
├── run_all.py                                 # orchestrates every phase
└── requirements.txt
```
Each `phaseN_*/` folder contains its scripts, a `README.md` explaining the phase, and
an `outputs/` directory with all generated artifacts.

## Quick start
```bash
pip install -r requirements.txt
python run_all.py          # runs phases 1→7 in dependency order
# or a single phase:  python run_all.py 3
# serve the API:      uvicorn phase5_deployment_api.app:app --reload  # then /docs
```

## The phases at a glance
| Phase | Focus | Key deliverables |
|---|---|---|
| **1 — SQL Analytics** | Trusted BI foundation | `hospital.db`, 7 business views, 10 analyses |
| **2 — EDA & Data Quality** | Understand & engineer | `master_features.csv`, signal analysis, DQ report |
| **3 — Model Development** | Classification systems | Model A (visit risk), Model B (claim outcome) |
| **4 — Evaluation & XAI** | Trust & safety | metrics, SHAP/permutation, fairness, model cards |
| **5 — Deployment (MLOps)** | Production readiness | FastAPI service, schema validation, pred. logging |
| **6 — Monitoring & Governance** | Reliability & compliance | PSI drift, validation, audit log, retraining playbook |
| **Final — Executive Presentation** | Business storytelling | architecture, ROI, exec summary |

## Cross-cutting engineering principles
- **No target leakage** — post-adjudication fields (`approved_amount`, `payment_days`,
  `revenue_leakage`) are hard-banned from Model B and the contract is asserted in code.
- **Time-based validation** — train on the past (pre-2025-10-01), score the future.
- **Honest evaluation** — the synthetic data has weak feature→target signal (Phase 2);
  we report performance near baseline rather than overfitting noise, and locate the
  real value in workflow, calibration, fairness, monitoring and a data-collection
  roadmap. This *is* the responsible-AI lesson the capstone targets.
- **Single source of truth** — `common/` is shared by every phase so SQL, training,
  the API and the monitor agree on features and versions.

## The one strategic recommendation
The biggest ROI lever is **not** a fancier model — it is **capturing the fields that
actually drive claim rejections** (denial reason codes, prior-authorisation status,
coding/documentation completeness). The platform is built to absorb those fields and
retrain immediately when they arrive.

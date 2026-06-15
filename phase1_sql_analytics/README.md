# Phase 1 — SQL Analytics Layer (Business Intelligence Foundation)

**Goal:** turn the three raw operational/financial CSVs into a trusted, relational
SQL analytics layer with integrity constraints, indexes and reusable business views
that every downstream phase reads from.

## What this phase delivers
| Artifact | Purpose |
|---|---|
| `sql/schema.sql` | Relational schema: PK/FK + domain `CHECK` constraints + 9 indexes |
| `sql/views.sql` | 7 reusable business views (the BI source of truth) |
| `sql/analyses.sql` | 10 tagged business queries run on top of the views |
| `build_database.py` | Builds `hospital.db`, loads data, creates views, exports results |
| `outputs/hospital.db` | The SQLite analytics database |
| `outputs/*.csv` | One CSV per analysis (consumed by the BI/exec layer) |
| `outputs/phase1_report.md` | Human-readable roll-up of every analysis |

## How to run
```bash
pip install -r ../requirements.txt
python build_database.py
```

## Schema & integrity
- **`patients`** (5,000) → `visits` (25,000) → `billing` (25,000), one-to-many.
- Foreign keys: `visits.patient_id → patients`, `billing.visit_id → visits`.
- `CHECK` constraints enforce valid domains (gender, visit_type, claim_status,
  non-negative money, age 0–120). `approved_amount` / `payment_days` are **nullable**
  because they are only realised *after* a claim is adjudicated.
- Indexes cover every join key and group-by column used by the views.
- `PRAGMA foreign_key_check` returns **0 issues** after load.

## Business views (single source of truth)
- `v_visit_billing_master` — denormalised visit ⨝ patient ⨝ billing grain; defines
  `revenue_leakage = billed_amount − COALESCE(approved_amount, 0)`.
- `v_department_performance` — volume, acuity, length-of-stay, realization % by dept.
- `v_patient_flow_efficiency` — monthly throughput & stay by visit type.
- `v_insurance_provider_behavior` — approval/rejection rates & payment speed by payer.
- `v_revenue_realization` — billed vs approved vs leakage by claim status.
- `v_monthly_revenue_trend` — finance trend line month over month.
- `v_high_risk_revenue_exposure` — where clinical risk meets financial risk.

## Headline findings (from `outputs/`)
- **Revenue leakage ≈ ₹134.6M** of ₹521.8M billed (**~25.8%** not realised).
  - **Rejected** claims: ₹74.9M lost outright (0% approved).
  - **Pending** claims: ₹42.8M *recoverable* if collections improve.
- **Rejection rate is ~15% across all four insurers** and realization is ~74% across
  all six departments — i.e. risk is *uniform*, not concentrated. This is the first
  signal that the drivers of rejection are **not** captured by the current fields
  (revisited in Phase 2 EDA and Phase 3/4 modelling).
- Data quality: **1,318** null `approved_amount` and **790** null `payment_days`
  (pending/unpaid claims); **0** orphaned visits or bills.

> These views and CSVs feed the Phase 7 executive dashboard and provide the trusted
> base table (`v_visit_billing_master`) that the Phase 2 feature build reads from.

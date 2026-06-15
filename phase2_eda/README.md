# Phase 2 — Exploratory Data Analysis & Data Quality

**Goal:** combine the patient, visit and billing data in Python; surface trends,
risks, inefficiencies and data-quality issues; and engineer leakage-aware features
that make downstream modelling honest and decision-ready.

## What this phase delivers
| Artifact | Purpose |
|---|---|
| `eda.py` | End-to-end EDA + feature engineering pipeline |
| `outputs/master_features.csv` | Curated, leakage-aware feature table (feeds Phase 3+) |
| `outputs/data_quality_report.md` | Missing values, outliers, leakage contract |
| `outputs/eda_summary.md` | Business insights + the critical signal-strength finding |
| `outputs/*.csv` | Missing-value, outlier, numeric-summary, signal tables |
| `outputs/plots/*.png` | Distribution, outlier, target and signal charts |

## How to run
```bash
python eda.py
```

## What was analysed
1. **Missing values** — `approved_amount` (1,318) and `payment_days` (790) are
   missing for *pending/unpaid* claims. These are **structurally missing** (the
   event hasn't occurred), not errors.
2. **Distributions** — age, length-of-stay, billed/approved amounts, payment days,
   and all categoricals. Amounts are right-skewed; targets are imbalanced
   (risk: 50/30/20, claims: 60/25/15).
3. **Outliers** — IQR rule per numeric field (see `outliers.csv`). The long right
   tails on monetary fields are clinically/financially plausible, not corrupt.
4. **Signal strength** — Cramér's V (categoricals) and correlation ratio (numerics)
   between every feature and each target.

## Critical finding — weak predictive signal
The strongest feature→target association is **≈ 0.05** (billed_amount → claim_status);
every other pairing is **< 0.035**. These are far below even the "weak" threshold
(~0.1). **The recorded fields carry almost no signal for either target.**

Why this matters and how we act on it:
- It sets **realistic expectations**: Phase 3/4 models will land near the
  majority-class baseline — and we report that honestly rather than overfitting noise.
- The business value therefore lives in the **platform, calibrated probabilities,
  fairness/monitoring, and a concrete data-collection recommendation** (capture the
  fields that actually drive rejections — denial reason codes, prior-auth status,
  coding/documentation completeness), not in a headline accuracy number.

## Leakage-aware feature engineering
- **Banned as Model B predictors** (post-adjudication): `approved_amount`,
  `payment_days`, `revenue_leakage`. Retained for finance/analysis only.
- **Engineered (leakage-safe):** `prior_visits` (strictly prior), `is_returning_patient`,
  `days_since_registration`, `age_band`, `los_band`, `billed_band`, `visit_month`,
  `visit_dayofweek`, `is_weekend`, `above_dept_median_cost`.

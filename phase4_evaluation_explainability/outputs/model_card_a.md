# Model Card — Model A: Visit Risk Classification

## Overview
- **Target:** `risk_score`  →  classes ['Low', 'Medium', 'High']
- **Algorithm:** logistic_regression  (sklearn Pipeline: scaler + one-hot + classifier)
- **Model version:** 1.0.0  |  **Data version:** 2026-01-20
- **Validation:** temporal split, cutoff `2025-10-01` (train on the past, test on the future).

## Intended use
- Decision *support* for resource planning & patient prioritisation.
- **Not** an autonomous decision-maker. Outputs are probabilities for human review.

## Performance (temporal test set)
- Macro-F1: **0.352** (majority-class baseline 0.220)
- Business-critical recall — `High`: **0.206**
- Per-class precision/recall/F1: see `model_a_metrics`/this folder.

## Explainability
- Top permutation-importance features (by Δ recall on `High`): prior_visits, days_since_registration, visit_month, age, chronic_flag.
- See permutation-importance and SHAP plots in this folder.

## Fairness
- Per-group recall & selection-rate evaluated across gender, city, insurer, age band.
- Max−min disparities:
| attribute          |   recall_gap |   selection_rate_gap |
|:-------------------|-------------:|---------------------:|
| gender             |        0.085 |                0.074 |
| city               |        0.393 |                0.391 |
| insurance_provider |        0.204 |                0.194 |
| age_band           |        0.249 |                0.226 |

## Limitations & ethical considerations
- **Weak feature signal** (Phase 2): the available fields barely predict the target, so performance is near baseline. Use predictions as a *prioritisation nudge*, never as a hard gate on care or payment.
- Risk of automation bias; keep a human in the loop.
- Retrain when drift is detected (Phase 6) or when new, higher-signal fields (e.g. denial reason codes, prior-auth status) become available.

## Owner / review
- Owner: Hospital Analytics & AI team. Review cadence: quarterly or on drift alert.
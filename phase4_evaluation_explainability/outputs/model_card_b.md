# Model Card — Model B: Claim Outcome Classification

## Overview
- **Target:** `claim_status`  →  classes ['Paid', 'Pending', 'Rejected']
- **Algorithm:** logistic_regression  (sklearn Pipeline: scaler + one-hot + classifier)
- **Model version:** 1.0.0  |  **Data version:** 2026-01-20
- **Validation:** temporal split, cutoff `2025-10-01` (train on the past, test on the future).

## Intended use
- Decision *support* for pre-submission claim triage & cash-flow forecasting.
- **Not** an autonomous decision-maker. Outputs are probabilities for human review.

## Performance (temporal test set)
- Macro-F1: **0.350** (majority-class baseline 0.250)
- Business-critical recall — `Rejected`: **0.716**
- Per-class precision/recall/F1: see `model_b_metrics`/this folder.

## Explainability
- Top permutation-importance features (by Δ recall on `Rejected`): billed_band, billed_amount, age_band, age, los_band.
- See permutation-importance and SHAP plots in this folder.

## Fairness
- Per-group recall & selection-rate evaluated across gender, city, insurer, age band.
- Max−min disparities:
| attribute          |   recall_gap |   selection_rate_gap |
|:-------------------|-------------:|---------------------:|
| gender             |        0.006 |                0.015 |
| city               |        0.108 |                0.026 |
| insurance_provider |        0.054 |                0.026 |
| age_band           |        0.148 |                0.021 |

## Limitations & ethical considerations
- **Weak feature signal** (Phase 2): the available fields barely predict the target, so performance is near baseline. Use predictions as a *prioritisation nudge*, never as a hard gate on care or payment.
- Risk of automation bias; keep a human in the loop.
- Retrain when drift is detected (Phase 6) or when new, higher-signal fields (e.g. denial reason codes, prior-auth status) become available.

## Owner / review
- Owner: Hospital Analytics & AI team. Review cadence: quarterly or on drift alert.
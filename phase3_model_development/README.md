# Phase 3 — Model Development (Classification Systems)

**Goal:** build two production-oriented classifiers that support proactive hospital
decisions, using time-based validation, business-relevant features and a no-leakage
contract.

## Models
| Model | Target | Classes | Business use |
|---|---|---|---|
| **A — Visit Risk** | `risk_score` | Low / Medium / High | Resource planning, patient prioritisation |
| **B — Claim Outcome** | `claim_status` | Paid / Pending / Rejected | Reduce revenue leakage, predict cash flow |

## What this phase delivers
| Artifact | Purpose |
|---|---|
| `train_models.py` | Trains, compares, selects & persists both models |
| `outputs/model_a_visit_risk.joblib` | Fitted pipeline (preprocessing + model) + metadata |
| `outputs/model_b_claim_outcome.joblib` | Fitted pipeline + metadata |
| `outputs/model_*_metrics.json` | Full metrics, confusion matrix, candidate comparison |
| `outputs/training_summary.json` | Side-by-side roll-up |

## Methodology (responsible by design)
- **Temporal split** (`common/features.py`): train on visits **before 2025-10-01**
  (17,358), test on/after (7,642). No future information leaks into training.
- **No-leakage contract** (`assert_no_leakage`): `approved_amount`, `payment_days`,
  `revenue_leakage` are hard-banned from Model B. `claim_status` is banned from
  Model A (it occurs after the visit). The run fails fast if any slips in.
- **Pipelines**: `StandardScaler` on numerics + `OneHotEncoder(handle_unknown=ignore)`
  on categoricals, bundled with the estimator so the API applies identical transforms.
- **Class imbalance**: `class_weight="balanced"` protects the *business-critical*
  minority classes (High-risk visits, Rejected claims).
- **Model selection**: candidates = logistic regression & random forest; we pick the
  one maximising `0.5·macroF1 + 0.5·critical-recall`, and always report the
  majority-class baseline alongside.

## Results (temporal test set)
| Model | Selected | Macro-F1 | Baseline Macro-F1 | Critical recall |
|---|---|---|---|---|
| A — Visit Risk | logistic_regression | ~0.35 | 0.22 | recall(High) ≈ 0.21 |
| B — Claim Outcome | logistic_regression | ~0.35 | 0.25 | **recall(Rejected) ≈ 0.72** |

**Reading these honestly (ties back to Phase 2):** because the recorded features
carry almost no signal, overall accuracy/F1 sit close to baseline — exactly as the
EDA predicted. The genuinely useful result is **Model B recovering ~72% of Rejected
claims**: even with weak features, balanced weighting lets finance pre-screen a large
share of at-risk claims for manual review before submission. Phase 4 quantifies the
precision/recall trade-off and calibration so this is used responsibly.

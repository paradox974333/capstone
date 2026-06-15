# Phase 4 — Model Evaluation & Explainability

**Goal:** make the Phase 3 models interpretable, reliable and safe for a healthcare
setting — using both technical metrics and business-critical metrics, plus
explainability, fairness and consolidated model cards.

## What this phase delivers
| Artifact | Purpose |
|---|---|
| `evaluate.py` | Runs all evaluation, explainability & fairness analyses |
| `model_card_a.md`, `model_card_b.md` | Consolidated model cards |
| `model_*_confusion.png` | Confusion-matrix heatmaps |
| `model_*_calibration.png` | Probability-calibration curves (critical class) |
| `model_*_permutation_importance.{png,csv}` | Model-agnostic feature importance |
| `model_*_shap_summary.png` | SHAP feature-effect summary |
| `model_*_fairness.csv` / `_fairness_disparity.csv` | Per-group metrics + disparities |
| `model_*_classification_report.json` | Full precision/recall/F1 |

## How to run
```bash
python evaluate.py   # requires Phase 3 artifacts
```

## Technical + business metrics
| Model | Macro-F1 | Baseline | Business-critical recall |
|---|---|---|---|
| A — Visit Risk | 0.352 | 0.220 | recall(High) = **0.206** |
| B — Claim Outcome | 0.350 | 0.250 | recall(Rejected) = **0.716** |

We deliberately foreground **recall on the costly class** — missing a High-risk
visit or a Rejected claim is the expensive error — not just accuracy.

## Explainability
- **Permutation importance** (model-agnostic, scored on critical-class recall) is the
  primary artifact; **SHAP** summaries corroborate it. Consistent with Phase 2, no
  single feature dominates — reflecting genuinely weak signal rather than a bug.

## Fairness
Per-group recall and selection-rate are computed across **gender, city, insurance
provider and age band**, with max−min disparity reported per attribute.
- **Model A** shows a notable **city recall gap (~0.39)** and age-band gap (~0.25) —
  flagged as a watch item; driven by very small High-risk counts per city slice and
  the weak underlying signal.
- **Model B** is comparatively even (gender gap ~0.01, insurer gap ~0.05).

These gaps are documented in the model cards as limitations requiring monitoring
(Phase 6) before any operational use.

## Safety framing
Both cards state the models are **decision-support, not autonomous deciders**: weak
signal means predictions are a prioritisation nudge with a human in the loop, never a
hard gate on care or payment.

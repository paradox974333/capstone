"""
Phase 3 - Model Development (Classification Systems).

Trains both classification systems on the Phase 2 feature table using a strict
temporal split (train on the past, score the future):

  Model A - Visit Risk Classification   (Low / Medium / High)
  Model B - Claim Outcome Classification (Paid / Pending / Rejected)

For each model we:
  * enforce the no-leakage feature contract,
  * compare candidate estimators (logistic regression, random forest),
  * select the model that best balances macro-F1 with business-critical recall,
  * compare against the majority-class baseline,
  * persist the fitted sklearn Pipeline (preprocessing + model) to outputs/.

Run:  python phase3_model_development/train_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, features, modeling  # noqa: E402

OUT = config.PHASE3 / "outputs"


def train_one(model_key: str, critical_class: str, labels: list[str], artifact_path: Path):
    print(f"\n=== Model {model_key} ({features.target_column(model_key)}) ===")
    features.assert_no_leakage(model_key)  # fail fast if a banned column slipped in

    df = features.load_master()
    train_df, test_df = features.temporal_split(df)

    numeric, categorical = features.feature_columns(model_key)
    target = features.target_column(model_key)

    X_train, y_train = train_df[numeric + categorical], train_df[target]
    X_test, y_test = test_df[numeric + categorical], test_df[target]
    print(f"  train={len(X_train):,}  test={len(X_test):,}  "
          f"features={len(numeric)}num+{len(categorical)}cat")

    results = modeling.fit_and_evaluate(
        numeric, categorical, X_train, y_train, X_test, y_test, labels, critical_class
    )
    for r in results:
        print(f"  - {r.name:<20} macro_f1={r.macro_f1:.3f}  "
              f"recall[{critical_class}]={r.critical_recall:.3f}")

    best = modeling.select_best(results)
    baseline = modeling.baseline_metrics(y_train, y_test, labels)
    print(f"  -> selected: {best.name}  (baseline macro_f1={baseline['macro_f1']:.3f})")

    # Persist the fitted pipeline plus a metadata sidecar
    bundle = {
        "pipeline": best.pipeline,
        "model_key": model_key,
        "target": target,
        "labels": labels,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "critical_class": critical_class,
        "model_version": config.MODEL_VERSION,
        "data_version": config.DATA_VERSION,
        "algorithm": best.name,
        "temporal_cutoff": config.TEMPORAL_CUTOFF,
    }
    joblib.dump(bundle, artifact_path)
    print(f"  saved -> {artifact_path.relative_to(config.ROOT)}")

    metrics = {
        "model_key": model_key,
        "target": target,
        "selected_algorithm": best.name,
        "labels": labels,
        "critical_class": critical_class,
        "macro_f1": best.macro_f1,
        "critical_recall": best.critical_recall,
        "classification_report": best.report,
        "confusion_matrix": best.confusion,
        "baseline": baseline,
        "candidates": {r.name: {"macro_f1": r.macro_f1, "critical_recall": r.critical_recall}
                       for r in results},
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    (OUT / f"model_{model_key.lower()}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = train_one("A", config.RISK_CRITICAL_CLASS, config.RISK_CLASSES, config.MODEL_A_PATH)
    b = train_one("B", config.CLAIM_CRITICAL_CLASS, config.CLAIM_CLASSES, config.MODEL_B_PATH)

    summary = {
        "model_a_visit_risk": {k: a[k] for k in ["selected_algorithm", "macro_f1",
                                                 "critical_recall", "baseline"]},
        "model_b_claim_outcome": {k: b[k] for k in ["selected_algorithm", "macro_f1",
                                                    "critical_recall", "baseline"]},
    }
    (OUT / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nPhase 3 complete. Summary written to training_summary.json")


if __name__ == "__main__":
    main()

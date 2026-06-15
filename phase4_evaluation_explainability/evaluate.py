"""
Phase 4 - Model Evaluation & Explainability.

For each trained model (A: visit risk, B: claim outcome) on the temporal test set:
  * technical metrics: precision / recall / F1 (per class + macro),
  * business-critical metric: recall for High-risk visits / Rejected claims,
  * confusion-matrix heatmaps,
  * probability calibration check,
  * explainability: permutation importance (model-agnostic) + SHAP summary (best-effort),
  * fairness: per-group recall & selection-rate across gender / city / insurer / age,
  * a consolidated model card per model.

Run:  python phase4_evaluation_explainability/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, features  # noqa: E402

OUT = config.PHASE4 / "outputs"
sns.set_theme(style="whitegrid")


def load_test(model_key: str):
    df = features.load_master()
    _, test = features.temporal_split(df)
    numeric, categorical = features.feature_columns(model_key)
    target = features.target_column(model_key)
    X = test[numeric + categorical]
    y = test[target]
    return test, X, y


def plot_confusion(y, pred, labels, title, path):
    cm = confusion_matrix(y, pred, labels=labels)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar_kws={"label": "row-normalised"})
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def explain_permutation(bundle, X, y, model_key, critical_class):
    """Model-agnostic permutation importance scored on critical-class recall."""
    pipe = bundle["pipeline"]

    def scorer(estimator, Xv, yv):
        return recall_score(yv, estimator.predict(Xv),
                            labels=[critical_class], average="macro", zero_division=0)

    r = permutation_importance(pipe, X, y, n_repeats=5,
                               random_state=config.RANDOM_STATE, scoring=scorer)
    imp = (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean,
                         "std": r.importances_std})
           .sort_values("importance", ascending=False))
    imp.to_csv(OUT / f"model_{model_key.lower()}_permutation_importance.csv", index=False)

    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#2c3e50")
    plt.xlabel(f"Δ recall({critical_class}) when shuffled")
    plt.title(f"Model {model_key}: permutation importance")
    plt.tight_layout()
    plt.savefig(OUT / f"model_{model_key.lower()}_permutation_importance.png", dpi=120)
    plt.close()
    return imp


def explain_shap(bundle, X, model_key):
    """Best-effort SHAP summary on the transformed feature space (sampled)."""
    try:
        import shap
        pipe = bundle["pipeline"]
        pre = pipe.named_steps["pre"]
        clf = pipe.named_steps["clf"]
        Xt = pre.transform(X.sample(min(500, len(X)), random_state=config.RANDOM_STATE))
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        names = pre.get_feature_names_out()
        explainer = shap.LinearExplainer(clf, Xt) if hasattr(clf, "coef_") \
            else shap.Explainer(clf, Xt)
        sv = explainer(Xt)
        plt.figure()
        shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=12)
        plt.tight_layout()
        plt.savefig(OUT / f"model_{model_key.lower()}_shap_summary.png", dpi=120,
                    bbox_inches="tight")
        plt.close()
        return True
    except Exception as e:  # SHAP is optional; never fail the phase on it
        (OUT / f"model_{model_key.lower()}_shap_note.txt").write_text(
            f"SHAP summary skipped: {e}\nPermutation importance is the primary "
            "explainability artifact for this phase.")
        return False


def plot_calibration(bundle, X, y, model_key, critical_class):
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(X)
    classes = list(pipe.named_steps["clf"].classes_)
    idx = classes.index(critical_class)
    y_bin = (y.values == critical_class).astype(int)
    frac_pos, mean_pred = calibration_curve(y_bin, proba[:, idx], n_bins=10, strategy="quantile")
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    plt.plot(mean_pred, frac_pos, "o-", color="#c0392b", label=f"P({critical_class})")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed frequency")
    plt.title(f"Model {model_key}: calibration ({critical_class})")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT / f"model_{model_key.lower()}_calibration.png", dpi=120); plt.close()


def fairness_analysis(test, X, y, bundle, model_key, critical_class):
    """Per-group recall on the critical class + selection rate, across protected /
    business-relevant attributes. Reports the max-min disparity per attribute."""
    pred = bundle["pipeline"].predict(X)
    d = test.copy()
    d["_pred"] = pred
    d["_y"] = y.values
    groups = ["gender", "city", "insurance_provider", "age_band"]
    rows = []
    for g in groups:
        for val, sub in d.groupby(g):
            actual_pos = sub["_y"] == critical_class
            n_pos = int(actual_pos.sum())
            recall = (
                float(((sub["_pred"] == critical_class) & actual_pos).sum() / n_pos)
                if n_pos else np.nan
            )
            sel_rate = float((sub["_pred"] == critical_class).mean())
            rows.append({"attribute": g, "group": str(val), "n": len(sub),
                         "n_critical": n_pos,
                         f"recall_{critical_class}": round(recall, 3) if n_pos else None,
                         "selection_rate": round(sel_rate, 3)})
    fair = pd.DataFrame(rows)
    fair.to_csv(OUT / f"model_{model_key.lower()}_fairness.csv", index=False)

    # Disparity summary
    disp = []
    for g in groups:
        sub = fair[fair.attribute == g]
        rec = sub[f"recall_{critical_class}"].dropna()
        sel = sub["selection_rate"]
        disp.append({"attribute": g,
                     "recall_gap": round(float(rec.max() - rec.min()), 3) if len(rec) else None,
                     "selection_rate_gap": round(float(sel.max() - sel.min()), 3)})
    disp_df = pd.DataFrame(disp)
    disp_df.to_csv(OUT / f"model_{model_key.lower()}_fairness_disparity.csv", index=False)
    return fair, disp_df


def write_model_card(model_key, bundle, report, imp, disp_df, baseline, critical_class):
    name = {"A": "Visit Risk Classification", "B": "Claim Outcome Classification"}[model_key]
    target = bundle["target"]
    macro_f1 = report["macro avg"]["f1-score"]
    crit_recall = report[critical_class]["recall"]
    top_feats = ", ".join(imp.head(5)["feature"])
    lines = [
        f"# Model Card — Model {model_key}: {name}",
        "",
        "## Overview",
        f"- **Target:** `{target}`  →  classes {bundle['labels']}",
        f"- **Algorithm:** {bundle['algorithm']}  (sklearn Pipeline: scaler + one-hot + classifier)",
        f"- **Model version:** {bundle['model_version']}  |  **Data version:** {bundle['data_version']}",
        f"- **Validation:** temporal split, cutoff `{bundle['temporal_cutoff']}` "
        "(train on the past, test on the future).",
        "",
        "## Intended use",
        f"- Decision *support* for {'resource planning & patient prioritisation' if model_key=='A' else 'pre-submission claim triage & cash-flow forecasting'}.",
        "- **Not** an autonomous decision-maker. Outputs are probabilities for human review.",
        "",
        "## Performance (temporal test set)",
        f"- Macro-F1: **{macro_f1:.3f}** (majority-class baseline {baseline['macro_f1']:.3f})",
        f"- Business-critical recall — `{critical_class}`: **{crit_recall:.3f}**",
        f"- Per-class precision/recall/F1: see `model_{model_key.lower()}_metrics`/this folder.",
        "",
        "## Explainability",
        f"- Top permutation-importance features (by Δ recall on `{critical_class}`): {top_feats}.",
        "- See permutation-importance and SHAP plots in this folder.",
        "",
        "## Fairness",
        "- Per-group recall & selection-rate evaluated across gender, city, insurer, age band.",
        "- Max−min disparities:",
        disp_df.to_markdown(index=False),
        "",
        "## Limitations & ethical considerations",
        "- **Weak feature signal** (Phase 2): the available fields barely predict the "
        "target, so performance is near baseline. Use predictions as a *prioritisation "
        "nudge*, never as a hard gate on care or payment.",
        "- Risk of automation bias; keep a human in the loop.",
        "- Retrain when drift is detected (Phase 6) or when new, higher-signal fields "
        "(e.g. denial reason codes, prior-auth status) become available.",
        "",
        "## Owner / review",
        "- Owner: Hospital Analytics & AI team. Review cadence: quarterly or on drift alert.",
    ]
    (OUT / f"model_card_{model_key.lower()}.md").write_text("\n".join(lines))


def evaluate_model(model_key, artifact, critical_class, labels):
    print(f"\n=== Evaluating Model {model_key} ===")
    bundle = joblib.load(artifact)
    test, X, y = load_test(model_key)
    pred = bundle["pipeline"].predict(X)

    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    (OUT / f"model_{model_key.lower()}_classification_report.json").write_text(
        json.dumps(report, indent=2))
    plot_confusion(y, pred, labels, f"Model {model_key} confusion matrix",
                   OUT / f"model_{model_key.lower()}_confusion.png")

    imp = explain_permutation(bundle, X, y, model_key, critical_class)
    explain_shap(bundle, X, model_key)
    plot_calibration(bundle, X, y, model_key, critical_class)
    _, disp_df = fairness_analysis(test, X, y, bundle, model_key, critical_class)

    # baseline for the card
    train, _ = features.temporal_split(features.load_master())
    from common.modeling import baseline_metrics
    baseline = baseline_metrics(train[features.target_column(model_key)], y, labels)

    write_model_card(model_key, bundle, report, imp, disp_df, baseline, critical_class)
    print(f"  macro-F1={report['macro avg']['f1-score']:.3f}  "
          f"recall[{critical_class}]={report[critical_class]['recall']:.3f}")
    print(f"  fairness recall gaps: "
          + ", ".join(f"{r.attribute}={r.recall_gap}" for r in disp_df.itertuples()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evaluate_model("A", config.MODEL_A_PATH, config.RISK_CRITICAL_CLASS, config.RISK_CLASSES)
    evaluate_model("B", config.MODEL_B_PATH, config.CLAIM_CRITICAL_CLASS, config.CLAIM_CLASSES)
    print("\nPhase 4 complete.")


if __name__ == "__main__":
    main()

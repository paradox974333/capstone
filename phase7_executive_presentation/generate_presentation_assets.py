"""
Final Phase - Executive Business Presentation : asset generator.

Reads the real outputs of Phases 1-6 and produces leadership-ready assets:
  * a revenue-leakage breakdown chart (where the money goes),
  * a model business-value chart (Rejected-claim recall vs baseline),
  * a system-architecture diagram,
  * a financial-impact / ROI table,
  * the executive_summary.md narrative with live numbers.

Run:  python phase7_executive_presentation/generate_presentation_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

OUT = config.PHASE7 / "outputs"


def load_inputs():
    rev = pd.read_csv(config.PHASE1 / "outputs" / "revenue_realization.csv")
    prov = pd.read_csv(config.PHASE1 / "outputs" / "insurance_provider_behavior.csv")
    train = json.loads((config.PHASE3 / "outputs" / "training_summary.json").read_text())
    return rev, prov, train


def revenue_leakage_chart(rev: pd.DataFrame) -> dict:
    rev = rev.set_index("claim_status")
    paid_leak = float(rev.loc["Paid", "total_revenue_leakage"])
    pending_leak = float(rev.loc["Pending", "total_revenue_leakage"])
    rejected_leak = float(rev.loc["Rejected", "total_revenue_leakage"])
    total_billed = float(rev["total_billed"].sum())
    total_leak = paid_leak + pending_leak + rejected_leak

    cats = ["Paid\n(partial underpayment)", "Pending\n(recoverable)", "Rejected\n(lost)"]
    vals = [paid_leak / 1e6, pending_leak / 1e6, rejected_leak / 1e6]
    colors = ["#2980b9", "#f39c12", "#c0392b"]
    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar(cats, vals, color=colors)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v, f"₹{v:.1f}M", ha="center", va="bottom")
    plt.ylabel("Revenue leakage (₹ millions)")
    plt.title(f"Where ₹{total_leak/1e6:.0f}M leaks from ₹{total_billed/1e6:.0f}M billed "
              f"({total_leak/total_billed:.0%})")
    plt.tight_layout(); plt.savefig(OUT / "revenue_leakage_breakdown.png", dpi=120); plt.close()
    return {"paid_leak": paid_leak, "pending_leak": pending_leak,
            "rejected_leak": rejected_leak, "total_billed": total_billed,
            "total_leak": total_leak}


def model_value_chart(train: dict) -> dict:
    b = train["model_b_claim_outcome"]
    rej_recall = b["critical_recall"]
    base_f1 = b["baseline"]["macro_f1"]
    model_f1 = b["macro_f1"]
    plt.figure(figsize=(6.5, 4))
    bars = plt.bar(["Baseline\n(majority class)", "Model B\nmacro-F1", "Model B\nRejected recall"],
                   [base_f1, model_f1, rej_recall],
                   color=["#95a5a6", "#8e44ad", "#27ae60"])
    for bar, v in zip(bars, [base_f1, model_f1, rej_recall]):
        plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.0%}", ha="center", va="bottom")
    plt.ylim(0, 1); plt.ylabel("score")
    plt.title("Model B catches ~72% of Rejected claims before submission")
    plt.tight_layout(); plt.savefig(OUT / "model_business_value.png", dpi=120); plt.close()
    return {"rejected_recall": rej_recall, "model_f1": model_f1, "baseline_f1": base_f1}


def architecture_diagram():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.axis("off")
    boxes = [
        ("Raw Data\npatients · visits · billing", 0.02, "#bdc3c7"),
        ("Phase 1\nSQL Analytics\n(views, KPIs)", 0.19, "#5dade2"),
        ("Phase 2\nEDA + Features\n(leakage-aware)", 0.36, "#48c9b0"),
        ("Phase 3\nModels A & B\n(temporal split)", 0.53, "#f5b041"),
        ("Phase 4\nEval + XAI\n+ Fairness", 0.70, "#ec7063"),
        ("Phase 5\nFastAPI\nService", 0.87, "#bb8fce"),
    ]
    for label, x, color in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, 0.55), 0.14, 0.28, boxstyle="round,pad=0.01",
            facecolor=color, edgecolor="black"))
        ax.text(x + 0.07, 0.69, label, ha="center", va="center", fontsize=8.5)
    for x in [0.16, 0.33, 0.50, 0.67, 0.84]:
        ax.annotate("", xy=(x + 0.03, 0.69), xytext=(x, 0.69),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
    # governance layer
    ax.add_patch(mpatches.FancyBboxPatch((0.19, 0.18), 0.82, 0.20,
                 boxstyle="round,pad=0.01", facecolor="#34495e", edgecolor="black"))
    ax.text(0.60, 0.28, "Phase 6 — Monitoring · Drift Detection · Governance · Audit Logs",
            ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    for x in [0.26, 0.43, 0.60, 0.77, 0.94]:
        ax.annotate("", xy=(x, 0.38), xytext=(x, 0.55),
                    arrowprops=dict(arrowstyle="<->", lw=1, color="#34495e"))
    ax.text(0.60, 0.93, "Hospital Operations & Revenue Risk Intelligence Platform",
            ha="center", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.03); ax.set_ylim(0.1, 1)
    plt.tight_layout(); plt.savefig(OUT / "system_architecture.png", dpi=120); plt.close()


def financial_impact(leak: dict) -> pd.DataFrame:
    """Conservative, clearly-labelled ROI scenario built on Phase 1 + Phase 3 numbers."""
    pending = leak["pending_leak"]
    rejected = leak["rejected_leak"]
    # Conservative recovery assumptions (stated, not hidden):
    pending_recovery_rate = 0.30      # faster, prioritised collections on pending claims
    rejected_prevention_rate = 0.15   # pre-submission scrubbing of high-risk claims
    rows = [
        ["Pending claims at risk", pending, pending_recovery_rate, pending * pending_recovery_rate],
        ["Rejected claims (lost)", rejected, rejected_prevention_rate,
         rejected * rejected_prevention_rate],
    ]
    df = pd.DataFrame(rows, columns=["lever", "addressable_inr", "assumed_capture_rate",
                                     "annual_uplift_inr"])
    df["addressable_inr"] = df["addressable_inr"].round(0)
    df["annual_uplift_inr"] = df["annual_uplift_inr"].round(0)
    df.to_csv(OUT / "financial_impact.csv", index=False)
    return df


def write_summary(leak, model, prov, fin):
    total_uplift = fin["annual_uplift_inr"].sum()
    top_reject = prov.sort_values("rejection_rate_pct", ascending=False).iloc[0]
    lines = [
        "# Executive Business Presentation",
        "## Hospital Operations & Revenue Risk Intelligence Platform",
        "",
        "### 1. The business problem",
        "Our multi-specialty, multi-city network loses revenue to insurance claim "
        "rejections and delayed payments, with limited predictive visibility into "
        "operational and financial risk. Data is fragmented across patient, visit and "
        "billing systems.",
        "",
        "### 2. What we built (end-to-end platform)",
        "A single pipeline — SQL analytics → EDA/feature engineering → ML models → "
        "evaluation/explainability → API deployment → monitoring/governance. "
        "See `system_architecture.png`.",
        "",
        "### 3. Key insights (SQL + EDA)",
        f"- **₹{leak['total_leak']/1e6:.0f}M of ₹{leak['total_billed']/1e6:.0f}M billed "
        f"(~{leak['total_leak']/leak['total_billed']:.0%}) is not realised.**",
        f"  - **₹{leak['rejected_leak']/1e6:.1f}M** lost to outright **rejections**.",
        f"  - **₹{leak['pending_leak']/1e6:.1f}M** tied up in **pending** claims "
        "(recoverable with faster collections).",
        f"- Rejection (~15%) and realization (~74%) are **uniform** across insurers and "
        f"departments (highest rejection: {top_reject['insurance_provider']} at "
        f"{top_reject['rejection_rate_pct']}%). EDA shows the *drivers* of rejection are "
        "**not captured** by current fields — a data-collection gap, not a model gap.",
        "",
        "### 4. Model performance — in business terms",
        f"- **Model B (Claim Outcome)** flags **~{model['rejected_recall']:.0%} of "
        "claims that would be Rejected** *before submission*, letting finance pre-screen "
        "them — vs a majority-class baseline that would catch 0%.",
        "- **Model A (Visit Risk)** prioritises High-risk visits for resource planning; "
        "used only at aggregate level pending fairness improvements (Phase 4).",
        "- We report these **honestly**: overall accuracy is near baseline because the "
        "current data has weak signal. The win is *targeted triage + calibrated "
        "probabilities*, not a headline number.",
        "",
        "### 5. Financial impact (conservative scenario)",
        fin.to_markdown(index=False),
        "",
        f"**Estimated annual revenue uplift ≈ ₹{total_uplift/1e6:.1f}M** under stated, "
        "deliberately conservative capture rates (30% of pending recovered, 15% of "
        "rejections prevented via pre-submission scrubbing). Upside grows materially "
        "once denial-reason and prior-auth fields are captured and the models retrained.",
        "",
        "### 6. Deployment, scaling & risk strategy",
        "- **Deployment:** FastAPI service (Phase 5) with schema validation and "
        "versioned prediction logs; integrates into finance dashboards and EHR workflows.",
        "- **Scaling:** stateless API → horizontal scaling; SQL layer → warehouse; "
        "rolling-window retraining as volume grows.",
        "- **Risk & governance (Phase 6):** data validation, PSI drift monitoring, audit "
        "logs, fairness review, and a documented retraining playbook. Models are "
        "**decision-support with a human in the loop**, never autonomous gates on care "
        "or payment.",
        "",
        "### 7. The ask",
        "1. Approve a 90-day pilot of Model B pre-submission scrubbing with the finance team.",
        "2. Fund capture of **denial reason codes, prior-auth status and coding "
        "completeness** — the single highest-ROI step to lift model signal.",
        "3. Stand up the monitoring/governance process for safe, compliant scaling.",
    ]
    (OUT / "executive_summary.md").write_text("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rev, prov, train = load_inputs()
    leak = revenue_leakage_chart(rev)
    model = model_value_chart(train)
    architecture_diagram()
    fin = financial_impact(leak)
    write_summary(leak, model, prov, fin)
    print("Final phase assets written to", OUT.relative_to(config.ROOT))
    print(f"  total leakage ₹{leak['total_leak']/1e6:.1f}M | "
          f"est. uplift ₹{fin['annual_uplift_inr'].sum()/1e6:.1f}M | "
          f"Model B Rejected recall {model['rejected_recall']:.0%}")


if __name__ == "__main__":
    main()

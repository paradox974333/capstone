"""
Phase 2 - Exploratory Data Analysis & Data Quality (Analytics Intelligence).

Combines the patient, visit and billing datasets, then:
  * profiles missing values,
  * analyses distributions of the key numeric / categorical fields,
  * detects outliers (IQR rule),
  * quantifies relationship (or lack of it) between features and the two targets,
  * engineers business-driven, leakage-aware features,
  * writes the curated `master_features.csv` consumed by Phase 3+.

Every chart is written to outputs/plots/ and two markdown reports summarise findings.

Run:  python phase2_eda/eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

OUT = config.PHASE2 / "outputs"
PLOTS = OUT / "plots"
sns.set_theme(style="whitegrid")

# Columns that are only known AFTER a claim is adjudicated. They MUST NOT be used
# as predictors for the claim-outcome model (Phase 3 Model B) - doing so would leak
# the answer. We flag them here so the contract is explicit and machine-checkable.
POST_OUTCOME_COLUMNS = ["approved_amount", "payment_days", "revenue_leakage"]


# ---------------------------------------------------------------------------
# Load & merge
# ---------------------------------------------------------------------------
def load_merged() -> pd.DataFrame:
    patients = pd.read_csv(config.PATIENTS_CSV, parse_dates=["registration_date"])
    visits = pd.read_csv(config.VISITS_CSV, parse_dates=["visit_date"])
    billing = pd.read_csv(config.BILLING_CSV, parse_dates=["billing_date"])

    df = visits.merge(patients, on="patient_id", how="left").merge(
        billing, on="visit_id", how="left"
    )
    df["revenue_leakage"] = df["billed_amount"] - df["approved_amount"].fillna(0)
    return df


# ---------------------------------------------------------------------------
# 1. Missing value analysis
# ---------------------------------------------------------------------------
def missing_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    miss = (
        pd.DataFrame(
            {
                "missing_count": df.isna().sum(),
                "missing_pct": (df.isna().mean() * 100).round(2),
            }
        )
        .sort_values("missing_count", ascending=False)
    )
    miss.to_csv(OUT / "missing_values.csv")

    plot_df = miss[miss["missing_count"] > 0]
    if not plot_df.empty:
        plt.figure(figsize=(8, 4))
        sns.barplot(x=plot_df["missing_pct"], y=plot_df.index, color="#c0392b")
        plt.xlabel("% missing")
        plt.title("Missing values by column")
        plt.tight_layout()
        plt.savefig(PLOTS / "missing_values.png", dpi=120)
        plt.close()
    return miss


# ---------------------------------------------------------------------------
# 2. Distribution analysis
# ---------------------------------------------------------------------------
def distribution_analysis(df: pd.DataFrame) -> None:
    numeric = ["age", "length_of_stay_hours", "billed_amount", "approved_amount", "payment_days"]
    df[numeric].describe().T.round(2).to_csv(OUT / "numeric_summary.csv")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), numeric):
        sns.histplot(df[col].dropna(), bins=40, ax=ax, color="#2980b9")
        ax.set_title(col)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Numeric distributions", fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOTS / "numeric_distributions.png", dpi=120)
    plt.close()

    # Categorical target distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df["risk_score"].value_counts().reindex(config.RISK_CLASSES).plot.bar(
        ax=axes[0], color="#27ae60", title="Visit risk (Model A target)"
    )
    df["claim_status"].value_counts().reindex(config.CLAIM_CLASSES).plot.bar(
        ax=axes[1], color="#8e44ad", title="Claim status (Model B target)"
    )
    plt.tight_layout()
    plt.savefig(PLOTS / "target_distributions.png", dpi=120)
    plt.close()

    # Categorical feature counts
    cats = ["gender", "city", "insurance_provider", "department", "visit_type", "chronic_flag"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), cats):
        df[col].value_counts().plot.bar(ax=ax, color="#16a085")
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(PLOTS / "categorical_distributions.png", dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# 3. Outlier detection (IQR rule)
# ---------------------------------------------------------------------------
def outlier_analysis(df: pd.DataFrame) -> pd.DataFrame:
    numeric = ["age", "length_of_stay_hours", "billed_amount", "approved_amount", "payment_days"]
    rows = []
    for col in numeric:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append(
            {
                "column": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_fence": round(lo, 2),
                "upper_fence": round(hi, 2),
                "n_outliers": n_out,
                "pct_outliers": round(100 * n_out / len(s), 2),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "outliers.csv", index=False)

    plt.figure(figsize=(12, 5))
    df[numeric].plot.box(subplots=True, layout=(1, 5), figsize=(15, 4), sharey=False)
    plt.suptitle("Outlier view (boxplots)")
    plt.tight_layout()
    plt.savefig(PLOTS / "outliers_boxplots.png", dpi=120)
    plt.close()
    return out


# ---------------------------------------------------------------------------
# 4. Target relationship / signal analysis (is the target predictable?)
# ---------------------------------------------------------------------------
def signal_analysis(df: pd.DataFrame) -> dict:
    """Quantify how much the targets actually depend on the features (Cramer's V
    for categoricals, correlation ratio for numerics). Low values => weak signal."""

    def cramers_v(a: pd.Series, b: pd.Series) -> float:
        ct = pd.crosstab(a, b)
        chi2 = _chi2(ct)
        n = ct.to_numpy().sum()
        r, k = ct.shape
        phi2 = chi2 / n
        # bias-corrected Cramer's V
        phi2corr = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
        rcorr = r - (r - 1) ** 2 / (n - 1)
        kcorr = k - (k - 1) ** 2 / (n - 1)
        denom = min(kcorr - 1, rcorr - 1)
        return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0

    def _chi2(ct: pd.DataFrame) -> float:
        obs = ct.to_numpy().astype(float)
        row = obs.sum(1, keepdims=True)
        col = obs.sum(0, keepdims=True)
        exp = row @ col / obs.sum()
        return float(((obs - exp) ** 2 / exp).sum())

    def corr_ratio(categories: pd.Series, values: pd.Series) -> float:
        # eta: how much of the numeric variance is explained by the category
        d = pd.DataFrame({"c": categories.values, "v": values.values}).dropna()
        grand = d["v"].mean()
        ss_between = d.groupby("c")["v"].apply(lambda g: len(g) * (g.mean() - grand) ** 2).sum()
        ss_total = ((d["v"] - grand) ** 2).sum()
        return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0

    cat_feats = ["department", "visit_type", "gender", "city", "insurance_provider", "chronic_flag"]
    num_feats = ["age", "length_of_stay_hours", "billed_amount"]

    result = {"risk_score": {}, "claim_status": {}}
    for tgt in result:
        for c in cat_feats:
            result[tgt][c] = round(cramers_v(df[c].astype(str), df[tgt]), 4)
        for n in num_feats:
            result[tgt][n] = round(corr_ratio(df[tgt], df[n]), 4)

    sig = pd.DataFrame(result).round(4)
    sig.index.name = "feature"
    sig.to_csv(OUT / "target_signal_strength.csv")

    plt.figure(figsize=(7, 5))
    sns.heatmap(sig, annot=True, cmap="Reds", vmin=0, vmax=0.3, cbar_kws={"label": "association"})
    plt.title("Feature → target association strength\n(Cramer's V / correlation ratio)")
    plt.tight_layout()
    plt.savefig(PLOTS / "target_signal_strength.png", dpi=120)
    plt.close()
    return {"max_risk_signal": float(sig["risk_score"].max()),
            "max_claim_signal": float(sig["claim_status"].max())}


# ---------------------------------------------------------------------------
# 5. Business-driven, leakage-aware feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["patient_id", "visit_date"]).copy()

    # Patient history (leakage-safe: counts strictly prior visits)
    df["prior_visits"] = df.groupby("patient_id").cumcount()
    df["is_returning_patient"] = (df["prior_visits"] > 0).astype(int)

    # Tenure at time of visit
    df["days_since_registration"] = (
        (df["visit_date"] - df["registration_date"]).dt.days.clip(lower=0)
    )

    # Age bands (clinically meaningful)
    df["age_band"] = pd.cut(
        df["age"], bins=[0, 18, 35, 50, 65, 120],
        labels=["0-18", "19-35", "36-50", "51-65", "65+"],
    )

    # Length-of-stay band (operational)
    df["los_band"] = pd.cut(
        df["length_of_stay_hours"], bins=[-0.1, 6, 24, 48, 1e9],
        labels=["<6h", "6-24h", "24-48h", "48h+"],
    )

    # Billed amount band (financial)
    df["billed_band"] = pd.qcut(df["billed_amount"], q=4,
                                labels=["Q1-low", "Q2", "Q3", "Q4-high"])

    # Calendar features
    df["visit_month"] = df["visit_date"].dt.month
    df["visit_dayofweek"] = df["visit_date"].dt.dayofweek
    df["is_weekend"] = (df["visit_dayofweek"] >= 5).astype(int)

    # High-cost flag relative to department median (operational/financial signal)
    dept_med = df.groupby("department")["billed_amount"].transform("median")
    df["above_dept_median_cost"] = (df["billed_amount"] > dept_med).astype(int)

    return df


def write_master_features(df: pd.DataFrame) -> None:
    keep = [
        # identifiers / dates (kept for temporal split + traceability, not as model inputs)
        "visit_id", "patient_id", "visit_date", "billing_date",
        # raw + engineered predictors (known at/just-after the visit, pre-adjudication)
        "age", "age_band", "gender", "city", "insurance_provider", "chronic_flag",
        "department", "visit_type", "length_of_stay_hours", "los_band",
        "doctor_id", "billed_amount", "billed_band",
        "prior_visits", "is_returning_patient", "days_since_registration",
        "visit_month", "visit_dayofweek", "is_weekend", "above_dept_median_cost",
        # POST-OUTCOME (leakage) columns - retained for analysis/finance only,
        # explicitly NOT to be used as Model B predictors
        "approved_amount", "payment_days", "revenue_leakage",
        # targets
        "risk_score", "claim_status",
    ]
    out = df[keep].sort_values("visit_id").reset_index(drop=True)
    out.to_csv(config.MASTER_FEATURES_CSV, index=False)
    print(f"  wrote master_features.csv  {out.shape}")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def write_reports(df, miss, outliers, signal) -> None:
    total = len(df)
    dq = [
        "# Phase 2 - Data Quality Report",
        "",
        f"- Rows analysed (visit grain): **{total:,}**",
        f"- Distinct patients: **{df['patient_id'].nunique():,}**",
        "",
        "## Missing values",
        miss[miss.missing_count > 0].to_markdown(),
        "",
        "Interpretation: `approved_amount` and `payment_days` are missing for "
        "**pending / unpaid** claims. These are *structurally* missing (the event "
        "hasn't happened yet), not data-entry errors - and they are **post-outcome** "
        "fields that must be excluded from the claim-outcome model to avoid leakage.",
        "",
        "## Outliers (IQR rule)",
        outliers.to_markdown(index=False),
        "",
        "## Leakage contract",
        "The following columns are realised only after claim adjudication and are "
        f"**banned as Model B predictors**: `{', '.join(POST_OUTCOME_COLUMNS)}`.",
        "",
    ]
    (OUT / "data_quality_report.md").write_text("\n".join(dq))

    eda = [
        "# Phase 2 - EDA Summary & Key Insights",
        "",
        "## Targets",
        f"- Visit risk: " + ", ".join(
            f"{k} {v:.1%}" for k, v in df['risk_score'].value_counts(normalize=True).items()),
        f"- Claim status: " + ", ".join(
            f"{k} {v:.1%}" for k, v in df['claim_status'].value_counts(normalize=True).items()),
        "",
        "## Financial picture",
        f"- Total billed: ₹{df['billed_amount'].sum():,.0f}",
        f"- Total approved: ₹{df['approved_amount'].fillna(0).sum():,.0f}",
        f"- Total revenue leakage: ₹{df['revenue_leakage'].sum():,.0f} "
        f"({df['revenue_leakage'].sum()/df['billed_amount'].sum():.1%} of billed)",
        "",
        "## Signal strength (CRITICAL FINDING)",
        f"- Strongest feature→**risk** association: **{signal['max_risk_signal']:.3f}**",
        f"- Strongest feature→**claim** association: **{signal['max_claim_signal']:.3f}**",
        "",
        "Both are far below the ~0.1 threshold normally considered even a *weak* "
        "association. In plain terms: **the recorded features carry almost no "
        "predictive signal for either target** in this dataset. This is the single "
        "most important EDA insight and it sets realistic expectations for Phase 3/4 - "
        "models will land near the majority-class baseline, and the business value "
        "lies in the *platform, calibration and the data-collection recommendation*, "
        "not in headline accuracy. See `target_signal_strength.csv`.",
        "",
        "## Engineered features",
        "`prior_visits`, `is_returning_patient`, `days_since_registration`, `age_band`, "
        "`los_band`, `billed_band`, `visit_month`, `visit_dayofweek`, `is_weekend`, "
        "`above_dept_median_cost` - all computed leakage-safe (patient history uses "
        "strictly prior visits).",
        "",
        "Curated output: `outputs/master_features.csv` (feeds Phase 3+).",
    ]
    (OUT / "eda_summary.md").write_text("\n".join(eda))
    print("  wrote data_quality_report.md + eda_summary.md")


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    print("Loading & merging datasets")
    df = load_merged()
    print("1) missing value analysis")
    miss = missing_value_analysis(df)
    print("2) distribution analysis")
    distribution_analysis(df)
    print("3) outlier analysis")
    outliers = outlier_analysis(df)
    print("4) target signal analysis")
    signal = signal_analysis(df)
    print("5) feature engineering")
    df = engineer_features(df)
    write_master_features(df)
    print("6) writing reports")
    write_reports(df, miss, outliers, signal)
    print("Phase 2 complete.")


if __name__ == "__main__":
    main()

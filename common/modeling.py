"""
Shared modelling helpers: preprocessing pipeline, model zoo, metrics.

Used by Phase 3 (training) and Phase 4 (evaluation) so the exact same preprocessing
and metric definitions are applied everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Impute-free is unsafe; scale numerics and one-hot encode categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), categorical),
        ],
        remainder="drop",
    )


def model_zoo() -> dict[str, object]:
    """Candidate estimators. class_weight='balanced' protects minority-class recall,
    which is the business-critical metric (High-risk visits, Rejected claims)."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=20,
            class_weight="balanced", n_jobs=-1, random_state=config.RANDOM_STATE,
        ),
    }


@dataclass
class TrainResult:
    name: str
    pipeline: Pipeline
    macro_f1: float
    critical_recall: float
    report: dict = field(default_factory=dict)
    confusion: list = field(default_factory=list)
    labels: list = field(default_factory=list)


def fit_and_evaluate(
    numeric: list[str],
    categorical: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: list[str],
    critical_class: str,
) -> list[TrainResult]:
    """Fit every candidate model and score it on the temporal test set."""
    results: list[TrainResult] = []
    for name, est in model_zoo().items():
        pipe = Pipeline(
            [("pre", build_preprocessor(numeric, categorical)), ("clf", est)]
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        macro_f1 = f1_score(y_test, pred, average="macro", labels=labels, zero_division=0)
        crit_recall = recall_score(
            y_test, pred, labels=[critical_class], average="macro", zero_division=0
        )
        rep = classification_report(
            y_test, pred, labels=labels, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, pred, labels=labels).tolist()
        results.append(
            TrainResult(name, pipe, float(macro_f1), float(crit_recall), rep, cm, labels)
        )
    return results


def select_best(results: list[TrainResult]) -> TrainResult:
    """Pick the model that best balances overall macro-F1 with the business-critical
    recall. We weight critical recall heavily because missing a High-risk visit or a
    Rejected claim is the expensive error."""
    return max(results, key=lambda r: 0.5 * r.macro_f1 + 0.5 * r.critical_recall)


def baseline_metrics(y_train: pd.Series, y_test: pd.Series, labels: list[str]) -> dict:
    """Majority-class baseline for honest comparison."""
    majority = y_train.value_counts().idxmax()
    pred = pd.Series([majority] * len(y_test), index=y_test.index)
    return {
        "strategy": f"always predict '{majority}'",
        "accuracy": float((pred.values == y_test.values).mean()),
        "macro_f1": float(f1_score(y_test, pred, average="macro", labels=labels, zero_division=0)),
    }

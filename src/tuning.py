"""Hyperparameter tuning using GridSearchCV with Stratified K-Fold Cross-Validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.config import CV_FOLDS, RANDOM_STATE, RESULTS_DIR
from src.evaluation import build_model_pipeline


def get_tuning_specs() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Define estimators and parameter grids for GridSearchCV."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
        ),
        "Support Vector Machine": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__kernel": ["linear", "rbf"],
                "classifier__gamma": ["scale", "auto"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200, 300],
                "classifier__max_depth": [None, 4, 6, 8],
                "classifier__min_samples_split": [2, 5, 10],
            },
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [3, 5, 7, 9, 11, 15],
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"],
            },
        ),
    }


def run_hyperparameter_tuning(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    n_splits: int = CV_FOLDS,
    scoring: str = "roc_auc",
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Tune models via GridSearchCV and evaluate the best estimators on the test set."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    specs = get_tuning_specs()

    tuning_results: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []

    for name, (estimator, param_grid) in specs.items():
        pipe = build_model_pipeline(estimator)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        test_metrics = {
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_test, y_prob)),
        }

        clean_params = {
            k.replace("classifier__", ""): v
            for k, v in grid.best_params_.items()
        }

        tuning_results[name] = {
            "optimization_metric": scoring,
            "best_cv_score": float(grid.best_score_),
            "best_params": clean_params,
            "test_metrics": test_metrics,
        }

        comparison_rows.append(
            {
                "Model": name,
                "Best_CV_ROC_AUC": float(grid.best_score_),
                **test_metrics,
                "Best_Params": json.dumps(clean_params),
            }
        )

    tuned_df = pd.DataFrame(comparison_rows).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    tuned_df.to_csv(results_dir / "tuned_models_comparison.csv", index=False)

    best_overall = tuned_df.iloc[0].to_dict()
    output = {
        "optimization_metric": scoring,
        "cv_folds": n_splits,
        "models": tuning_results,
        "best_overall_model": best_overall,
    }

    with open(results_dir / "hyperparameter_tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


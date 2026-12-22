"""Classification model evaluation and Stratified K-Fold Cross-Validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, FIGURES_DIR, RANDOM_STATE, RESULTS_DIR
from src.preprocessing import build_preprocessing_pipeline

sns.set_theme(style="whitegrid", context="notebook")


def get_base_models() -> dict[str, Any]:
    """Return the five baseline classification estimators."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Support Vector Machine": SVC(kernel="linear", probability=True, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    }


def build_model_pipeline(estimator: Any, imputation_strategy: str = "median") -> Pipeline:
    """Wrap an estimator with the leak-free preprocessing pipeline."""
    prep = build_preprocessing_pipeline(imputation_strategy=imputation_strategy)
    return Pipeline(steps=[("preprocessor", prep), ("classifier", clone(estimator))])


def evaluate_classifiers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Train, evaluate, and plot metrics for all five classification models."""
    models = get_base_models()
    metrics_rows: list[dict[str, Any]] = []
    reports: dict[str, str] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    conf_matrices: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        pipe = build_model_pipeline(estimator)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob))

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "ROC-AUC": auc,
            }
        )
        reports[name] = classification_report(
            y_test,
            y_pred,
            target_names=["Non-Diabetic (0)", "Diabetic (1)"],
            digits=4,
        )
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        conf_matrices[name] = confusion_matrix(y_test, y_pred)

    results_df = pd.DataFrame(metrics_rows).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(results_dir / "classification_results.csv", index=False)

    with open(results_dir / "classification_reports.txt", "w", encoding="utf-8") as f:
        for name, rep in reports.items():
            f.write(f"=== {name} ===\n{rep}\n\n")

    # Plot 6: Confusion Matrices
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    for idx, (name, cm) in enumerate(conf_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes_flat[idx],
            xticklabels=["Non-Diabetic", "Diabetic"],
            yticklabels=["Non-Diabetic", "Diabetic"],
        )
        axes_flat[idx].set_title(name)
        axes_flat[idx].set_xlabel("Predicted Label")
        axes_flat[idx].set_ylabel("True Label")

    axes_flat[-1].axis("off")
    fig.suptitle("Confusion Matrices Across Classification Models (Test Set)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 7: ROC Curves
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline (AUC = 0.500)")
    ax.set_title("ROC Curves for Diabetes Classification Models (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figures_dir / "07_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 8: Model Comparison Bar Chart
    melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax, palette="viridis")
    ax.set_title("Classification Model Performance Comparison (Test Set)")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "08_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "test_metrics": results_df.to_dict(orient="records"),
        "classification_reports": reports,
    }


def run_cross_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = CV_FOLDS,
    results_dir: Path = RESULTS_DIR,
) -> list[dict[str, Any]]:
    """Run Stratified K-Fold Cross-Validation on training data using leak-free pipelines."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows: list[dict[str, Any]] = []
    for name, estimator in get_base_models().items():
        pipe = build_model_pipeline(estimator)
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        rows.append(
            {
                "Model": name,
                "CV_Accuracy_Mean": float(np.mean(cv_res["test_accuracy"])),
                "CV_Accuracy_Std": float(np.std(cv_res["test_accuracy"])),
                "CV_Precision_Mean": float(np.mean(cv_res["test_precision"])),
                "CV_Precision_Std": float(np.std(cv_res["test_precision"])),
                "CV_Recall_Mean": float(np.mean(cv_res["test_recall"])),
                "CV_Recall_Std": float(np.std(cv_res["test_recall"])),
                "CV_F1_Mean": float(np.mean(cv_res["test_f1"])),
                "CV_F1_Std": float(np.std(cv_res["test_f1"])),
                "CV_ROC_AUC_Mean": float(np.mean(cv_res["test_roc_auc"])),
                "CV_ROC_AUC_Std": float(np.std(cv_res["test_roc_auc"])),
            }
        )

    cv_df = pd.DataFrame(rows).sort_values(by="CV_ROC_AUC_Mean", ascending=False).reset_index(drop=True)
    cv_df.to_csv(results_dir / "cross_validation_results.csv", index=False)
    return cv_df.to_dict(orient="records")


"""End-to-end execution pipeline for Diabetes Prediction using Machine Learning."""

from __future__ import annotations

import json

from src.clustering import run_clustering_pipeline
from src.config import DATA_PATH, RESULTS_DIR, ensure_output_dirs
from src.dimensionality_reduction import run_pca_analysis
from src.evaluation import evaluate_classifiers, run_cross_validation
from src.preprocessing import (
    create_train_test_split,
    load_dataset,
    preprocess_for_unsupervised,
    split_features_target,
    summarize_data_quality,
)
from src.tuning import run_hyperparameter_tuning


def main() -> None:
    """Run data validation, clustering, PCA, classification, CV, and hyperparameter tuning."""
    ensure_output_dirs()

    print("1. Loading and validating dataset...")
    df = load_dataset(DATA_PATH)
    quality = summarize_data_quality(df)
    with open(RESULTS_DIR / "data_quality_summary.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)
    print(f"   Loaded {quality['n_rows']} rows and {quality['n_features']} features.")
    print(f"   Invalid zeros detected: {quality['invalid_zeros']}")

    X, y = split_features_target(df)

    print("2. Running unsupervised learning (K-Means & Hierarchical Clustering)...")
    X_unsupervised, _ = preprocess_for_unsupervised(X)
    clustering_summary = run_clustering_pipeline(X_unsupervised)
    print(
        f"   K-Means best k={clustering_summary['kmeans']['best_k']} "
        f"(Silhouette={clustering_summary['kmeans']['best_silhouette']:.4f})"
    )
    print(
        f"   Hierarchical best linkage={clustering_summary['hierarchical']['best_linkage']} "
        f"(Silhouette={clustering_summary['hierarchical']['best_silhouette']:.4f})"
    )

    print("3. Running Principal Component Analysis (PCA)...")
    pca_summary = run_pca_analysis(X_unsupervised, y)
    print(
        f"   2D PCA retains {pca_summary['two_component_total_variance'] * 100:.2f}% variance; "
        f"{pca_summary['components_for_80_pct_variance']} components needed for >=80%."
    )

    print("4. Running classification evaluation and Stratified K-Fold CV...")
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    eval_summary = evaluate_classifiers(X_train, X_test, y_train, y_test)
    cv_summary = run_cross_validation(X_train, y_train)
    top_baseline = eval_summary["test_metrics"][0]
    print(
        f"   Top baseline model (Test ROC-AUC): {top_baseline['Model']} "
        f"(ROC-AUC={top_baseline['ROC-AUC']:.4f}, Accuracy={top_baseline['Accuracy']:.4f})"
    )
    print(f"   Cross-validation completed for {len(cv_summary)} models.")

    print("5. Running GridSearchCV hyperparameter tuning...")
    tuning_summary = run_hyperparameter_tuning(X_train, X_test, y_train, y_test)
    best = tuning_summary["best_overall_model"]
    print(
        f"   Best tuned model: {best['Model']} "
        f"(Test ROC-AUC={best['ROC-AUC']:.4f}, F1={best['F1-Score']:.4f}, Accuracy={best['Accuracy']:.4f})"
    )
    print("Pipeline completed successfully. Outputs saved to outputs/ and reports/.")


if __name__ == "__main__":
    main()


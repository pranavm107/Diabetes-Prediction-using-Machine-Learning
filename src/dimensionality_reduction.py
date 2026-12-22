"""Dimensionality reduction using Principal Component Analysis (PCA)."""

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
from sklearn.decomposition import PCA

from src.config import FEATURE_COLS, FIGURES_DIR, RANDOM_STATE, RESULTS_DIR

sns.set_theme(style="whitegrid", context="notebook")


def run_pca_analysis(
    X_scaled: np.ndarray,
    y: pd.Series,
    feature_names: list[str] | None = None,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Fit PCA on standardized features, compute explained variance, and plot 2D projection."""
    features = feature_names or list(FEATURE_COLS)

    pca_full = PCA(n_components=None, random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)

    explained_ratio = pca_full.explained_variance_ratio_
    cumulative_ratio = np.cumsum(explained_ratio)
    n_comp_80 = int(np.searchsorted(cumulative_ratio, 0.80) + 1)
    n_comp_90 = int(np.searchsorted(cumulative_ratio, 0.90) + 1)

    # Plot 4: Explained Variance Ratio & Cumulative Variance
    components = np.arange(1, len(explained_ratio) + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        components,
        explained_ratio * 100,
        alpha=0.75,
        color="#4c72b0",
        label="Individual Explained Variance (%)",
    )
    ax.plot(
        components,
        cumulative_ratio * 100,
        marker="o",
        color="#dd8452",
        linewidth=2.2,
        label="Cumulative Explained Variance (%)",
    )
    ax.axhline(80, color="gray", linestyle="--", linewidth=1, label="80% Variance Threshold")
    ax.axhline(90, color="#c44e52", linestyle=":", linewidth=1.2, label="90% Variance Threshold")

    for bar, val in zip(bars, explained_ratio * 100):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_title("PCA Explained Variance Ratio by Principal Component")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_xticks(components)
    ax.set_ylim(0, 108)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(figures_dir / "04_pca_explained_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2D PCA projection (for visualization; Outcome is used only to color points post-hoc)
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca_2d.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    class_meta = {
        0: ("Non-Diabetic (0)", "#1f77b4"),
        1: ("Diabetic (1)", "#d62728"),
    }
    y_arr = np.asarray(y)
    for cls, (label, color) in class_meta.items():
        mask = y_arr == cls
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=40,
            alpha=0.72,
            color=color,
            label=f"{label} (n={int(mask.sum())})",
            edgecolors="white",
            linewidth=0.4,
        )

    pc1_var = float(pca_2d.explained_variance_ratio_[0] * 100)
    pc2_var = float(pca_2d.explained_variance_ratio_[1] * 100)
    ax.set_title(
        f"2D PCA Projection of PIMA Diabetes Features "
        f"(Total Variance Retained: {pc1_var + pc2_var:.1f}%)"
    )
    ax.set_xlabel(f"Principal Component 1 ({pc1_var:.1f}% Variance)")
    ax.set_ylabel(f"Principal Component 2 ({pc2_var:.1f}% Variance)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_pca_2d_visualization.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    loadings = {
        f"PC{i + 1}": {
            feat: float(weight)
            for feat, weight in zip(features, pca_2d.components_[i])
        }
        for i in range(2)
    }

    summary = {
        "n_components_total": int(len(explained_ratio)),
        "explained_variance_ratio": [float(v) for v in explained_ratio],
        "cumulative_explained_variance": [float(v) for v in cumulative_ratio],
        "components_for_80_pct_variance": n_comp_80,
        "components_for_90_pct_variance": n_comp_90,
        "two_component_total_variance": float(cumulative_ratio[1]),
        "pc1_pc2_loadings": loadings,
    }

    with open(results_dir / "pca_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


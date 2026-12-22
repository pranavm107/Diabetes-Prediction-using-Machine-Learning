"""Unsupervised learning: K-Means and Hierarchical Clustering on input features only."""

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
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.config import FIGURES_DIR, RANDOM_STATE, RESULTS_DIR

sns.set_theme(style="whitegrid", context="notebook")


def run_kmeans_analysis(
    X_scaled: np.ndarray,
    k_range: range = range(2, 11),
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Evaluate K-Means for k=1..10 (Elbow) and k=2..10 (Silhouette), then fit best k."""
    inertias_all: dict[int, float] = {}
    silhouette_scores: dict[int, float] = {}

    for k in range(1, max(k_range) + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias_all[k] = float(km.inertia_)
        if k >= 2:
            silhouette_scores[k] = float(silhouette_score(X_scaled, labels))

    best_k = max(silhouette_scores, key=lambda k: silhouette_scores[k])
    best_km = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    best_labels = best_km.fit_predict(X_scaled)
    best_silhouette = float(silhouette_score(X_scaled, best_labels))

    # Plot 1: Elbow Method + Silhouette Score
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ks_elbow = list(inertias_all.keys())
    axes[0].plot(ks_elbow, [inertias_all[k] for k in ks_elbow], marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(best_k, color="#d62728", linestyle="--", alpha=0.8, label=f"Selected k={best_k}")
    axes[0].set_title("Elbow Method (Inertia vs. Number of Clusters)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    axes[0].set_xticks(ks_elbow)
    axes[0].legend()

    ks_sil = list(silhouette_scores.keys())
    axes[1].plot(ks_sil, [silhouette_scores[k] for k in ks_sil], marker="s", linewidth=2, color="#2ca02c")
    axes[1].axvline(best_k, color="#d62728", linestyle="--", alpha=0.8, label=f"Best k={best_k} ({best_silhouette:.3f})")
    axes[1].set_title("Silhouette Score vs. Number of Clusters")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(ks_sil)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "01_elbow_method.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: K-Means Clusters visualized in 2D PCA space
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca_2d.fit_transform(X_scaled)
    centers_pca = pca_2d.transform(best_km.cluster_centers_)

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("Set2", n_colors=best_k)
    for cluster_id in range(best_k):
        mask = best_labels == cluster_id
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=40,
            alpha=0.75,
            color=palette[cluster_id],
            label=f"Cluster {cluster_id} (n={int(mask.sum())})",
            edgecolors="white",
            linewidth=0.4,
        )
    ax.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        s=220,
        c="black",
        marker="X",
        label="Cluster Centroids",
        zorder=5,
    )
    ax.set_title(f"K-Means Clustering (k={best_k}, Silhouette={best_silhouette:.3f}) in 2D PCA Space")
    ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0] * 100:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1] * 100:.1f}% Variance)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_kmeans_clustering.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    cluster_counts = {int(c): int((best_labels == c).sum()) for c in range(best_k)}

    return {
        "best_k": int(best_k),
        "best_silhouette": best_silhouette,
        "inertias": inertias_all,
        "silhouette_scores": silhouette_scores,
        "cluster_counts": cluster_counts,
        "labels": best_labels,
    }


def run_hierarchical_analysis(
    X_scaled: np.ndarray,
    n_clusters: int,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run Agglomerative Clustering across linkage methods and generate a dendrogram."""
    linkage_methods = ["ward", "complete", "average", "single"]
    linkage_results: dict[str, dict[str, Any]] = {}

    for method in linkage_methods:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=method)
        labels = model.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        counts = {int(c): int((labels == c).sum()) for c in range(n_clusters)}
        linkage_results[method] = {
            "silhouette_score": sil,
            "cluster_counts": counts,
            "labels": labels,
        }

    best_linkage = max(linkage_results, key=lambda m: linkage_results[m]["silhouette_score"])
    best_labels = linkage_results[best_linkage]["labels"]
    best_silhouette = linkage_results[best_linkage]["silhouette_score"]

    # Dendrogram using Ward linkage (standard for Euclidean standardized features)
    Z = linkage(X_scaled, method="ward")
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=9.0,
        show_contracted=True,
        ax=ax,
        color_threshold=0.7 * max(Z[:, 2]),
    )
    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated to Last 30 Merges)")
    ax.set_xlabel("Cluster Size / Sample Index")
    ax.set_ylabel("Euclidean Distance")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_hierarchical_dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_by_linkage = {
        method: {
            "silhouette_score": info["silhouette_score"],
            "cluster_counts": info["cluster_counts"],
        }
        for method, info in linkage_results.items()
    }

    return {
        "n_clusters": int(n_clusters),
        "best_linkage": best_linkage,
        "best_silhouette": best_silhouette,
        "linkage_comparison": summary_by_linkage,
        "labels": best_labels,
    }


def run_clustering_pipeline(
    X_scaled: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Execute both K-Means and Hierarchical clustering and save outputs."""
    kmeans_res = run_kmeans_analysis(X_scaled, figures_dir=figures_dir)
    hier_res = run_hierarchical_analysis(
        X_scaled,
        n_clusters=kmeans_res["best_k"],
        figures_dir=figures_dir,
    )

    ari = float(adjusted_rand_score(kmeans_res["labels"], hier_res["labels"]))

    assignments_df = pd.DataFrame(
        {
            "kmeans_cluster": kmeans_res["labels"],
            "hierarchical_cluster": hier_res["labels"],
        }
    )
    assignments_df.to_csv(results_dir / "cluster_assignments.csv", index=False)

    summary = {
        "kmeans": {
            "best_k": kmeans_res["best_k"],
            "best_silhouette": kmeans_res["best_silhouette"],
            "inertias": kmeans_res["inertias"],
            "silhouette_scores": kmeans_res["silhouette_scores"],
            "cluster_counts": kmeans_res["cluster_counts"],
        },
        "hierarchical": {
            "n_clusters": hier_res["n_clusters"],
            "best_linkage": hier_res["best_linkage"],
            "best_silhouette": hier_res["best_silhouette"],
            "linkage_comparison": hier_res["linkage_comparison"],
        },
        "kmeans_vs_hierarchical_ari": ari,
    }

    with open(results_dir / "clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


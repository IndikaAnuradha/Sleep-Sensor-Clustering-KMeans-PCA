"""PCA and three-feature scatterplots; no inferred surfaces."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .clustering import ClusteringResult, LABEL_COLUMN


def _sample_rows(frame, max_points: int, seed: int):
    if max_points < 1:
        raise ValueError("max_points must be positive.")
    return frame.sample(n=min(len(frame), max_points), random_state=seed)


def _save(fig, output, tight=True):
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=180, bbox_inches="tight" if tight else None)
    return fig


def plot_pca(result: ClusteringResult, output=None, max_points: int = 10000, synthetic: bool = False):
    """Plot a representative sample; centroids are calculated from all records."""
    sample = _sample_rows(result.projection, max_points, result.config.random_state)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for k in range(result.config.n_clusters):
        group = sample[sample[LABEL_COLUMN] == k]
        ax.scatter(group["PC1"], group["PC2"], s=12, alpha=.55, label=f"Cluster {k}")
    ax.scatter(*result.projected_centers.T, marker="X", s=120, color="#202631",
               edgecolors="white", linewidths=.8, label="Cluster means")
    ratio = result.pca.explained_variance_ratio_ * 100
    ax.set(xlabel=f"PC1 ({ratio[0]:.1f}% variance)", ylabel=f"PC2 ({ratio[1]:.1f}% variance)",
           title=f"K-means clusters in PCA space ({result.config.cluster_space} fit)" + ("\nSynthetic demonstration" if synthetic else ""))
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    return _save(fig, output)


def plot_3d(result: ClusteringResult, output=None, max_points: int = 10000, synthetic: bool = False):
    """Plot the exact three input features, colored by assigned cluster."""
    features = result.config.features
    if len(features) != 3:
        raise ValueError("A 3D feature scatterplot requires exactly three selected features.")
    sample = _sample_rows(result.records, max_points, result.config.random_state)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    for k in range(result.config.n_clusters):
        group = sample[sample[LABEL_COLUMN] == k]
        ax.scatter(*(group[col] for col in features), s=11, alpha=.55, label=f"Cluster {k}")
    ax.scatter(*(result.centers[col] for col in features), color="#202631",
               marker="X", s=100, label="Cluster means")
    ax.set_xlabel(features[0])
    ax.set_ylabel(features[1])
    ax.set_zlabel(features[2])
    ax.set_title("K-means clusters in original feature units" + ("\nSynthetic demonstration" if synthetic else ""))
    ax.legend(fontsize=8)
    fig.subplots_adjust(left=.04, right=.82, top=.90, bottom=.08)
    return _save(fig, output, tight=False)


def plot_interactive_3d(result: ClusteringResult, output=None, max_points: int = 10000, synthetic: bool = False):
    """Optional Plotly version of the three-feature scatterplot."""
    import plotly.express as px

    features = result.config.features
    if len(features) != 3:
        raise ValueError("An interactive 3D plot requires exactly three selected features.")
    sample = _sample_rows(result.records, max_points, result.config.random_state).copy()
    sample[LABEL_COLUMN] = sample[LABEL_COLUMN].astype(str)
    fig = px.scatter_3d(sample, x=features[0], y=features[1], z=features[2],
                        color=LABEL_COLUMN, title="K-means clusters in original feature units" + (" — Synthetic demonstration" if synthetic else ""))
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(path, include_plotlyjs=True)
    return fig

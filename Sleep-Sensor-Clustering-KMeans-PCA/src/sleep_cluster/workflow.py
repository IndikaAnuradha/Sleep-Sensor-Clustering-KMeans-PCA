"""Export a complete clustering run without original timestamps or other metadata."""

from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
import platform

import matplotlib.pyplot as plt

from .clustering import ClusteringResult
from .visualization import plot_3d, plot_pca, plot_interactive_3d


def export_results(result: ClusteringResult, output_dir: str | Path,
                   max_points: int = 10000, interactive: bool = False,
                   source: str = "user-provided CSV") -> dict:
    """Export labels, cluster means/counts, PCA coordinates, metadata and figures."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    result.records.to_csv(root / "cluster_labels.csv", index=False)
    result.centers.to_csv(root / "cluster_centers.csv", index=False)
    result.projection.to_csv(root / "pca_coordinates.csv", index=False)
    metadata = {
        "source": source,
        "config": asdict(result.config),
        "records": len(result.records),
        "inertia_in_fitting_space": float(result.model.inertia_),
        "silhouette_in_fitting_space_sample_max_2000": result.silhouette,
        "pca_explained_variance_ratio": result.pca.explained_variance_ratio_.tolist(),
        "plot_max_points": max_points,
        "python": platform.python_version(),
        "dependencies": {name: importlib.metadata.version(name)
                         for name in ("numpy", "pandas", "scikit-learn", "matplotlib")},
    }
    (root / "run_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    synthetic = source.lower().startswith("synthetic")
    plt.close(plot_pca(result, root / "pca_clusters.png", max_points, synthetic))
    if len(result.config.features) == 3:
        plt.close(plot_3d(result, root / "feature_clusters_3d.png", max_points, synthetic))
        if interactive:
            plot_interactive_3d(result, root / "feature_clusters_3d.html", max_points, synthetic)
    return metadata

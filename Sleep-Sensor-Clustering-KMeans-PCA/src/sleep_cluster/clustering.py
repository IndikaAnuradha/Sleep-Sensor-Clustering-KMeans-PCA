"""Validated feature selection, clustering and PCA projection."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DEFAULT_FEATURES = ("Respiration", "Movement", "Sleepstage")
LABEL_COLUMN = "Cluster_Labels"
RESERVED = {"Time", LABEL_COLUMN, "PC1", "PC2"}


@dataclass(frozen=True)
class Config:
    features: tuple[str, ...] = DEFAULT_FEATURES
    n_clusters: int = 4
    random_state: int = 0
    n_init: int = 5
    scale: bool = False
    cluster_space: str = "features"

    def __post_init__(self):
        if len(self.features) < 2 or len(set(self.features)) != len(self.features):
            raise ValueError("Select at least two distinct feature columns.")
        if any(name in RESERVED for name in self.features):
            raise ValueError("Time, cluster labels and projected columns are not input features.")
        if self.n_clusters < 2 or self.n_init < 1:
            raise ValueError("n_clusters must be at least 2 and n_init positive.")
        if self.random_state < 0 or self.random_state > 2**32 - 1:
            raise ValueError("random_state must be an unsigned 32-bit integer.")
        if self.cluster_space not in ("features", "pca"):
            raise ValueError("cluster_space must be features or pca.")


@dataclass
class ClusteringResult:
    config: Config
    records: pd.DataFrame
    centers: pd.DataFrame
    projection: pd.DataFrame
    projected_centers: np.ndarray
    model: KMeans
    scaler: StandardScaler | None
    pca: PCA
    silhouette: float | None


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read a user-provided CSV; timestamps are not parsed or clustered."""
    return pd.read_csv(Path(path))


def select_features(df: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    """Select only explicit input columns; reject missing or non-finite values."""
    missing = [name for name in features if name not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if df.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")
    result = df.loc[:, list(features)].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(result.to_numpy(dtype=float))
    if not valid.all():
        bad = {col: int((~valid[:, i]).sum()) for i, col in enumerate(features)
               if not valid[:, i].all()}
        raise ValueError(f"Missing/non-numeric/non-finite feature values: {bad}. Clean the data first.")
    return result.reset_index(drop=True)


def fit_clustering(df: pd.DataFrame, config: Config | None = None) -> ClusteringResult:
    """Fit K-means to chosen features or the first two PCs.

    The default matches the original feature-space fit: 4 clusters, seed 0,
    five initializations and no scaling. PCA is fitted to features only.
    """
    cfg = config or Config()
    records = select_features(df, cfg.features)
    x = records.to_numpy(dtype=float)
    if len(x) < cfg.n_clusters:
        raise ValueError("Number of records must be at least n_clusters.")
    if len(np.unique(x, axis=0)) < cfg.n_clusters:
        raise ValueError("Fewer distinct feature vectors than requested clusters.")

    scaler = StandardScaler() if cfg.scale else None
    transformed = scaler.fit_transform(x) if scaler else x
    pca = PCA(n_components=2, svd_solver="full")
    xy = pca.fit_transform(transformed)
    fit_space = xy if cfg.cluster_space == "pca" else transformed
    model = KMeans(n_clusters=cfg.n_clusters, random_state=cfg.random_state,
                   n_init=cfg.n_init, algorithm="lloyd")
    labels = model.fit_predict(fit_space)
    if len(np.unique(labels)) != cfg.n_clusters:
        raise ValueError("K-means returned fewer distinct clusters than requested.")

    # Keep features separate from labels while adding exactly one output column.
    labeled = records.assign(**{LABEL_COLUMN: labels})
    projection = pd.DataFrame(xy, columns=["PC1", "PC2"]).assign(**{LABEL_COLUMN: labels})
    centers = labeled.groupby(LABEL_COLUMN, sort=True)[list(cfg.features)].mean().reset_index()
    counts = labeled.groupby(LABEL_COLUMN).size()
    centers["Count"] = centers[LABEL_COLUMN].map(counts).astype(int)
    # Overlay the means of the assigned records, projected into the same PCA space.
    projected_centers = np.vstack([xy[labels == k].mean(axis=0) for k in range(cfg.n_clusters)])

    score = None
    if 1 < len(np.unique(labels)) < len(labels):
        try:
            score = float(silhouette_score(fit_space, labels, sample_size=min(2000, len(labels)),
                                           random_state=cfg.random_state))
        except ValueError:
            # A sample can contain too few represented clusters.
            pass
    return ClusteringResult(cfg, labeled, centers, projection, projected_centers,
                            model, scaler, pca, score)


def predict_clusters(result: ClusteringResult, new_records: pd.DataFrame) -> np.ndarray:
    """Assign existing cluster identifiers to new records, using fitted transforms."""
    x = select_features(new_records, result.config.features).to_numpy(dtype=float)
    if not len(x):
        raise ValueError("At least one record is required.")
    if result.scaler is not None:
        x = result.scaler.transform(x)
    if result.config.cluster_space == "pca":
        x = result.pca.transform(x)
    return result.model.predict(x)

"""Tests on synthetic records; no private dataset required."""

import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from sleep_cluster.clustering import (
    Config, DEFAULT_FEATURES, LABEL_COLUMN, fit_clustering, predict_clusters, select_features
)
from sleep_cluster.demo import synthetic_dataset
from sleep_cluster.visualization import plot_3d, plot_pca
from sleep_cluster.workflow import export_results


class ClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_dataset(20)
        cls.default = fit_clustering(cls.df)

    def test_default_matches_original_feature_kmeans(self):
        baseline = KMeans(n_clusters=4, random_state=0, n_init=5, algorithm="lloyd")
        expected = baseline.fit_predict(self.df[list(DEFAULT_FEATURES)].to_numpy())
        np.testing.assert_array_equal(self.default.records[LABEL_COLUMN], expected)

    def test_default_settings_and_shapes(self):
        result = self.default
        self.assertEqual(list(result.records), [*DEFAULT_FEATURES, LABEL_COLUMN])
        self.assertEqual(result.projection.shape, (len(self.df), 3))
        self.assertEqual(len(result.centers), 4)
        self.assertEqual(result.centers["Count"].sum(), len(self.df))
        self.assertEqual(result.projected_centers.shape, (4, 2))

    def test_existing_labels_and_timestamps_not_features(self):
        extended = self.df.assign(Time="private timestamp", Cluster_Labels=999)
        result = fit_clustering(extended)
        np.testing.assert_array_equal(result.records[LABEL_COLUMN], self.default.records[LABEL_COLUMN])
        self.assertNotIn("Time", result.records)
        self.assertEqual(list(result.records).count(LABEL_COLUMN), 1)
        self.assertEqual(result.pca.n_features_in_, 3)

    def test_scaling_and_pca_space(self):
        cfg = Config(scale=True, cluster_space="pca")
        result = fit_clustering(self.df, cfg)
        self.assertIsNotNone(result.scaler)
        self.assertEqual(result.model.n_features_in_, 2)
        np.testing.assert_array_equal(predict_clusters(result, self.df), result.records[LABEL_COLUMN])

    def test_seed_is_reproducible(self):
        np.testing.assert_array_equal(
            self.default.records[LABEL_COLUMN], fit_clustering(self.df).records[LABEL_COLUMN]
        )

    def test_predict_with_extra_columns(self):
        test = self.df.iloc[:3].assign(Cluster_Labels=100)
        np.testing.assert_array_equal(predict_clusters(self.default, test),
                                      self.default.records[LABEL_COLUMN].iloc[:3])

    def test_sensor_only_features(self):
        result = fit_clustering(self.df, Config(features=("Respiration", "Movement"), scale=True))
        self.assertNotIn("Sleepstage", result.records)
        self.assertEqual(result.pca.n_features_in_, 2)
        with self.assertRaises(ValueError):
            plot_3d(result)

    def test_invalid_config(self):
        for kwargs in ({"n_clusters": 1}, {"n_init": 0}, {"cluster_space": "invalid"},
                       {"features": ("Respiration", LABEL_COLUMN)}, {"features": ("Movement", "Movement")}):
            with self.assertRaises(ValueError):
                Config(**kwargs)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            select_features(self.df.drop(columns="Movement"), DEFAULT_FEATURES)
        for val in (np.nan, np.inf):
            bad = self.df.copy()
            bad.loc[0, "Movement"] = val
            with self.assertRaises(ValueError):
                fit_clustering(bad)
        with self.assertRaises(ValueError):
            fit_clustering(self.df.iloc[:3])
        with self.assertRaises(ValueError):
            fit_clustering(pd.concat([self.df.iloc[:1]] * 10))

    def test_cluster_means(self):
        for _, row in self.default.centers.iterrows():
            members = self.default.records[self.default.records[LABEL_COLUMN] == row[LABEL_COLUMN]]
            np.testing.assert_allclose(members[list(DEFAULT_FEATURES)].mean(),
                                       row[list(DEFAULT_FEATURES)].to_numpy(dtype=float))

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_results(self.default, root, source="synthetic test")
            self.assertEqual(set(p.name for p in root.iterdir()), {
                "cluster_labels.csv", "cluster_centers.csv", "pca_coordinates.csv",
                "run_metadata.json", "pca_clusters.png", "feature_clusters_3d.png"
            })
            exported = pd.read_csv(root / "cluster_labels.csv")
            self.assertEqual(len(exported), len(self.df))
            meta = json.loads((root / "run_metadata.json").read_text())
            self.assertEqual(meta["records"], len(exported))
            self.assertEqual(meta["config"]["n_clusters"], 4)
            for name in ("pca_clusters.png", "feature_clusters_3d.png"):
                self.assertGreater((root / name).stat().st_size, 1000)

    def test_plot_points_limit(self):
        fig = plot_pca(self.default, max_points=12)
        point_count = sum(len(c.get_offsets()) for c in fig.axes[0].collections[:-1])
        self.assertEqual(point_count, 12)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()

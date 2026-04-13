"""Side-by-side comparison of Euclidean and DBA k-means on scaled data."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_year
from ..visualizer import ClusterPlotter


class CompareSoftDtwClusterRunner:
    """Fit Euclidean and DBA k-means back-to-back and compare visually.

    Both models are fit on the same mean-variance scaled annual demand profile.
    Results are saved as a two-row figure (one row per algorithm) plus a CSV
    with both sets of cluster labels.

    Outputs::

        <output_path>/compare_softdtw_cluster_plot_k{n_clusters}.png
        <output_path>/compare_softdtw_cluster_labels_k{n_clusters}.csv

    Args:
        n_clusters: Number of clusters (default 5).
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed.
        dtw_radius: Sakoe-Chiba band width for the DBA model (default 1).
    """

    def __init__(
        self,
        n_clusters: int = 5,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
        dtw_radius: int = 1,
    ) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.dtw_radius = dtw_radius
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    def run(self) -> tuple[str, str]:
        """Execute and return *(plot_path, csv_path)*."""
        np.random.seed(self.seed)
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        X_frame = groupby_year(df_use).T

        model_configs = [
            (
                "Euclidean",
                ClusteringConfig.euclidean(
                    self.n_clusters, random_state=self.seed, scale=True
                ),
            ),
            (
                f"DBA (radius={self.dtw_radius})",
                ClusteringConfig.dtw(
                    self.n_clusters,
                    radius=self.dtw_radius,
                    random_state=self.seed,
                    scale=True,
                ),
            ),
        ]

        fig, axs = ClusterPlotter.new_figure(len(model_configs), self.n_clusters)
        all_labels: list[np.ndarray] = []

        for row, (label, cfg) in enumerate(model_configs):
            X, labels, model = TimeSeriesClusterer(cfg).fit_predict(X_frame)
            all_labels.append(labels)
            for ci in range(self.n_clusters):
                ClusterPlotter.draw_cluster_panel(
                    axs[row, ci],
                    X,
                    labels,
                    model.cluster_centers_[ci],
                    cluster_id=ci,
                    x_limit=X.shape[1],
                    y_limit=(-4, 4),
                    title=label if ci == (self.n_clusters // 2) else None,
                )

        fig.supxlabel("Time (hr)", fontsize=12)
        fig.supylabel("Scaled demand", fontsize=12)

        plot_path = os.path.join(
            self.output_path,
            f"compare_softdtw_cluster_plot_k{self.n_clusters}.png",
        )
        fig.savefig(plot_path)
        plt.close(fig)

        csv_path = os.path.join(
            self.output_path,
            f"compare_softdtw_cluster_labels_k{self.n_clusters}.csv",
        )
        pd.DataFrame(
            {
                "User": df_use.columns,
                "k-means cluster": all_labels[0],
                "DBA cluster": all_labels[1],
            }
        ).to_csv(csv_path, index=False)

        print(f"Figure → {plot_path}")
        print(f"Labels → {csv_path}")
        return plot_path, csv_path


if __name__ == "__main__":
    CompareSoftDtwClusterRunner().run()

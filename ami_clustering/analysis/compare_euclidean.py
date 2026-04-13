"""Compare DTW clustering across three Sakoe-Chiba window widths."""

from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_year
from ..visualizer import ClusterPlotter

# Window configurations compared side-by-side.
_WINDOW_CONFIGS: list[dict] = [
    {"radius": 3, "label": "DTW  radius=3"},
    {"radius": 1, "label": "DTW  radius=1"},
    {"radius": 10, "label": "DTW  radius=10"},
]


class CompareEuclideanClusterRunner:
    """Fit DTW k-means with three Sakoe-Chiba radii and plot as a grid.

    Each row in the output figure corresponds to one radius setting.
    Within a row each column corresponds to one cluster.

    Output::

        <output_path>/compare_euclidean_cluster_windows_k{n_clusters}.png

    Args:
        n_sample: Number of users to sample before clustering (default 100).
        n_clusters: Number of clusters (default 4).
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed (controls both sampling and k-means).
    """

    def __init__(
        self,
        n_sample: int = 100,
        n_clusters: int = 4,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        self.n_sample = n_sample
        self.n_clusters = n_clusters
        self.seed = seed
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    def run(self) -> str:
        """Execute the comparison and return the path to the saved figure."""
        np.random.seed(self.seed)
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        df_use = df_use.sample(n=self.n_sample, axis=1, random_state=self.seed)
        X_frame = groupby_year(df_use).T

        n_rows = len(_WINDOW_CONFIGS)
        fig, axs = ClusterPlotter.new_figure(n_rows, self.n_clusters)

        for row, wc in enumerate(_WINDOW_CONFIGS):
            cfg = ClusteringConfig.dtw(
                self.n_clusters,
                radius=wc["radius"],
                n_init=2,
                max_iter_barycenter=10,
                random_state=self.seed,
            )
            X, labels, model = TimeSeriesClusterer(cfg).fit_predict(X_frame)
            for ci in range(self.n_clusters):
                ClusterPlotter.draw_cluster_panel(
                    axs[row, ci],
                    X,
                    labels,
                    model.cluster_centers_[ci],
                    cluster_id=ci,
                    x_limit=X.shape[1],
                    title=wc["label"] if ci == 1 else None,
                )

        fig.supxlabel("Time (hr)", fontsize=12)
        fig.supylabel("Volume (gallons)", fontsize=12)

        path = os.path.join(
            self.output_path,
            f"compare_euclidean_cluster_windows_k{self.n_clusters}.png",
        )
        fig.savefig(path)
        plt.close(fig)
        print(f"Figure saved → {path}")
        return path


if __name__ == "__main__":
    CompareEuclideanClusterRunner().run()

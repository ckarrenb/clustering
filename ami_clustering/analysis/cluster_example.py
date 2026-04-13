"""Four-algorithm clustering comparison: Euclidean, DBA, Soft-DTW, Kernel k-means."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tslearn.clustering import KernelKMeans

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_year
from ..visualizer import ClusterPlotter


class ClusterExampleRunner:
    """Run all four tslearn clustering algorithms and save a comparison figure.

    The four algorithms are run on the annual mean weekday demand profile:

    1. Euclidean k-means
    2. DBA k-means  (DTW with Sakoe-Chiba band)
    3. Soft-DTW k-means
    4. Kernel k-means (GAK kernel)

    Outputs::

        <output_path>/cluster_example_compare_metrics_k{n_clusters}.png
        <output_path>/cluster_example_labels_k{n_clusters}.csv

    Args:
        n_clusters: Number of clusters (default 4).
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    def run(self) -> tuple[str, str]:
        """Execute all four algorithms and return *(figure_path, csv_path)*."""
        np.random.seed(self.seed)
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        X_frame = groupby_year(df_use).T

        # ----------------------------------------------------------------
        # Algorithms 1–3: TimeSeriesKMeans variants
        # ----------------------------------------------------------------
        tslearn_configs = [
            ("Euclidean", ClusteringConfig.euclidean(self.n_clusters, random_state=self.seed)),
            ("DBA", ClusteringConfig.dtw(self.n_clusters, n_init=2, max_iter_barycenter=20, random_state=self.seed)),
            ("Soft-DTW", ClusteringConfig.softdtw(self.n_clusters, random_state=self.seed)),
        ]

        fig, axs = ClusterPlotter.new_figure(4, self.n_clusters)
        all_labels: list[np.ndarray] = []

        for row, (label, cfg) in enumerate(tslearn_configs):
            X, labels, model = TimeSeriesClusterer(cfg).fit_predict(X_frame)
            all_labels.append(labels)
            sz = X.shape[1]
            for ci in range(self.n_clusters):
                ClusterPlotter.draw_cluster_panel(
                    axs[row, ci],
                    X,
                    labels,
                    model.cluster_centers_[ci],
                    cluster_id=ci,
                    x_limit=sz,
                    title=label if ci == 1 else None,
                )

        # ----------------------------------------------------------------
        # Algorithm 4: KernelKMeans (GAK)
        # ----------------------------------------------------------------
        from ..clustering_engine import TimeSeriesClusterer as _TC  # re-use prepare

        X_arr = _TC(ClusteringConfig.euclidean(self.n_clusters)).prepare(X_frame)
        kernel_km = KernelKMeans(
            n_clusters=self.n_clusters,
            kernel="gak",
            verbose=True,
            random_state=self.seed,
            kernel_params={"sigma": "auto"},
            n_init=2,
        )
        kernel_labels = kernel_km.fit_predict(X_arr)
        all_labels.append(kernel_labels)

        for ci in range(self.n_clusters):
            ax = axs[3, ci]
            for xx in X_arr[kernel_labels == ci]:
                ax.plot(xx.ravel(), "k-", alpha=0.2)
            ax.set_xlim(0, X_arr.shape[1])
            ax.text(0.55, 0.85, f"Cluster {ci + 1}", transform=ax.transAxes)
            if ci == 1:
                ax.set_title("Kernel k-means")

        fig.supxlabel("Time (hr)", fontsize=12)
        fig.supylabel("Volume (gallons)", fontsize=12)

        plot_path = os.path.join(
            self.output_path,
            f"cluster_example_compare_metrics_k{self.n_clusters}.png",
        )
        plt.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)

        csv_path = os.path.join(
            self.output_path,
            f"cluster_example_labels_k{self.n_clusters}.csv",
        )
        pd.DataFrame(
            {
                "User": df_use.columns,
                "k-means cluster": all_labels[0],
                "DBA cluster": all_labels[1],
                "SoftDTW cluster": all_labels[2],
                "Kernel k-means cluster": all_labels[3],
            }
        ).to_csv(csv_path, index=False)

        print(f"Figure → {plot_path}")
        print(f"Labels → {csv_path}")
        return plot_path, csv_path


if __name__ == "__main__":
    ClusterExampleRunner().run()

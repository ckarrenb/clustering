"""Plot mean demand curves per cluster for k = 4, 5, 6 using pre-computed labels."""

from __future__ import annotations

import os

import pandas as pd
import matplotlib.pyplot as plt

from .. import config
from ..data import DataLoader
from ..preprocessing import groupby_year


class DTWClusterAnalysisRunner:
    """Draw per-cluster mean demand curves for multiple values of k.

    Reads cluster-label CSV files produced by previous runs and overlays
    the mean hourly demand of each cluster.

    Output files (one per k)::

        <output_path>/dtw_cluster_analysis_means_k{k}.png

    Args:
        k_values: Values of k to plot (default ``[4, 5, 6]``).
        radius: Radius index used when locating the label files (default 1).
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        fontsize: Axis label font size (default 12).
    """

    def __init__(
        self,
        k_values: list[int] | None = None,
        radius: int = 1,
        input_path: str | None = None,
        output_path: str | None = None,
        fontsize: int = 12,
    ) -> None:
        self.k_values = k_values or [4, 5, 6]
        self.radius = radius
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)
        self.fontsize = fontsize

    def _load_labels(self, k: int) -> pd.Series:
        """Load per-user cluster labels for a given k, indexed by user ID."""
        path = os.path.join(
            self.output_path,
            f"compare_metrics_year_k{k}.csv",
        )
        df = pd.read_csv(path, header=0, index_col=0)
        return df.iloc[:, 0]

    def run(self) -> list[str]:
        """Generate one figure per k value and return saved paths."""
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        df_use_y = groupby_year(df_use)
        saved: list[str] = []

        for k in self.k_values:
            labels = self._load_labels(k)
            fig, axs = plt.subplots(
                1,
                k,
                figsize=(12 * k // 4, 6),
                sharex=True,
                sharey=True,
                layout="constrained",
            )
            # axs is always indexable as a 1-D array
            if k == 1:
                axs = [axs]

            for ci in range(k):
                cluster_users = [
                    str(uid) for uid, lbl in labels.items() if lbl == ci
                ]
                subset = df_use_y.filter(items=cluster_users)
                if subset.empty:
                    continue
                average = subset.mean(axis=1)
                peak_hour = str(average.idxmax())
                axs[ci].plot(average.index, average, c="crimson", linewidth=3)
                axs[ci].annotate(f"peak: hr {peak_hour}", xy=(12, average.min()))

            fig.supxlabel("Time (hr)", fontsize=self.fontsize)
            fig.supylabel("Volume (gallons)", fontsize=self.fontsize)
            fig.suptitle(f"Cluster mean demand  k={k}", fontsize=self.fontsize + 2)

            path = os.path.join(
                self.output_path, f"dtw_cluster_analysis_means_k{k}.png"
            )
            fig.savefig(path)
            plt.close(fig)
            saved.append(path)
            print(f"  [k={k}] figure saved → {path}")

        return saved


if __name__ == "__main__":
    DTWClusterAnalysisRunner().run()

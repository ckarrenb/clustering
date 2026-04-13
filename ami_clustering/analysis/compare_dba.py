"""Seasonal DBA DTW k-means clustering on the full 96-hour seasonal profile."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_season


class CompareDbaClustersRunner:
    """Fit DBA DTW k-means on the full 96-row seasonal demand profile.

    Unlike :class:`~ami_clustering.analysis.compare_dtw.CompareDtwClusterRunner`,
    this fits a *single* model on all four seasons concatenated (96 hours),
    rather than fitting separate models per season slice.

    Output::

        <output_path>/compare_dba_clusters_k{n_clusters}.csv

    Args:
        n_clusters: Number of clusters (default 5).
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed.
        n_init: Number of k-means initialisations.
        max_iter_barycenter: Maximum DBA iterations per barycenter update.
    """

    def __init__(
        self,
        n_clusters: int = 5,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
        n_init: int = config.DEFAULT_N_INIT,
        max_iter_barycenter: int = config.DEFAULT_MAX_ITER_BARYCENTER,
    ) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.n_init = n_init
        self.max_iter_barycenter = max_iter_barycenter
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    def run(self) -> str:
        """Execute the pipeline and return the path to the output CSV."""
        np.random.seed(self.seed)
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        seasonal = groupby_season(df_use).T

        cfg = ClusteringConfig.dtw(
            self.n_clusters,
            n_init=self.n_init,
            max_iter_barycenter=self.max_iter_barycenter,
            random_state=self.seed,
        )
        _, labels, _ = TimeSeriesClusterer(cfg).fit_predict(seasonal)

        out = pd.DataFrame({"User": df_use.columns, "DBA cluster": labels})
        path = os.path.join(
            self.output_path, f"compare_dba_clusters_k{self.n_clusters}.csv"
        )
        out.to_csv(path, index=False)
        print(f"Labels saved → {path}")
        return path


if __name__ == "__main__":
    CompareDbaClustersRunner().run()

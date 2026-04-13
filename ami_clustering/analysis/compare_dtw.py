"""Per-season DTW k-means clustering."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_season

# Mapping from season name → row slice within the groupby_season output frame.
SEASON_SLICES: dict[str, slice] = {
    "summer": slice(0, 24),
    "autumn": slice(24, 48),
    "winter": slice(48, 72),
    "spring": slice(72, 96),
}


class CompareDtwClusterRunner:
    """Fit DBA DTW k-means independently for each of the requested seasons.

    The seasonal feature frame (output of
    :func:`~ami_clustering.preprocessing.groupby_season`) is sliced to the
    requested season(s) and transposed so each row is one user's hourly
    demand profile for that season.

    Output files::

        <output_path>/compare_dtw_cluster_k{n_clusters}_{season}.csv

    Args:
        n_clusters: Number of clusters (default 4).
        seasons: Seasons to process.  Valid values: ``'summer'``,
            ``'autumn'``, ``'winter'``, ``'spring'``.
            Defaults to ``['summer', 'winter']``.
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed.
        n_init: Number of k-means initialisations.
        max_iter_barycenter: Maximum DBA iterations per barycenter update.
        dtw_radius: Sakoe-Chiba band width.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        seasons: list[str] | None = None,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
        n_init: int = config.DEFAULT_N_INIT,
        max_iter_barycenter: int = config.DEFAULT_MAX_ITER_BARYCENTER,
        dtw_radius: int = config.DEFAULT_DTW_RADIUS,
    ) -> None:
        self.n_clusters = n_clusters
        self.seasons = seasons or ["summer", "winter"]
        self.seed = seed
        self.n_init = n_init
        self.max_iter_barycenter = max_iter_barycenter
        self.dtw_radius = dtw_radius
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_data(self) -> pd.DataFrame:
        return self.loader.load_water_use_years(
            ["y1_SFR_hourly.pkl", "y2_SFR_hourly.pkl"]
        )

    def _make_clusterer(self) -> TimeSeriesClusterer:
        cfg = ClusteringConfig.dtw(
            self.n_clusters,
            radius=self.dtw_radius,
            n_init=self.n_init,
            max_iter_barycenter=self.max_iter_barycenter,
            random_state=self.seed,
            n_jobs=-1,
        )
        return TimeSeriesClusterer(cfg)

    def _prepare_season(
        self, seasonal_df: pd.DataFrame, season: str
    ) -> pd.DataFrame:
        """Slice the seasonal frame to one season and transpose (users as rows)."""
        return seasonal_df.iloc[SEASON_SLICES[season]].T

    def _save_labels(
        self, user_ids: pd.Index, labels: np.ndarray, season: str
    ) -> str:
        out = pd.DataFrame({"User": user_ids, "DBA cluster": labels})
        path = os.path.join(
            self.output_path,
            f"compare_dtw_cluster_k{self.n_clusters}_{season}.csv",
        )
        out.to_csv(path, index=False)
        return path

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Load data, cluster each requested season, and write results."""
        for season in self.seasons:
            if season not in SEASON_SLICES:
                raise ValueError(
                    f"Unknown season '{season}'. "
                    f"Valid options: {list(SEASON_SLICES)}"
                )

        df_use = self._load_data()
        seasonal_df = groupby_season(df_use)
        np.random.seed(self.seed)

        for season in self.seasons:
            season_frame = self._prepare_season(seasonal_df, season)
            _, labels, _ = self._make_clusterer().fit_predict(season_frame)
            path = self._save_labels(df_use.columns, labels, season)
            print(f"  [{season}] labels saved → {path}")


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    CompareDtwClusterRunner(n_clusters=4, seasons=["summer", "winter"]).run()
    print(f"Clustering took {(time.perf_counter() - t0) / 60:.2f} minutes")

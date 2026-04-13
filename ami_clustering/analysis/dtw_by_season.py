"""Combine per-season cluster-label CSVs into one wide DataFrame."""

from __future__ import annotations

import os

import pandas as pd

from .. import config


class DtwBySeasonRunner:
    """Read per-season cluster-label files and join them by user.

    Expects files produced by
    :class:`~ami_clustering.analysis.compare_dtw.CompareDtwClusterRunner`.

    Output::

        <output_path>/dtw_by_season_k{n_clusters}.csv

    Args:
        n_clusters: Number of clusters (must match the files to read).
        seasons: Ordered list of seasons to join (default all four seasons).
        output_path: Directory where input CSVs live and output is written.
            Defaults to :data:`~ami_clustering.config.OUTPUT_PATH`.
    """

    _ALL_SEASONS: list[str] = ["summer", "autumn", "winter", "spring"]

    def __init__(
        self,
        n_clusters: int = 4,
        seasons: list[str] | None = None,
        output_path: str | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.seasons = seasons or self._ALL_SEASONS
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)

    def run(self) -> str:
        """Load, join, and save the combined label file.

        Returns:
            Path to the written CSV.
        """
        frames: list[pd.DataFrame] = []

        for season in self.seasons:
            path = os.path.join(
                self.output_path,
                f"compare_dtw_cluster_k{self.n_clusters}_{season}.csv",
            )
            df = pd.read_csv(path, header=0, index_col=0)
            df.rename(columns={"DBA cluster": f"{season} cluster"}, inplace=True)
            frames.append(df)

        combined = pd.concat(frames, axis=1, join="inner")
        out_path = os.path.join(
            self.output_path, f"dtw_by_season_k{self.n_clusters}.csv"
        )
        combined.to_csv(out_path)
        print(f"Combined labels saved → {out_path}")
        return out_path


if __name__ == "__main__":
    DtwBySeasonRunner().run()

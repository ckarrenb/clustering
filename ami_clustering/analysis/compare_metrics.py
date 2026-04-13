"""Sweep k and grouping strategies, recording silhouette score and inertia."""

from __future__ import annotations

import os
from typing import Literal

import numpy as np
import pandas as pd
from tslearn.clustering import silhouette_score

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_year, groupby_season, groupby_month

GroupKey = Literal["year", "season", "month"]

_GROUPERS = {
    "year": groupby_year,
    "season": groupby_season,
    "month": groupby_month,
}


class ClusterCompareMetricsRunner:
    """Evaluate DTW k-means for k = 2–10 across three demand-aggregation strategies.

    For every *(group, k)* combination the runner records the silhouette
    coefficient and inertia, and writes the per-user cluster labels to a
    dedicated CSV.

    Output files::

        <output_path>/compare_metrics_{group}_k{k}.csv   (per combination)
        <output_path>/compare_metrics_summary.csv         (aggregated)

    Args:
        k_range: Cluster counts to evaluate (default ``range(2, 11)``).
        groups: Aggregation strategies to evaluate. Valid values:
            ``'year'``, ``'season'``, ``'month'``.
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed.
        n_init: Number of k-means initialisations.
        max_iter_barycenter: Maximum DBA iterations per update.
        dtw_radius: Sakoe-Chiba band width.
    """

    def __init__(
        self,
        k_range: list[int] | None = None,
        groups: list[GroupKey] | None = None,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
        n_init: int = config.DEFAULT_N_INIT,
        max_iter_barycenter: int = config.DEFAULT_MAX_ITER_BARYCENTER,
        dtw_radius: int = 2,
    ) -> None:
        self.k_range = k_range or list(range(2, 11))
        self.groups: list[GroupKey] = groups or list(_GROUPERS.keys())  # type: ignore[assignment]
        self.seed = seed
        self.n_init = n_init
        self.max_iter_barycenter = max_iter_barycenter
        self.dtw_radius = dtw_radius
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    def run(self) -> str:
        """Execute the sweep and return the path to the summary CSV."""
        np.random.seed(self.seed)
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        summary_rows: list[dict] = []

        for group in self.groups:
            grouped = _GROUPERS[group](df_use)
            X_frame = grouped.T
            for k in self.k_range:
                cfg = ClusteringConfig.dtw(
                    k,
                    radius=self.dtw_radius,
                    n_init=self.n_init,
                    max_iter_barycenter=self.max_iter_barycenter,
                    random_state=self.seed,
                    scale=True,
                )
                X, labels, model = TimeSeriesClusterer(cfg).fit_predict(X_frame)
                sil = silhouette_score(X, labels)
                summary_rows.append(
                    {
                        "group": group,
                        "k": k,
                        "silhouette": sil,
                        "inertia": model.inertia_,
                    }
                )
                label_path = os.path.join(
                    self.output_path, f"compare_metrics_{group}_k{k}.csv"
                )
                pd.DataFrame(
                    {"User": df_use.columns, "DBA cluster": labels}
                ).to_csv(label_path, index=False)
                print(f"  [{group}, k={k}] silhouette={sil:.4f} → {label_path}")

        summary = pd.DataFrame(summary_rows)
        summary_path = os.path.join(self.output_path, "compare_metrics_summary.csv")
        summary.to_csv(summary_path, index=False)
        print(f"Summary saved → {summary_path}")
        return summary_path


if __name__ == "__main__":
    ClusterCompareMetricsRunner().run()

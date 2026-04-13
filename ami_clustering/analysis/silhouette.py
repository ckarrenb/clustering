"""Evaluate Euclidean k-means using silhouette score and inertia."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from tslearn.clustering import silhouette_score

from .. import config
from ..clustering_engine import ClusteringConfig, TimeSeriesClusterer
from ..data import DataLoader
from ..preprocessing import groupby_year


class SilhouetteComparisonRunner:
    """Compute silhouette coefficients and inertia across a range of k values.

    Uses a random sample of users and the annual weekday demand profile.

    Output::

        <output_path>/silhouette_comparison.csv

    Args:
        k_range: Cluster counts to evaluate (default ``[2, 3, 4, 5, 6]``).
        n_sample: Number of users to sample (default 1 000).
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
        seed: Random seed.
    """

    def __init__(
        self,
        k_range: list[int] | None = None,
        n_sample: int = 1000,
        input_path: str | None = None,
        output_path: str | None = None,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        self.k_range = k_range or [2, 3, 4, 5, 6]
        self.n_sample = n_sample
        self.seed = seed
        self.loader = DataLoader(input_path)
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        os.makedirs(self.output_path, exist_ok=True)

    def run(self) -> str:
        """Execute the sweep and return the path to the output CSV."""
        np.random.seed(self.seed)
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        df_use = df_use.sample(n=self.n_sample, axis=1, random_state=self.seed)
        X_frame = groupby_year(df_use).T

        rows: list[dict] = []
        for k in self.k_range:
            cfg = ClusteringConfig.euclidean(k, random_state=self.seed)
            X, labels, model = TimeSeriesClusterer(cfg).fit_predict(X_frame)
            sil = silhouette_score(X, labels)
            rows.append({"k": k, "silhouette": sil, "inertia": model.inertia_})
            print(f"  [k={k}] silhouette={sil:.4f}  inertia={model.inertia_:.2f}")

        out_path = os.path.join(self.output_path, "silhouette_comparison.csv")
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"Results saved → {out_path}")
        return out_path


if __name__ == "__main__":
    SilhouetteComparisonRunner().run()

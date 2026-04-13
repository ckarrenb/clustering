"""Compute parcel-attribute summary statistics grouped by cluster label."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .. import config

# Columns read from the parcel CSV (positional – usecols indices from the
# original cluster_lot_info_parcel_size.csv layout).
_USECOLS = [1, 5, 7, 8, 9, 10, 14, 19, 21]

_NUMERIC_ATTS = [
    "EffectiveYearBuilt",
    "SQFTmain",
    "Bedrooms",
    "Bathrooms",
    "TotalValue",
    "Shape_Area",
]


class ClusterSummaryRunner:
    """Compute per-cluster median/mean statistics from parcel data.

    Reads a pre-built parcel-level CSV (produced by an earlier GIS or join
    step) and groups by DBA cluster label to produce summary statistics.

    Output::

        <output_path>/cluster_summary_stats_parcel_median.csv

    Args:
        input_filename: Parcel CSV filename relative to *output_path*
            (it lives in the output directory because it was produced by
            a previous pipeline step).
        output_path: Override for :data:`~ami_clustering.config.OUTPUT_PATH`.
    """

    def __init__(
        self,
        input_filename: str = "cluster_lot_info_parcel_size.csv",
        output_path: str | None = None,
    ) -> None:
        self.output_path = os.path.expanduser(output_path or config.OUTPUT_PATH)
        self.input_path = os.path.join(self.output_path, input_filename)
        os.makedirs(self.output_path, exist_ok=True)

    def _load_parcel_data(self) -> pd.DataFrame:
        lot_df = pd.read_csv(self.input_path, usecols=_USECOLS)
        # Zero square footage is physically impossible – treat as missing.
        lot_df["SQFTmain"] = lot_df["SQFTmain"].replace(0, np.nan)
        lot_df.dropna(subset=["SQFTmain"], inplace=True)
        # Encode pool presence as a binary flag.
        lot_df["SpecificUseDetail2"] = (
            lot_df["SpecificUseDetail2"]
            .map({"Pool": 1, "Pool and Misc.": 1})
            .fillna(0)
        )
        return lot_df

    def run(self) -> str:
        """Compute summary statistics and return the output CSV path."""
        lot_df = self._load_parcel_data()

        summary = lot_df.groupby("DBA cluster")[_NUMERIC_ATTS].agg(
            ["max", "min", "mean", "median"]
        )
        pools = lot_df.groupby("DBA cluster")[["SpecificUseDetail2"]].sum()

        out_path = os.path.join(
            self.output_path, "cluster_summary_stats_parcel_median.csv"
        )
        summary.to_csv(out_path)
        print(f"Summary statistics saved → {out_path}")
        print("\nPool counts per cluster:")
        print(pools.to_string())
        return out_path


if __name__ == "__main__":
    ClusterSummaryRunner().run()

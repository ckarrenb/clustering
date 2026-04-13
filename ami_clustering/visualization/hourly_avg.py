"""Plot mean hourly water demand averaged across all users."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt

from .. import config
from ..data import DataLoader
from ..preprocessing import groupby_year, groupby_month


class HourlyAveragePlotter:
    """Plot the population-average weekday hourly demand profile.

    Args:
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        fontsize: Axis-label font size (default 12).
    """

    def __init__(
        self,
        input_path: str | None = None,
        fontsize: int = 12,
    ) -> None:
        self.loader = DataLoader(input_path)
        self.fontsize = fontsize

    def run(self) -> None:
        """Load data and display the plot."""
        df_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        # Convert cubic-feet raw values to gallons (1 cf ≈ 7.48 gal).
        df_use = df_use.multiply(7.48)
        df_use_y = groupby_year(df_use)

        average = df_use_y.mean(axis=1)

        fig, ax = plt.subplots()
        ax.plot(df_use_y.index, average, c="darkblue", marker="o", linewidth=3)
        ax.set_xlabel("Time (hr)", fontsize=self.fontsize)
        ax.set_ylabel("Volume (gallons)", fontsize=self.fontsize)
        ax.set_title("Population-average weekday hourly demand")
        plt.show()


if __name__ == "__main__":
    HourlyAveragePlotter().run()

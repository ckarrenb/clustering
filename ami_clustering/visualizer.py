"""ClusterPlotter: static helpers for drawing time-series cluster subplot panels."""

from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


class ClusterPlotter:
    """Static methods for constructing matplotlib cluster visualisations.

    All methods are static so callers never need to instantiate this class.

    Example::

        fig, axs = ClusterPlotter.new_figure(rows=3, cols=4)
        for ci in range(4):
            ClusterPlotter.draw_cluster_panel(
                axs[0, ci], X, labels, model.cluster_centers_[ci],
                cluster_id=ci, x_limit=24,
            )
    """

    @staticmethod
    def new_figure(
        rows: int, cols: int, **kwargs: Any
    ) -> tuple[Figure, np.ndarray]:
        """Create a constrained-layout figure grid with shared axes.

        Args:
            rows: Number of subplot rows.
            cols: Number of subplot columns.
            **kwargs: Forwarded to :func:`matplotlib.pyplot.subplots`,
                overriding the defaults.

        Returns:
            *(fig, axs)* where *axs* is a 2-D numpy array of
            :class:`~matplotlib.axes.Axes`.
        """
        defaults: dict[str, Any] = dict(
            figsize=(6 * cols, 4 * rows),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        defaults.update(kwargs)
        return plt.subplots(rows, cols, **defaults)

    @staticmethod
    def draw_cluster_panel(
        ax: Axes,
        series_dataset: np.ndarray,
        labels: np.ndarray,
        center: np.ndarray,
        cluster_id: int,
        x_limit: int,
        y_limit: tuple[float, float] | None = None,
        title: str | None = None,
    ) -> None:
        """Draw all time series for one cluster plus its barycenter.

        Member time series are drawn in semi-transparent black; the
        barycenter is drawn in solid red.

        Args:
            ax: Target axes.
            series_dataset: Full tslearn 3-D array *(n, t, 1)*.
            labels: Cluster assignment per time series.
            center: Barycenter array *(t, 1)* for *cluster_id*.
            cluster_id: Cluster index (0-based).
            x_limit: Upper x-axis bound.
            y_limit: Optional *(lo, hi)* y-axis bounds.
            title: Optional subplot title.
        """
        for xx in series_dataset[labels == cluster_id]:
            ax.plot(xx.ravel(), "k-", alpha=0.2)
        ax.plot(center.ravel(), "r-", linewidth=2)
        ax.set_xlim(0, x_limit)
        if y_limit is not None:
            ax.set_ylim(*y_limit)
        ax.text(0.55, 0.85, f"Cluster {cluster_id + 1}", transform=ax.transAxes)
        if title:
            ax.set_title(title)

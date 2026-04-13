"""Clustering engine: configuration dataclass and TimeSeriesKMeans wrapper.

Usage example::

    from ami_clustering.clustering_engine import ClusteringConfig, TimeSeriesClusterer

    cfg = ClusteringConfig.dtw(n_clusters=4, radius=1)
    X, labels, model = TimeSeriesClusterer(cfg).fit_predict(feature_frame)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.utils import to_time_series_dataset

from . import config


@dataclass
class ClusteringConfig:
    """Full configuration for one :class:`TimeSeriesKMeans` run.

    Prefer the factory class-methods (:meth:`dtw`, :meth:`euclidean`,
    :meth:`softdtw`) for the most common metric configurations.

    Attributes:
        n_clusters: Number of clusters.
        metric: Distance metric – ``'dtw'``, ``'euclidean'``, or
            ``'softdtw'``.
        random_state: Random seed passed to the underlying model.
        n_init: Number of k-means initialisation restarts.
        max_iter_barycenter: Maximum DBA barycenter iterations (DTW only).
        verbose: Enable tslearn progress output.
        scale: Pre-scale each time series with
            :class:`~tslearn.preprocessing.TimeSeriesScalerMeanVariance`.
        metric_params: Extra keyword arguments forwarded to the metric
            (e.g. ``{'global_constraint': 'sakoe_chiba', ...}``).
        n_jobs: Number of parallel jobs (``-1`` = all CPUs).
    """

    n_clusters: int
    metric: str = "dtw"
    random_state: int = config.DEFAULT_SEED
    n_init: int = config.DEFAULT_N_INIT
    max_iter_barycenter: int = config.DEFAULT_MAX_ITER_BARYCENTER
    verbose: bool = True
    scale: bool = False
    metric_params: dict[str, Any] = field(default_factory=dict)
    n_jobs: int = 1

    # ------------------------------------------------------------------
    # Factory constructors
    # ------------------------------------------------------------------

    @classmethod
    def dtw(
        cls,
        n_clusters: int,
        radius: int = config.DEFAULT_DTW_RADIUS,
        **kwargs: Any,
    ) -> "ClusteringConfig":
        """DTW k-means with a Sakoe-Chiba band of *radius*."""
        params = {
            "global_constraint": "sakoe_chiba",
            "sakoe_chiba_radius": radius,
        }
        return cls(n_clusters=n_clusters, metric="dtw", metric_params=params, **kwargs)

    @classmethod
    def euclidean(cls, n_clusters: int, **kwargs: Any) -> "ClusteringConfig":
        """Standard Euclidean k-means."""
        return cls(n_clusters=n_clusters, metric="euclidean", **kwargs)

    @classmethod
    def softdtw(
        cls,
        n_clusters: int,
        gamma: float = 0.01,
        **kwargs: Any,
    ) -> "ClusteringConfig":
        """Soft-DTW k-means."""
        return cls(
            n_clusters=n_clusters,
            metric="softdtw",
            metric_params={"gamma": gamma},
            **kwargs,
        )


class TimeSeriesClusterer:
    """Thin wrapper around :class:`~tslearn.clustering.TimeSeriesKMeans`.

    Handles dataset conversion, optional scaling, and model construction
    from a single :class:`ClusteringConfig`.

    Args:
        cfg: Clustering configuration.
    """

    def __init__(self, cfg: ClusteringConfig) -> None:
        self.cfg = cfg

    def prepare(self, frame: pd.DataFrame) -> np.ndarray:
        """Convert a users-as-rows feature DataFrame to a tslearn 3-D array.

        Args:
            frame: DataFrame with shape *(n_users, n_timesteps)*.

        Returns:
            Array of shape *(n_users, n_timesteps, 1)*.
        """
        dataset = to_time_series_dataset(frame.values)
        if self.cfg.scale:
            dataset = TimeSeriesScalerMeanVariance().fit_transform(dataset)
        return dataset

    def fit_predict(
        self, frame: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, TimeSeriesKMeans]:
        """Fit the model and return cluster assignments.

        Args:
            frame: Feature DataFrame *(n_users, n_timesteps)*.

        Returns:
            *(X_dataset, labels, fitted_model)* where:

            * ``X_dataset`` – tslearn 3-D array used for fitting.
            * ``labels`` – integer cluster assignment per user.
            * ``fitted_model`` – the fitted
              :class:`~tslearn.clustering.TimeSeriesKMeans` object.
        """
        X = self.prepare(frame)
        model = TimeSeriesKMeans(
            n_clusters=self.cfg.n_clusters,
            metric=self.cfg.metric,
            n_init=self.cfg.n_init,
            max_iter_barycenter=self.cfg.max_iter_barycenter,
            verbose=self.cfg.verbose,
            random_state=self.cfg.random_state,
            metric_params=self.cfg.metric_params or {},
            n_jobs=self.cfg.n_jobs,
        )
        labels = model.fit_predict(X)
        return X, labels, model

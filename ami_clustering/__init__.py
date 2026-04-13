"""AMI Data Analysis – Time-Series Clustering Package.

Quick-start::

    from ami_clustering.data import DataLoader
    from ami_clustering.preprocessing import groupby_season
    from ami_clustering.clustering_engine import ClusteringConfig, TimeSeriesClusterer
    from ami_clustering.analysis import CompareDtwClusterRunner

    loader = DataLoader()
    df = loader.load_water_use_years(["y1_SFR_hourly.pkl", "y2_SFR_hourly.pkl"])
    seasonal = groupby_season(df)

    cfg = ClusteringConfig.dtw(n_clusters=4, radius=1)
    X, labels, model = TimeSeriesClusterer(cfg).fit_predict(seasonal.T)
"""

__version__ = "0.1.0"

from .config import INPUT_PATH, OUTPUT_PATH, CLUSTER_COLORS
from .data import DataLoader
from .preprocessing import clean_outliers, groupby_year, groupby_season, groupby_month
from .clustering_engine import ClusteringConfig, TimeSeriesClusterer
from .visualizer import ClusterPlotter

__all__ = [
    "INPUT_PATH",
    "OUTPUT_PATH",
    "CLUSTER_COLORS",
    "DataLoader",
    "clean_outliers",
    "groupby_year",
    "groupby_season",
    "groupby_month",
    "ClusteringConfig",
    "TimeSeriesClusterer",
    "ClusterPlotter",
]

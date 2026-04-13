"""Project-wide constants.

All values can be overridden via environment variables so the package
works without code changes across different deployment environments.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_PATH: str = os.getenv("AMI_INPUT_PATH", "../InputFiles/")
OUTPUT_PATH: str = os.getenv("AMI_OUTPUT_PATH", "../5_clusters_output/")

# ---------------------------------------------------------------------------
# Clustering defaults
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = int(os.getenv("AMI_SEED", "0"))
DEFAULT_N_INIT: int = int(os.getenv("AMI_N_INIT", "5"))
DEFAULT_MAX_ITER_BARYCENTER: int = int(os.getenv("AMI_MAX_ITER_BARYCENTER", "20"))
DEFAULT_DTW_RADIUS: int = int(os.getenv("AMI_DTW_RADIUS", "1"))

# ---------------------------------------------------------------------------
# Outlier removal bounds  (used by preprocessing.clean_outliers)
# ---------------------------------------------------------------------------
OUTLIER_LOWER_BOUND: float = float(os.getenv("AMI_OUTLIER_LB", "1.0"))
OUTLIER_UPPER_BOUND: float = float(os.getenv("AMI_OUTLIER_UB", "400.0"))
OUTLIER_LOWER_LIMIT: float = float(os.getenv("AMI_OUTLIER_LL", "-10.0"))

# ---------------------------------------------------------------------------
# Colour palette (five clusters)
# ---------------------------------------------------------------------------
CLUSTER_COLORS: list[str] = [
    "cornflowerblue",
    "darkorange",
    "forestgreen",
    "tomato",
    "mediumorchid",
]

CLUSTER_COLORS_DICT: dict[str, str] = {
    "DLN": "cornflowerblue",
    "SMD": "darkorange",
    "DEM": "forestgreen",
    "DE": "tomato",
    "DM": "mediumorchid",
}

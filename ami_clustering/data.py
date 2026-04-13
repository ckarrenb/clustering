"""DataLoader: centralised, path-aware data access for AMI pickle and CSV files."""

from __future__ import annotations

import os

import pandas as pd

from . import config
from .preprocessing import clean_outliers


class DataLoader:
    """Load water-use DataFrames from the configured input directory.

    Args:
        input_path: Directory that contains the raw data files.  Defaults
            to :data:`~ami_clustering.config.INPUT_PATH`, which is itself
            overridable via the ``AMI_INPUT_PATH`` environment variable.

    Example::

        loader = DataLoader()
        df = loader.load_water_use_years(["y1_SFR_hourly.pkl", "y2_SFR_hourly.pkl"])
    """

    def __init__(self, input_path: str | None = None) -> None:
        self.input_path = os.path.expanduser(input_path or config.INPUT_PATH)

    # ------------------------------------------------------------------
    # Low-level readers
    # ------------------------------------------------------------------

    def load_pickle(self, filename: str) -> pd.DataFrame:
        """Read *input_path/filename* as a pickle file."""
        return pd.read_pickle(os.path.join(self.input_path, filename))

    def load_csv(self, filename: str, **kwargs) -> pd.DataFrame:
        """Read *input_path/filename* as a CSV file.

        Any extra keyword arguments are forwarded to
        :func:`pandas.read_csv`.
        """
        return pd.read_csv(os.path.join(self.input_path, filename), **kwargs)

    # ------------------------------------------------------------------
    # High-level water-use loaders
    # ------------------------------------------------------------------

    def load_water_use(self, filename: str, clean: bool = True) -> pd.DataFrame:
        """Load a single water-use pickle, optionally removing outliers.

        Args:
            filename: Pickle filename relative to *input_path*.
            clean: Apply :func:`~ami_clustering.preprocessing.clean_outliers`
                after loading.

        Returns:
            Wide DataFrame (datetime index, one user per column).
        """
        df = self.load_pickle(filename)
        return clean_outliers(df) if clean else df

    def load_water_use_years(
        self, filenames: list[str], clean: bool = True
    ) -> pd.DataFrame:
        """Load and concatenate multiple year files on their shared users.

        Files are concatenated with an *inner* join so only users present in
        all files are retained.  Outlier removal is applied once to the
        combined frame.

        Args:
            filenames: Ordered list of pickle filenames (e.g.
                ``['y1_SFR_hourly.pkl', 'y2_SFR_hourly.pkl']``).
            clean: Apply outlier removal after concatenation.

        Returns:
            Concatenated wide DataFrame.
        """
        frames = [self.load_pickle(f) for f in filenames]
        df = pd.concat(frames, join="inner")
        return clean_outliers(df) if clean else df

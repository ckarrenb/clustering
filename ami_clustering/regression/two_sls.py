"""IV 2SLS regression runner."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS


class TwoSLSRegression:
    """Run an Instrumental-Variable 2SLS regression using linearmodels.

    The model specification is::

        Q ~ P_ave  (endogenous)  |  instruments = all remaining columns

    Args:
        data_file: Path to the pickled regression dataset.
    """

    def __init__(self, data_file: str) -> None:
        self.data_file = data_file

    def _load(self) -> pd.DataFrame:
        data = pd.read_pickle(self.data_file)
        data.drop(columns="P", inplace=True, errors="ignore")
        return data

    @staticmethod
    def _prepare(data: pd.DataFrame):
        """Split DataFrame into dependent, endogenous, and instrument arrays."""
        y = data[["Q"]]
        endog = sm.add_constant(data[["P_ave"]])
        instruments = sm.add_constant(data.drop(columns=["Q", "P_ave"]))
        return y, endog, instruments

    def run(self) -> None:
        """Load data, fit the model, and print the summary."""
        t0 = time.perf_counter()
        data = self._load()
        t_load = time.perf_counter()

        y, endog, instruments = self._prepare(data)
        model = IV2SLS(dependent=y, endog=endog, exog=None, instruments=instruments)
        results = model.fit()

        t_end = time.perf_counter()
        print(results.summary)
        print(f"Load time : {t_load - t0:.2f}s")
        print(f"Total time: {t_end - t0:.2f}s")


if __name__ == "__main__":
    TwoSLSRegression("LAP_inst_reg_data_with_dummies.pkl").run()

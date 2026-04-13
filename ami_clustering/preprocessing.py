"""Data-preprocessing helpers: outlier removal and temporal aggregations.

These functions are the analytical foundation used by every analysis runner.
The season row layout produced by :func:`groupby_season` is:

    rows  0-23  summer  (Jun–Aug)
    rows 24-47  autumn  (Sep–Nov)
    rows 48-71  winter  (Dec–Feb)
    rows 72-95  spring  (Mar–May)
"""

from __future__ import annotations

import pandas as pd

from . import config


def clean_outliers(
    df: pd.DataFrame,
    lb: float = config.OUTLIER_LOWER_BOUND,
    ub: float = config.OUTLIER_UPPER_BOUND,
    ll: float = config.OUTLIER_LOWER_LIMIT,
) -> pd.DataFrame:
    """Drop columns that fail any of three value tests.

    Args:
        df: Wide DataFrame (datetime index, one user per column).
        lb: Minimum *all-rows* threshold – columns whose every value is
            below *lb* are removed (flat-zero meters).
        ub: Maximum *any-row* threshold – columns with a single value
            above *ub* are removed (anomalous spikes).
        ll: Minimum *any-row* threshold – columns with a single negative
            value below *ll* are removed (bad readings).

    Returns:
        Filtered DataFrame with out-of-bounds columns removed.
    """
    df = df[df.columns[~((df < lb).all(axis=0))]]
    df = df[df.columns[~((df > ub).any(axis=0))]]
    df = df[df.columns[~((df < ll).any(axis=0))]]
    return df


def split_week(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame into weekday and weekend subsets.

    Args:
        df: DataFrame with a :class:`~pandas.DatetimeIndex`.

    Returns:
        *(weekdays, weekends)* where weekdays are Mon–Fri (0–4).
    """
    weekdays = df.loc[df.index.weekday.isin([0, 1, 2, 3, 4])]
    weekends = df.loc[df.index.weekday.isin([5, 6])]
    return weekdays, weekends


def groupby_year(df: pd.DataFrame, op: str = "mean") -> pd.DataFrame:
    """Average (or sum) weekday demand by hour of day across all years.

    Args:
        df: Hourly water-use DataFrame (users as columns).
        op: Aggregation operation – ``'mean'`` or ``'total'``.

    Returns:
        DataFrame with 24 rows (hours 0–23), users as columns.

    Raises:
        ValueError: If *op* is not ``'mean'`` or ``'total'``.
    """
    weekdays, _ = split_week(df)
    if op == "mean":
        result = weekdays.groupby(weekdays.index.hour).mean()
    elif op == "total":
        result = weekdays.groupby(weekdays.index.hour).sum()
    else:
        raise ValueError(f"Unknown operation '{op}'. Use 'mean' or 'total'.")
    result.reset_index(drop=True, inplace=True)
    return result


def groupby_month(df: pd.DataFrame) -> pd.DataFrame:
    """Average weekday demand by (month, hour-of-day).

    Args:
        df: Hourly water-use DataFrame (users as columns).

    Returns:
        DataFrame with 12 × 24 = 288 rows, users as columns.
    """
    weekdays, _ = split_week(df)
    result = weekdays.groupby([weekdays.index.month, weekdays.index.hour]).mean()
    result.reset_index(drop=True, inplace=True)
    return result


def groupby_season(df: pd.DataFrame) -> pd.DataFrame:
    """Average weekday demand by (season, hour-of-day).

    Seasons follow a meteorological definition:

    * summer – Jun, Jul, Aug
    * autumn – Sep, Oct, Nov
    * winter – Dec, Jan, Feb
    * spring – Mar, Apr, May

    Args:
        df: Hourly water-use DataFrame (users as columns).

    Returns:
        DataFrame with 96 rows (4 seasons × 24 hours), users as columns.
    """
    _seasons: dict[str, list[int]] = {
        "summer": [6, 7, 8],
        "autumn": [9, 10, 11],
        "winter": [12, 1, 2],
        "spring": [3, 4, 5],
    }
    weekdays, _ = split_week(df)

    def _avg(months: list[int]) -> pd.DataFrame:
        subset = weekdays.loc[weekdays.index.month.isin(months)]
        return subset.groupby(subset.index.hour).mean()

    result = pd.concat([_avg(months) for months in _seasons.values()])
    result.reset_index(drop=True, inplace=True)
    return result

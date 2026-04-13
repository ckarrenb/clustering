"""Unit tests for ami_clustering.preprocessing."""

import pandas as pd
import numpy as np
import pytest

from ami_clustering.preprocessing import (
    clean_outliers,
    split_week,
    groupby_year,
    groupby_season,
    groupby_month,
)


@pytest.fixture()
def hourly_df() -> pd.DataFrame:
    """Two years of synthetic hourly data for three users."""
    idx = pd.date_range("2022-01-01", periods=8760 * 2, freq="h")
    rng = np.random.default_rng(42)
    data = rng.uniform(5, 50, size=(len(idx), 3))
    return pd.DataFrame(data, index=idx, columns=["u1", "u2", "u3"])


# ---------------------------------------------------------------------------
# clean_outliers
# ---------------------------------------------------------------------------


def test_clean_outliers_removes_flat_zero_column(hourly_df):
    hourly_df["zero"] = 0.0
    result = clean_outliers(hourly_df)
    assert "zero" not in result.columns


def test_clean_outliers_removes_spike_column(hourly_df):
    hourly_df["spike"] = 5.0
    hourly_df.loc[hourly_df.index[0], "spike"] = 500.0  # single spike above 400
    result = clean_outliers(hourly_df)
    assert "spike" not in result.columns


def test_clean_outliers_removes_negative_column(hourly_df):
    hourly_df["neg"] = 5.0
    hourly_df.loc[hourly_df.index[0], "neg"] = -50.0
    result = clean_outliers(hourly_df)
    assert "neg" not in result.columns


def test_clean_outliers_keeps_valid_columns(hourly_df):
    result = clean_outliers(hourly_df)
    assert set(result.columns) == {"u1", "u2", "u3"}


# ---------------------------------------------------------------------------
# split_week
# ---------------------------------------------------------------------------


def test_split_week_no_overlap(hourly_df):
    wd, we = split_week(hourly_df)
    assert set(wd.index) & set(we.index) == set()


def test_split_week_covers_all_rows(hourly_df):
    wd, we = split_week(hourly_df)
    assert len(wd) + len(we) == len(hourly_df)


# ---------------------------------------------------------------------------
# groupby_year
# ---------------------------------------------------------------------------


def test_groupby_year_returns_24_rows(hourly_df):
    result = groupby_year(hourly_df)
    assert len(result) == 24


def test_groupby_year_invalid_op(hourly_df):
    with pytest.raises(ValueError):
        groupby_year(hourly_df, op="invalid")


# ---------------------------------------------------------------------------
# groupby_season
# ---------------------------------------------------------------------------


def test_groupby_season_returns_96_rows(hourly_df):
    result = groupby_season(hourly_df)
    assert len(result) == 96


# ---------------------------------------------------------------------------
# groupby_month
# ---------------------------------------------------------------------------


def test_groupby_month_returns_288_rows(hourly_df):
    result = groupby_month(hourly_df)
    assert len(result) == 288

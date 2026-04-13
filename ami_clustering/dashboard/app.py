"""Interactive Dash dashboard for exploring water-use clusters."""

from __future__ import annotations

import warnings

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html
from dash.exceptions import PreventUpdate

import ami_clustering.preprocessing as pp
from ami_clustering import config
from ami_clustering.data import DataLoader

warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)


class WaterUseDashboard:
    """Dash application for interactively exploring hourly demand patterns.

    The dashboard provides two dropdowns:

    * **Sample size** – how many randomly-sampled users to include.
    * **Feature** – temporal aggregation (year / season / month).

    Args:
        input_path: Override for :data:`~ami_clustering.config.INPUT_PATH`.
        n_clusters: Number of clusters shown in the cluster dropdown
            (cosmetic) – defaults to 4.
        debug: Run Dash development server with debug mode enabled.
    """

    _FEATURE_MAP = {
        "Average weekday demand pattern per year": pp.groupby_year,
        "Average weekday demand pattern per season": pp.groupby_season,
        "Average weekday demand pattern per month": pp.groupby_month,
    }

    def __init__(
        self,
        input_path: str | None = None,
        n_clusters: int = 4,
        debug: bool = True,
    ) -> None:
        self.loader = DataLoader(input_path)
        self.n_clusters = n_clusters
        self.debug = debug
        self._water_use: pd.DataFrame | None = None
        self.app = Dash(__name__)
        self._build_layout()
        self._register_callbacks()

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    @property
    def water_use(self) -> pd.DataFrame:
        """Lazy-load and cache the cleaned water-use DataFrame."""
        if self._water_use is None:
            self._water_use = self.loader.load_water_use("y1_SFR_hourly.pkl")
        return self._water_use

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        clusters = list(range(self.n_clusters))
        features = list(self._FEATURE_MAP.keys())

        self.app.layout = html.Div(
            [
                html.H4("Explore Lakewood Water User Clusters"),
                html.Div(
                    [
                        html.Div(
                            [
                                html.P("Water User Cluster"),
                                dcc.Dropdown(
                                    id="cluster",
                                    options=clusters,
                                    value=clusters[-1],
                                    clearable=False,
                                ),
                            ],
                            style={"width": "31%", "display": "inline-block"},
                        ),
                        html.Div(
                            [
                                html.P("Sample size"),
                                dcc.Dropdown(
                                    id="sample",
                                    options=list(range(100, 1001, 100)),
                                    placeholder="Select a sample size",
                                ),
                            ],
                            style={
                                "width": "31%",
                                "float": "right",
                                "display": "inline-block",
                            },
                        ),
                        html.Div(
                            [
                                html.P("Feature"),
                                dcc.Dropdown(
                                    id="feature",
                                    options=features,
                                    value=features[0],
                                    clearable=False,
                                ),
                            ],
                            style={
                                "width": "31%",
                                "float": "center",
                                "display": "inline-block",
                            },
                        ),
                    ]
                ),
                dcc.Graph(id="time-series-chart"),
            ]
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _register_callbacks(self) -> None:
        @self.app.callback(
            Output("time-series-chart", "figure"),
            Input("sample", "value"),
            Input("feature", "value"),
        )
        def display_time_series(sample: int | None, feature: str) -> object:
            if feature not in self._FEATURE_MAP:
                raise PreventUpdate

            average_use = self._FEATURE_MAP[feature](self.water_use)
            fig = px.line(
                average_use,
                x=average_use.index,
                y=average_use.iloc[:, 0],
            )
            fig.update_layout(
                height=650,
                xaxis_title="Time",
                yaxis_title="Water Use (gallons)",
            )
            return fig

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start the Dash development server."""
        self.app.run_server(debug=self.debug)


if __name__ == "__main__":
    WaterUseDashboard().run()

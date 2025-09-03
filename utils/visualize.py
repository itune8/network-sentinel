"""Visualization utilities for the dashboard."""

import plotly.express as px
import pandas as pd


def plot_threat_distribution(predictions):
    """Pie chart of attack type distribution."""
    counts = predictions["prediction"].value_counts().reset_index()
    counts.columns = ["Attack Type", "Count"]

    color_map = {
        "Normal": "#2ecc71",
        "DoS": "#e74c3c",
        "Probe": "#f39c12",
        "R2L": "#e67e22",
        "U2R": "#c0392b",
    }

    fig = px.pie(
        counts,
        values="Count",
        names="Attack Type",
        color="Attack Type",
        color_discrete_map=color_map,
        hole=0.4,
    )
    fig.update_layout(
        margin=dict(t=30, b=30, l=30, r=30),
        height=350,
        font=dict(size=14),
    )
    return fig

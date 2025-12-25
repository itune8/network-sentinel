"""Visualization utilities for the dashboard."""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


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


def plot_confidence_histogram(predictions):
    """Histogram of prediction confidence scores."""
    fig = px.histogram(
        predictions,
        x="confidence",
        nbins=30,
        color="prediction",
        color_discrete_map={
            "Normal": "#2ecc71",
            "DoS": "#e74c3c",
            "Probe": "#f39c12",
            "R2L": "#e67e22",
            "U2R": "#c0392b",
        },
        barmode="overlay",
        opacity=0.7,
    )
    fig.update_layout(
        xaxis_title="Confidence Score",
        yaxis_title="Count",
        margin=dict(t=30, b=30),
        height=300,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def plot_feature_importance(top_features):
    """Horizontal bar chart of feature importances."""
    names, scores = zip(*reversed(top_features))
    fig = go.Figure(go.Bar(
        x=list(scores),
        y=list(names),
        orientation="h",
        marker_color="#3498db",
    ))
    fig.update_layout(
        xaxis_title="Importance Score",
        margin=dict(t=20, b=30, l=150, r=30),
        height=400,
    )
    return fig


def plot_traffic_timeline(n_points=100):
    """Simulated real-time traffic timeline."""
    rng = np.random.RandomState(42)
    timestamps = pd.date_range(end=pd.Timestamp.now(), periods=n_points, freq="1min")
    normal = rng.poisson(50, n_points)
    attacks = rng.poisson(5, n_points)
    attacks[rng.choice(n_points, 5, replace=False)] = rng.randint(20, 60, 5)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps, y=normal, mode="lines",
        name="Normal", line=dict(color="#2ecc71", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=timestamps, y=attacks, mode="lines",
        name="Attacks", line=dict(color="#e74c3c", width=2),
    ))
    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Packets / min",
        margin=dict(t=30, b=30),
        height=300,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def plot_attack_radar(probabilities):
    """Radar chart of attack probabilities for a single prediction."""
    categories = list(probabilities.keys())
    values = list(probabilities.values())
    values.append(values[0])
    categories.append(categories[0])

    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=categories,
        fill="toself",
        fillcolor="rgba(52, 152, 219, 0.3)",
        line=dict(color="#3498db", width=2),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        margin=dict(t=40, b=40),
        height=350,
    )
    return fig


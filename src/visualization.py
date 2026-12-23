"""Accessible PCA, profile heatmap, and stability visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.model import SegmentationRun

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"
PALETTE = ["#42DCE8", "#FFAD66", "#B7A6FF", "#7EDB9A", "#F4D35E", "#F28BA8", "#73A7FF", "#D49A72"]
SYMBOLS = ["circle", "diamond", "square", "x", "triangle-up", "cross", "circle-open", "diamond-open"]


def style_figure(figure: go.Figure, height: int = 410) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 56, "r": 24, "t": 48, "b": 54},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
        colorway=PALETTE,
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def pca_figure(run: SegmentationRun, selected_segment: int) -> go.Figure:
    figure = go.Figure()
    customers = run.scored_customers
    for cluster in sorted(customers["cluster"].unique()):
        mask = customers["cluster"] == cluster
        group = customers.loc[mask]
        figure.add_trace(
            go.Scatter(
                x=run.projection[mask.to_numpy(), 0],
                y=run.projection[mask.to_numpy(), 1],
                mode="markers",
                name=f"Segment {cluster}",
                marker={
                    "size": 7,
                    "color": PALETTE[cluster % len(PALETTE)],
                    "symbol": SYMBOLS[cluster % len(SYMBOLS)],
                    "opacity": 0.58,
                },
                customdata=group[["customer_id", "recency_days", "spend_12m_usd"]],
                hovertemplate=(
                    "%{customdata[0]}<br>Recency %{customdata[1]} days"
                    "<br>Spend $%{customdata[2]:,.2f}<extra></extra>"
                ),
            )
        )
    representatives = run.representatives.loc[run.representatives["cluster"] == selected_segment]
    indices = representatives.index.to_numpy()
    figure.add_trace(
        go.Scatter(
            x=run.projection[indices, 0],
            y=run.projection[indices, 1],
            mode="markers",
            name=f"S{selected_segment} reps ◇",
            marker={"size": 17, "symbol": "diamond-open", "color": ORANGE, "line": {"width": 2}},
            customdata=representatives[["customer_id"]],
            hovertemplate="%{customdata[0]} · representative<extra></extra>",
        )
    )
    figure.update_xaxes(title=f"PC1 · {run.pca.explained_variance_ratio_[0]:.1%} variance")
    figure.update_yaxes(title=f"PC2 · {run.pca.explained_variance_ratio_[1]:.1%}")
    return style_figure(figure, height=470)


def profile_heatmap_figure(profile: pd.DataFrame, selected_segment: int) -> go.Figure:
    labels = ["Recency log", "Frequency log", "Spend log", "Sessions log", "Engagement", "Returns"]
    figure = go.Figure(
        go.Heatmap(
            z=profile.to_numpy(),
            x=labels,
            y=[f"Segment {index}" for index in profile.index],
            colorscale=[[0, ORANGE], [0.5, "#101827"], [1, CYAN]],
            zmid=0,
            colorbar={"title": "Mean z-score"},
            hovertemplate="%{y}<br>%{x}<br>Mean z %{z:+.2f}<extra></extra>",
        )
    )
    if selected_segment in profile.index:
        row = list(profile.index).index(selected_segment)
        figure.add_shape(
            type="rect",
            x0=-0.49,
            x1=len(labels) - 0.51,
            y0=row - 0.45,
            y1=row + 0.45,
            xref="x",
            yref="y",
            line={"color": ORANGE, "width": 3},
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )
    figure.update_xaxes(title="Standardized model feature", tickangle=-25)
    figure.update_yaxes(title="")
    return style_figure(figure, height=390)


def spend_distribution_figure(customers: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for zero, label, color in ((False, "Active", CYAN), (True, "Zero activity", ORANGE)):
        group = customers.loc[customers["zero_activity"] == zero]
        figure.add_trace(
            go.Histogram(
                x=group["spend_12m_usd"].clip(upper=2_000),
                name=label,
                nbinsx=45,
                opacity=0.62,
                marker={"color": color},
            )
        )
    figure.update_layout(barmode="overlay")
    figure.update_xaxes(title="Annual spend (USD, capped at $2,000 for readability)")
    figure.update_yaxes(title="Customers")
    return style_figure(figure, height=350)


def stability_figure(stability: pd.DataFrame, k: int) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=stability["seed"].astype(str),
            y=stability["ari_to_reference"],
            mode="lines+markers",
            name=f"K={k} · adjusted Rand agreement",
            line={"color": CYAN, "width": 2.5},
            marker={"size": 9, "symbol": "diamond"},
            hovertemplate="Seed %{x}<br>ARI %{y:.3f}<extra></extra>",
        )
    )
    figure.add_hline(
        y=1,
        line_color=MUTED,
        line_dash="dot",
        annotation_text="Identical labels",
        annotation_font_color=MUTED,
    )
    figure.update_xaxes(title="Fitting seed")
    figure.update_yaxes(title="Adjusted Rand agreement", range=[0, 1.03])
    return style_figure(figure, height=350)

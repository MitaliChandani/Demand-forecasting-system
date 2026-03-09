"""
visualizations.py
-----------------
Plotly-based interactive visualization utilities for the Streamlit dashboard.

Charts:
- Historical demand with outliers highlighted
- Forecast with confidence interval ribbon
- Model comparison bar chart
- Trend + Seasonality decomposition
- Scenario simulation overlay
- Feature importance plot

Author: Demand Forecasting System
Purpose: B.Tech Major Project — interactive visualizations
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional

from models.models import ForecastResult

# ── Color palette ────────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#2563EB",   # blue
    "secondary": "#7C3AED",   # purple
    "success":   "#059669",   # green
    "warning":   "#D97706",   # amber
    "danger":    "#DC2626",   # red
    "neutral":   "#6B7280",   # gray
    "bg":        "#0F172A",   # dark bg
    "surface":   "#1E293B",   # card bg
    "text":      "#F8FAFC",   # light text
}

MODEL_COLORS = {
    "Moving Average":       "#94A3B8",
    "Exponential Smoothing": "#38BDF8",
    "SARIMA":               "#818CF8",
    "Random Forest":        "#34D399",
    "XGBoost":              "#FB923C",
    "LightGBM":             "#F472B6",
    "Prophet":              "#FBBF24",
}

DARK_LAYOUT = dict(
    paper_bgcolor="#0F172A",
    plot_bgcolor="#1E293B",
    font=dict(color="#CBD5E1", family="IBM Plex Sans, monospace"),
    title_font=dict(color="#F8FAFC", size=16),
    xaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
    yaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
    legend=dict(bgcolor="#1E293B", bordercolor="#334155", borderwidth=1),
    margin=dict(l=40, r=20, t=50, b=40),
)


def plot_historical_demand(
    series: pd.Series,
    outlier_mask: Optional[pd.Series] = None,
    title: str = "Historical Demand",
) -> go.Figure:
    """
    Line chart of historical sales with optional outlier markers.

    Parameters
    ----------
    series       : pd.Series indexed by date
    outlier_mask : boolean Series, True = outlier
    """
    fig = go.Figure()

    # ── Main sales line ──────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=series.index, y=series.values,
        mode="lines",
        name="Sales",
        line=dict(color=PALETTE["primary"], width=1.5),
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Sales: %{y:.1f}<extra></extra>",
    ))

    # ── Rolling average overlay ──────────────────────────────────────────────
    rolling = series.rolling(7, center=True).mean()
    fig.add_trace(go.Scatter(
        x=rolling.index, y=rolling.values,
        mode="lines",
        name="7-Day MA",
        line=dict(color=PALETTE["warning"], width=2, dash="dot"),
    ))

    # ── Outlier markers ──────────────────────────────────────────────────────
    if outlier_mask is not None and outlier_mask.any():
        outlier_dates = series.index[outlier_mask.values]
        outlier_vals  = series.values[outlier_mask.values]
        fig.add_trace(go.Scatter(
            x=outlier_dates, y=outlier_vals,
            mode="markers",
            name="Outlier",
            marker=dict(color=PALETTE["danger"], size=8, symbol="x"),
        ))

    fig.update_layout(title=title, **DARK_LAYOUT, height=380)
    return fig


def plot_forecast(
    historical: pd.Series,
    result: ForecastResult,
    title: str = "Demand Forecast",
) -> go.Figure:
    """
    Combined chart: historical line + forecast line + CI ribbon.
    """
    color = MODEL_COLORS.get(result.model_name, PALETTE["secondary"])
    fig = go.Figure()

    # ── Historical sales ─────────────────────────────────────────────────────
    show_n = min(180, len(historical))
    hist_slice = historical.iloc[-show_n:]
    fig.add_trace(go.Scatter(
        x=hist_slice.index, y=hist_slice.values,
        mode="lines",
        name="Historical",
        line=dict(color=PALETTE["primary"], width=1.5),
    ))

    # ── CI ribbon ────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=list(result.forecast.index) + list(result.forecast.index[::-1]),
        y=list(result.upper_bound.values) + list(result.lower_bound.values[::-1]),
        fill="toself",
        fillcolor=f"rgba{tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0,2,4)) + (0.15,)}",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% CI",
        showlegend=True,
    ))

    # ── Forecast line ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=result.forecast.index, y=result.forecast.values,
        mode="lines+markers",
        name=f"{result.model_name} Forecast",
        line=dict(color=color, width=2.5),
        marker=dict(size=4),
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Forecast: %{y:.1f}<extra></extra>",
    ))

    # ── Vertical divider at forecast start ───────────────────────────────────
    split_date = result.forecast.index[0]
    fig.add_vline(x=str(split_date), line_dash="dash", line_color=PALETTE["neutral"], opacity=0.5)
    fig.add_annotation(x=str(split_date), y=1, yref="paper",
                       text="Forecast →", showarrow=False,
                       font=dict(color=PALETTE["neutral"], size=11), xanchor="left")

    fig.update_layout(title=title, **DARK_LAYOUT, height=420)
    return fig


def plot_multi_model_forecast(
    historical: pd.Series,
    results: Dict[str, ForecastResult],
) -> go.Figure:
    """
    Overlay forecasts from all models on a single chart for comparison.
    """
    fig = go.Figure()

    # Historical
    show_n = min(90, len(historical))
    hist = historical.iloc[-show_n:]
    fig.add_trace(go.Scatter(
        x=hist.index, y=hist.values, mode="lines",
        name="Historical", line=dict(color=PALETTE["primary"], width=2),
    ))

    for name, res in results.items():
        color = MODEL_COLORS.get(name, "#AAAAAA")
        fig.add_trace(go.Scatter(
            x=res.forecast.index, y=res.forecast.values, mode="lines",
            name=name, line=dict(color=color, width=1.8),
        ))

    fig.update_layout(title="All Models — Forecast Comparison", **DARK_LAYOUT, height=420)
    return fig


def plot_model_comparison_bar(comparison_df: pd.DataFrame, metric: str = "RMSE") -> go.Figure:
    """
    Horizontal bar chart comparing models on a chosen metric.
    Lower is better for MAE/RMSE/MAPE; higher is better for R².
    """
    if metric not in comparison_df.columns:
        return go.Figure()

    df_sorted = comparison_df.sort_values(metric, ascending=(metric != "R²"))
    colors = [MODEL_COLORS.get(m, "#888") for m in df_sorted["Model"]]

    fig = go.Figure(go.Bar(
        x=df_sorted[metric],
        y=df_sorted["Model"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.2f}" for v in df_sorted[metric]],
        textposition="auto",
    ))

    fig.update_layout(
        title=f"Model Comparison — {metric}",
        xaxis_title=metric,
        **DARK_LAYOUT,
        height=350,
    )
    return fig


def plot_decomposition(series: pd.Series) -> go.Figure:
    """
    Manual trend + seasonality + residual decomposition using rolling windows.
    (Avoids statsmodels dependency for this chart.)
    """
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=["Original", "Trend (30-day MA)", "Weekly Seasonality", "Residual"],
        shared_xaxes=True,
        vertical_spacing=0.06,
    )

    # Original
    fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines",
                             line=dict(color=PALETTE["primary"], width=1.2), name="Original"), row=1, col=1)

    # Trend (30-day centered moving average)
    trend = series.rolling(30, center=True).mean()
    fig.add_trace(go.Scatter(x=trend.index, y=trend.values, mode="lines",
                             line=dict(color=PALETTE["warning"], width=2), name="Trend"), row=2, col=1)

    # Seasonality: detrended series smoothed at weekly level
    detrended = series - trend.fillna(method="bfill").fillna(method="ffill")
    seasonal  = detrended.rolling(7, center=True).mean()
    fig.add_trace(go.Scatter(x=seasonal.index, y=seasonal.values, mode="lines",
                             line=dict(color=PALETTE["secondary"], width=1.5), name="Seasonal"), row=3, col=1)

    # Residual
    residual = series - trend.fillna(0) - seasonal.fillna(0)
    fig.add_trace(go.Scatter(x=residual.index, y=residual.values, mode="lines",
                             line=dict(color=PALETTE["danger"], width=1), name="Residual"), row=4, col=1)

    fig.update_layout(
        title="Trend & Seasonality Decomposition",
        showlegend=False,
        height=700,
        **DARK_LAYOUT,
    )
    return fig


def plot_scenario_simulation(
    baseline_result: ForecastResult,
    scenario_result: ForecastResult,
) -> go.Figure:
    """
    Compare baseline vs scenario forecast (e.g., with vs without promotion).
    """
    fig = go.Figure()

    color_base = PALETTE["primary"]
    color_scen = PALETTE["success"]

    fig.add_trace(go.Scatter(
        x=baseline_result.forecast.index,
        y=baseline_result.forecast.values,
        mode="lines",
        name="Baseline Forecast",
        line=dict(color=color_base, width=2),
    ))

    fig.add_trace(go.Scatter(
        x=scenario_result.forecast.index,
        y=scenario_result.forecast.values,
        mode="lines",
        name="Scenario Forecast",
        line=dict(color=color_scen, width=2, dash="dash"),
    ))

    # Shade difference
    diff = scenario_result.forecast - baseline_result.forecast
    positive_mask = diff >= 0
    fig.add_trace(go.Scatter(
        x=list(baseline_result.forecast.index) + list(scenario_result.forecast.index[::-1]),
        y=list(baseline_result.forecast.values) + list(scenario_result.forecast.values[::-1]),
        fill="toself",
        fillcolor="rgba(5,150,105,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Impact",
        showlegend=True,
    ))

    total_lift = float(scenario_result.forecast.sum() - baseline_result.forecast.sum())
    pct_lift   = total_lift / (baseline_result.forecast.sum() + 1e-8) * 100

    fig.update_layout(
        title=f"Scenario Simulation — Total Demand Impact: {total_lift:+.0f} units ({pct_lift:+.1f}%)",
        **DARK_LAYOUT,
        height=400,
    )
    return fig


def plot_feature_importance(model, feature_names: List[str], top_n: int = 20) -> go.Figure:
    """
    Horizontal bar chart of feature importances from a tree-based ML model.
    """
    if not hasattr(model, "feature_importances_"):
        if hasattr(model, "rf"):
            importances = model.rf.feature_importances_
        elif hasattr(model, "model_mean"):
            importances = model.model_mean.feature_importances_
        else:
            return go.Figure()
    else:
        importances = model.feature_importances_

    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=True).tail(top_n)

    fig = go.Figure(go.Bar(
        x=imp_df["Importance"], y=imp_df["Feature"],
        orientation="h",
        marker=dict(
            color=imp_df["Importance"],
            colorscale="Blues",
        ),
    ))

    fig.update_layout(
        title="Feature Importance (Top Features)",
        xaxis_title="Importance Score",
        **DARK_LAYOUT,
        height=max(300, top_n * 22),
    )
    return fig


def plot_outlier_analysis(series: pd.Series, outlier_mask: pd.Series) -> go.Figure:
    """
    Box plot + time series with outlier annotations.
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Sales Distribution", "Outliers Over Time"],
        column_widths=[0.3, 0.7],
    )

    # Box plot
    fig.add_trace(go.Box(
        y=series.values,
        name="Sales",
        boxmean="sd",
        marker_color=PALETTE["primary"],
        line_color=PALETTE["primary"],
    ), row=1, col=1)

    # Time series with outliers highlighted
    normal_mask = ~outlier_mask.values
    fig.add_trace(go.Scatter(
        x=series.index[normal_mask], y=series.values[normal_mask],
        mode="lines", name="Normal",
        line=dict(color=PALETTE["primary"], width=1),
    ), row=1, col=2)

    if outlier_mask.any():
        out_idx = outlier_mask.values
        fig.add_trace(go.Scatter(
            x=series.index[out_idx], y=series.values[out_idx],
            mode="markers", name="Outlier",
            marker=dict(color=PALETTE["danger"], size=8, symbol="x"),
        ), row=1, col=2)

    fig.update_layout(
        title=f"Outlier Analysis — {int(outlier_mask.sum())} outliers detected",
        showlegend=True,
        **DARK_LAYOUT,
        height=380,
    )
    return fig

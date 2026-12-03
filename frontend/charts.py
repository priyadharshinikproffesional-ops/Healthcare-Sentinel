"""
Healthcare Sentinel - Interactive Plotly Visualizations
Module: frontend/charts.py

Creates publication-grade interactive charts for the command center:
radar risk profiles, demand forecasting curves, and operational timelines.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from frontend.styles import COMMAND_CENTER_TEMPLATE


def plot_radar_risk(department: str, components: Dict[str, float]) -> go.Figure:
    """
    Creates a radar chart showing the 5 operational pressure vectors for a department.
    """
    categories = [
        "Bed Occupancy<br>(Max 35)",
        "Patient Inflow<br>(Max 25)",
        "Staffing Gap<br>(Max 20)",
        "Length of Stay<br>(Max 10)",
        "Care Strain<br>(Max 10)",
    ]

    values = [
        components.get("occupancy_pts", 0.0),
        components.get("admissions_pts", 0.0),
        components.get("staffing_pts", 0.0),
        components.get("stay_pts", 0.0),
        components.get("satisfaction_pts", 0.0),
    ]

    # Close the radar loop
    values_closed = values + [values[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(56, 189, 248, 0.25)",
        line=dict(color="#38BDF8", width=2.5),
        marker=dict(size=7, color="#00F2FE", symbol="diamond"),
        name=department.upper(),
    ))

    fig.update_layout(
        template="command_center",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 35],
                gridcolor="rgba(148, 163, 184, 0.15)",
                linecolor="rgba(148, 163, 184, 0.2)",
                tickfont=dict(color="#94A3B8", size=9),
            ),
            angularaxis=dict(
                gridcolor="rgba(148, 163, 184, 0.15)",
                linecolor="rgba(148, 163, 184, 0.2)",
                tickfont=dict(color="#E2E8F0", size=11),
            ),
            bgcolor="rgba(15, 23, 42, 0.5)",
        ),
        margin=dict(l=40, r=40, t=30, b=30),
        height=320,
        showlegend=False,
    )

    return fig


def plot_demand_forecast(
    df: pd.DataFrame,
    service: str,
    target_week: int,
    forecasted_val: float,
) -> go.Figure:
    """
    Plots historical admissions curve and forward-looking AI forecast with uncertainty envelope.
    """
    sub_df = df[df["service"] == service].sort_values("week").copy()
    hist_sub = sub_df[sub_df["week"] <= target_week].copy()

    fig = go.Figure()

    # 1. Historical Actual Admissions
    fig.add_trace(go.Scatter(
        x=hist_sub["week"],
        y=hist_sub["patients_admitted"],
        mode="lines+markers",
        name="Historical Admissions",
        line=dict(color="#38BDF8", width=2.5),
        marker=dict(size=6, color="#0284C7"),
    ))

    # 2. AI Forecast Connection
    next_week = target_week + 1
    last_actual = hist_sub["patients_admitted"].iloc[-1]

    # Forecast uncertainty envelope (+/- 1.77 MAE standard uncertainty)
    uncertainty = 1.77
    upper_bound = min(12.0, forecasted_val + uncertainty)
    lower_bound = max(1.0, forecasted_val - uncertainty)

    fig.add_trace(go.Scatter(
        x=[target_week, next_week, next_week, target_week],
        y=[last_actual, upper_bound, lower_bound, last_actual],
        fill="toself",
        fillcolor="rgba(129, 140, 248, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="Forecast Uncertainty (±MAE)",
    ))

    fig.add_trace(go.Scatter(
        x=[target_week, next_week],
        y=[last_actual, forecasted_val],
        mode="lines+markers",
        name="AI Projected Demand",
        line=dict(color="#818CF8", width=3, dash="dot"),
        marker=dict(size=9, color="#C084FC", symbol="star"),
    ))

    # Threshold line at 6 (Tier 2 Surge Threshold)
    fig.add_hline(
        y=6,
        line_dash="dash",
        line_color="rgba(239, 68, 68, 0.6)",
        annotation_text="Surge Threshold (Tier 2 ≥ 6 pts)",
        annotation_position="bottom right",
        annotation_font=dict(color="#EF4444", size=10),
    )

    fig.update_layout(
        template="command_center",
        title=f"{service.upper()} — Projected Operational Demand vs Historical Actuals",
        xaxis_title="Operating Week (1 to 52)",
        yaxis_title="Weekly Patient Admissions",
        yaxis=dict(range=[0, 12]),
        margin=dict(l=30, r=30, t=50, b=30),
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def plot_department_timeline(df: pd.DataFrame) -> go.Figure:
    """
    Plots historical operational event heatmap / timeline across departments and weeks.
    """
    fig = px.density_heatmap(
        df,
        x="week",
        y="service",
        z="max_occupancy",
        nbinsx=52,
        color_continuous_scale="Reds",
        title="Weekly Operational Bed Pressure Timeline (Peak Census across 52 Weeks)",
        labels={"week": "Operating Week", "service": "Department", "max_occupancy": "Peak Beds"},
    )

    fig.update_layout(
        template="command_center",
        height=260,
        margin=dict(l=30, r=30, t=45, b=30),
        coloraxis_colorbar=dict(title="Peak Beds", len=0.8),
    )

    return fig


def plot_simulator_delta_chart(current_scores: Dict[str, float], simulated_scores: Dict[str, float]) -> go.Figure:
    """
    Bar comparison chart showing Current Operational Risk vs Simulated Risk after What-If staffing.
    """
    departments = list(current_scores.keys())
    curr_vals = [current_scores[d] for d in departments]
    sim_vals = [simulated_scores[d] for d in departments]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=[d.upper() for d in departments],
        y=curr_vals,
        name="Current Risk Score",
        marker_color="rgba(239, 68, 68, 0.8)",
        text=[f"{v:.1f}" for v in curr_vals],
        textposition="auto",
    ))

    fig.add_trace(go.Bar(
        x=[d.upper() for d in departments],
        y=sim_vals,
        name="Simulated Risk Post-Allocation",
        marker_color="rgba(16, 185, 129, 0.8)",
        text=[f"{v:.1f}" for v in sim_vals],
        textposition="auto",
    ))

    fig.update_layout(
        template="command_center",
        barmode="group",
        title="Operational Pressure Mitigation Comparison",
        yaxis_title="Risk Score (0 - 100)",
        yaxis=dict(range=[0, 100]),
        height=320,
        margin=dict(l=30, r=30, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig

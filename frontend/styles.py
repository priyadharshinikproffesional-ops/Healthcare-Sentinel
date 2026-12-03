"""
Healthcare Sentinel - Frontend Design System & Custom CSS
Module: frontend/styles.py

Defines dark modern command-center aesthetics, glassmorphism card components,
and Plotly dark theme configurations.
"""

import plotly.io as pio
import plotly.graph_objects as go

# -------------------------------------------------------------
# PLOTLY COMMAND CENTER THEME CONFIGURATION
# -------------------------------------------------------------
COMMAND_CENTER_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.4)",
        font=dict(family="Inter, -apple-system, sans-serif", color="#E2E8F0", size=12),
        title=dict(font=dict(color="#F8FAFC", size=15)),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
            tickfont=dict(color="#94A3B8"),
            title=dict(font=dict(color="#CBD5E1")),
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
            tickfont=dict(color="#94A3B8"),
            title=dict(font=dict(color="#CBD5E1")),
        ),
        legend=dict(
            font=dict(color="#CBD5E1"),
            bgcolor="rgba(15, 23, 42, 0.6)",
            bordercolor="rgba(148, 163, 184, 0.15)",
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            font_color="#F8FAFC",
            bordercolor="#38BDF8",
        ),
    )
)
pio.templates["command_center"] = COMMAND_CENTER_TEMPLATE


# -------------------------------------------------------------
# RAW CUSTOM CSS STYLESHEET
# -------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Import Inter Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Main Background and Typography */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif !important;
}

.stApp {
    background: radial-gradient(circle at 10% 20%, #0d1527 0%, #070b14 90%) !important;
    color: #F1F5F9;
}

/* Header Container */
.sentinel-header {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.7) 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4), inset 0 0 16px rgba(56, 189, 248, 0.08);
}

.sentinel-title {
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #38BDF8 0%, #818CF8 50%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    text-transform: uppercase;
}

.sentinel-subtitle {
    font-size: 14px;
    font-weight: 500;
    color: #94A3B8;
    margin-top: 6px;
    letter-spacing: 0.02em;
}

/* Metric KPI Cards */
.kpi-card {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    transition: transform 0.2s ease, border-color 0.2s ease;
    min-height: 140px;
    position: relative;
    overflow: hidden;
}

.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.4);
    box-shadow: 0 8px 30px rgba(56, 189, 248, 0.15);
}

.kpi-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 8px;
}

.kpi-value {
    font-size: 32px;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.1;
    margin-bottom: 6px;
}

.kpi-subtext {
    font-size: 12px;
    color: #64748B;
    font-weight: 400;
}

/* Risk Pill Badges */
.badge-low {
    background: rgba(16, 185, 129, 0.15);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.badge-moderate {
    background: rgba(234, 179, 8, 0.15);
    color: #FACC15;
    border: 1px solid rgba(234, 179, 8, 0.3);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.badge-high {
    background: rgba(249, 115, 22, 0.15);
    color: #FB923C;
    border: 1px solid rgba(249, 115, 22, 0.3);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.badge-critical {
    background: rgba(239, 68, 68, 0.2);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.4);
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
    box-shadow: 0 0 10px rgba(239, 68, 68, 0.3);
}

/* Department Card */
.dept-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.85) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 16px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.3);
}

.dept-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    padding-bottom: 12px;
    margin-bottom: 16px;
}

.dept-title {
    font-size: 18px;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
}

/* Action Recommendation Alert Cards */
.alert-card {
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 14px;
    background: rgba(30, 41, 59, 0.8);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}

.alert-card.critical {
    border-left: 5px solid #EF4444;
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.12) 0%, rgba(30, 41, 59, 0.8) 100%);
}

.alert-card.high {
    border-left: 5px solid #F97316;
    background: linear-gradient(90deg, rgba(249, 115, 22, 0.12) 0%, rgba(30, 41, 59, 0.8) 100%);
}

.alert-card.moderate {
    border-left: 5px solid #EAB308;
    background: linear-gradient(90deg, rgba(234, 179, 8, 0.12) 0%, rgba(30, 41, 59, 0.8) 100%);
}

/* Simulator Comparison Box */
.sim-box {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.7) 100%);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 0 25px rgba(56, 189, 248, 0.12);
}

/* Hide default streamlit decorations */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
"""


def get_risk_badge_html(category: str, score: float = None) -> str:
    """Generates an HTML status badge for a given risk category."""
    cat_upper = category.upper()
    score_str = f" ({score:.1f})" if score is not None else ""
    if "CRITICAL" in cat_upper:
        return f'<span class="badge-critical">CRITICAL{score_str}</span>'
    elif "HIGH" in cat_upper:
        return f'<span class="badge-high">HIGH{score_str}</span>'
    elif "MODERATE" in cat_upper:
        return f'<span class="badge-moderate">MODERATE{score_str}</span>'
    else:
        return f'<span class="badge-low">LOW{score_str}</span>'

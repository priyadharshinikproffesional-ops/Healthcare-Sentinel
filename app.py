"""
Healthcare Sentinel - AI Hospital Operations Command Center
File: app.py

A modern, high-tech AI hospital operations command center providing
situational awareness, risk detection, demand forecasting, and resource optimization.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.data_loader import load_cleaned_data
from backend.features import engineer_features
from backend.prediction import DemandForecaster, OccupancyPredictor
from backend.anomaly_detection import HospitalAnomalyDetector
from backend.bed_alerts import check_bed_alert
from backend.risk_engine import OperationalRiskEngine
from backend.resource_optimizer import ResourceOptimizer
from backend.recommendations import RecommendationEngine, explain_flagged_department
from frontend.styles import CUSTOM_CSS, get_risk_badge_html
from frontend.charts import (
    plot_radar_risk,
    plot_demand_forecast,
    plot_department_timeline,
    plot_simulator_delta_chart,
)
from frontend.welcome import render_welcome_screen

# -------------------------------------------------------------
# PAGE CONFIGURATION & INJECT CUSTOM CSS
# -------------------------------------------------------------
st.set_page_config(
    page_title="Healthcare Sentinel | AI Hospital Command Center",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -------------------------------------------------------------
# WELCOME / LANDING SCREEN GATE
# -------------------------------------------------------------
if not st.session_state.get("entered", False):
    render_welcome_screen()
    st.stop()


# -------------------------------------------------------------
# DATA & MODEL CACHING
# -------------------------------------------------------------
@st.cache_data
def get_dataset():
    df = load_cleaned_data("data/cleaned_healthcare_data.csv")
    df_feat = engineer_features(df)
    df_risk = OperationalRiskEngine.evaluate_dataframe(df_feat)
    return df_risk


@st.cache_resource
def get_models():
    forecaster = DemandForecaster.load("models/demand_forecaster.joblib")
    occ_predictor = OccupancyPredictor.load("models/occupancy_predictor.joblib")
    anomaly_detector = joblib.load("models/anomaly_detector.joblib")
    return forecaster, occ_predictor, anomaly_detector


df_all = get_dataset()
forecaster, occ_predictor, anomaly_detector = get_models()

# Precompute anomaly flags
detected_df = anomaly_detector.detect(df_all)
df_all["is_anomaly"] = detected_df["is_anomaly"]
df_all["anomaly_score"] = detected_df["anomaly_score"]
df_all["contributing_factors"] = detected_df["contributing_factors"]


# -------------------------------------------------------------
# SIDEBAR CONTROLS & NAVIGATION
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div style="padding: 10px 0 20px 0;">
            <div style="font-size: 20px; font-weight: 800; color: #38BDF8; letter-spacing: -0.01em;">
                🛡️ HEALTHCARE SENTINEL
            </div>
            <div style="font-size: 11px; color: #94A3B8; font-weight: 500; text-transform: uppercase; letter-spacing: 0.08em;">
                AI Operations Command Engine
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<span class="badge-low">● SYSTEM ONLINE (52 WEEKS)</span>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Operating Week Selector
    st.markdown("### ⏱️ Operating Cycle")
    selected_week = st.slider(
        "Select Operating Week",
        min_value=1,
        max_value=52,
        value=10,  # Default to Week 10 (rich operational surge event)
        help="Select a week from the 52-week operating cycle to inspect hospital state.",
    )
    # Bed Capacity Alert - Demo Scenario
available_beds = 3
required_beds = 8

bed_alert_row = {
    "available_beds": available_beds,
    "required_beds": required_beds,
}

bed_alert = check_bed_alert(bed_alert_row)

if bed_alert["active"]:
    st.error(
        f"🚨 {bed_alert['title']}\n\n"
        f"Operating Week: {selected_week}\n\n"
        f"Available Beds: {bed_alert['available_beds']}\n\n"
        f"Required Beds: {bed_alert['required_beds']}\n\n"
        f"Bed Shortage: {bed_alert['shortage']}\n\n"
        f"Recommended Action: {bed_alert['action']}"
    )

    # Quick Jump Buttons
    col_q1, col_q2, col_q3 = st.columns(3)
    if col_q1.button("Wk 10 Surge"):
        selected_week = 10
    if col_q2.button("Wk 14 Peak"):
        selected_week = 14
    if col_q3.button("Wk 52 End"):
        selected_week = 52

    st.markdown("---")

    # Department Filter
    st.markdown("### 🏥 Clinical Service Focus")
    selected_service = st.selectbox(
        "Filter Department",
        options=["ALL DEPARTMENTS", "emergency", "ICU", "general_medicine", "surgery"],
        index=0,
    )

    st.markdown("---")

    # Navigation Menu
    st.markdown("### 🧭 Command Center Views")
    active_page = st.radio(
        "Navigation",
        [
            "1. Command Center",
            "2. Situational Awareness",
            "3. AI Risk Radar",
            "4. Demand Forecast",
            "5. Resource Optimization",
            "6. What-If Simulator",
            "7. AI Action Center",
            "8. Operational Timeline",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
        <div style="font-size: 11px; color: #64748B; line-height: 1.4;">
            <b>Operational Decision Support System</b><br>
            Aggregated Weekly Department Level<br>
            No individual patient PHI/telemetry.
        </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------------------
# FILTER CURRENT DATA
# -------------------------------------------------------------
week_df = df_all[df_all["week"] == selected_week].copy()
opt_plan = ResourceOptimizer.analyze_weekly_resources(week_df)
recommendations = RecommendationEngine.generate_recommendations(week_df, week_df, opt_plan)

# Compute Top Header Metrics
mean_risk = round(float(week_df["operational_risk_score"].mean()), 1)
total_admissions = int(week_df["patients_admitted"].sum())
total_occupancy = int(week_df["max_occupancy"].sum())
capacity_pct = round((total_occupancy / (14 * 4)) * 100, 1)
total_staffing_gap = int(week_df["is_surge_staffing_active"].sum())
flagged_depts = int((week_df["operational_risk_score"] >= 65.0).sum())


# -------------------------------------------------------------
# GLOBAL HEADER BANNER
# -------------------------------------------------------------
st.markdown(f"""
    <div class="sentinel-header">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
            <div>
                <h1 class="sentinel-title">HEALTHCARE SENTINEL</h1>
                <div style="font-size: 13px; font-weight: 700; color: #38BDF8; letter-spacing: 0.08em; text-transform: uppercase;">
                    AI Hospital Operations Command Center
                </div>
                <div class="sentinel-subtitle">
                    "See the pressure. Predict the risk. Prioritize the response."
                </div>
            </div>
            <div style="text-align: right; margin-top: 8px;">
                <div style="font-size: 11px; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em;">Current Operating Cycle</div>
                <div style="font-size: 24px; font-weight: 800; color: #F8FAFC;">WEEK {selected_week} of 52</div>
                <div>{get_risk_badge_html('CRITICAL' if mean_risk >= 75 else ('HIGH' if mean_risk >= 65 else 'MODERATE'), mean_risk)}</div>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)


# =============================================================
# PAGE 1 — COMMAND CENTER (EXECUTIVE OVERVIEW)
# =============================================================
if active_page == "1. Command Center":
    st.markdown("### 🌐 Executive Operational Pulse")

    # 5 Key KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Overall Hospital Risk</div>
                <div class="kpi-value" style="color: {'#EF4444' if mean_risk >= 70 else ('#F59E0B' if mean_risk >= 50 else '#10B981')};">{mean_risk}</div>
                <div class="kpi-subtext">Score out of 100 • {get_risk_badge_html('CRITICAL' if mean_risk>=75 else ('HIGH' if mean_risk>=65 else 'MODERATE'))}</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Current Admissions</div>
                <div class="kpi-value" style="color: #38BDF8;">{total_admissions}</div>
                <div class="kpi-subtext">Weekly Total • Baseline ~19 pts</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Capacity Pressure</div>
                <div class="kpi-value" style="color: {'#EF4444' if capacity_pct >= 85 else '#FBBF24'};">{capacity_pct}%</div>
                <div class="kpi-subtext">{total_occupancy} / 56 peak hospital beds</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Staffing Gap</div>
                <div class="kpi-value" style="color: {'#EF4444' if total_staffing_gap > 0 else '#10B981'};">{total_staffing_gap} Dept(s)</div>
                <div class="kpi-subtext">Requiring Tier 2 Surge Staff</div>
            </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Units in Alert</div>
                <div class="kpi-value" style="color: {'#EF4444' if flagged_depts >= 2 else '#34D399'};">{flagged_depts} / 4</div>
                <div class="kpi-subtext">Operating at High/Critical Risk</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Departmental High-Level Grid
    st.markdown("#### 🏥 Real-Time Department Status Snapshot")
    grid_cols = st.columns(4)

    for idx, row in week_df.reset_index().iterrows():
        dept_col = grid_cols[idx % 4]
        with dept_col:
            badge = get_risk_badge_html(row["risk_category"], row["operational_risk_score"])
            anom_indicator = "🚨 ANOMALY" if row["is_anomaly"] else "✅ NORMAL"
            anom_color = "#EF4444" if row["is_anomaly"] else "#10B981"

            st.markdown(f"""
                <div class="dept-card">
                    <div class="dept-header">
                        <span class="dept-title">{row['service'].upper()}</span>
                        {badge}
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 13px;">
                        <div><span style="color: #94A3B8;">Admitted:</span> <b>{row['patients_admitted']}</b></div>
                        <div><span style="color: #94A3B8;">Occupancy:</span> <b>{row['max_occupancy']}/14</b></div>
                        <div><span style="color: #94A3B8;">Avg Stay:</span> <b>{row['avg_stay']:.1f}d</b></div>
                        <div><span style="color: #94A3B8;">Staff:</span> <b>{row['staff_count']}</b> (T{int(row['recommended_staff'])})</div>
                    </div>
                    <div style="margin-top: 12px; font-size: 11px; padding: 4px 8px; border-radius: 6px; background: rgba(15,23,42,0.6); color: {anom_color}; font-weight: 600;">
                        {anom_indicator}
                    </div>
                </div>
            """, unsafe_allow_html=True)

    # Top Alert Preview Banner
    if recommendations:
        top_rec = recommendations[0]
        st.markdown(f"""
            <div class="alert-card critical" style="margin-top: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-weight: 700; color: #EF4444; font-size: 14px;">⚠️ PRIORITY OPERATIONAL DIRECTIVE — {top_rec['affected_department'].upper()}</span>
                    <span class="badge-critical">{top_rec['severity']}</span>
                </div>
                <div style="font-size: 13px; color: #E2E8F0; margin-top: 6px;"><b>Reason:</b> {top_rec['reason']}</div>
                <div style="font-size: 13px; color: #38BDF8; margin-top: 4px;"><b>Suggested Action:</b> {top_rec['suggested_action']}</div>
            </div>
        """, unsafe_allow_html=True)


# =============================================================
# PAGE 2 — HOSPITAL SITUATIONAL AWARENESS
# =============================================================
elif active_page == "2. Situational Awareness":
    st.markdown("### 🏥 Department Situational Awareness Grid")
    st.markdown("Operational status cards for all 4 clinical departments under current operating cycle.")

    view_df = week_df if selected_service == "ALL DEPARTMENTS" else week_df[week_df["service"] == selected_service]

    for _, row in view_df.iterrows():
        service_name = row["service"]
        risk_score = row["operational_risk_score"]
        risk_cat = row["risk_category"]
        is_anom = row["is_anomaly"]
        rec_staff = row["recommended_staff"]
        staffing_gap = int(row["is_surge_staffing_active"])

        with st.container():
            st.markdown(f"""
                <div class="dept-card" style="border-left: 6px solid {'#EF4444' if risk_cat=='CRITICAL' else ('#F97316' if risk_cat=='HIGH' else ('#EAB308' if risk_cat=='MODERATE' else '#10B981'))};">
                    <div class="dept-header">
                        <div>
                            <span class="dept-title" style="font-size: 22px;">{service_name.upper()}</span>
                            <span style="font-size: 13px; color: #94A3B8; margin-left: 12px;">Operating Week {selected_week}</span>
                        </div>
                        <div>
                            {get_risk_badge_html(risk_cat, risk_score)}
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Patients Admitted", f"{row['patients_admitted']} pts", f"{row['admission_trend']:+} pts WoW")
            m2.metric("Peak Occupancy", f"{row['max_occupancy']} / 14 beds", f"{row['occupancy_pressure']*100:.0f}% cap")
            m3.metric("Length of Stay", f"{row['avg_stay']:.1f} days")
            m4.metric("Satisfaction", f"{row['avg_satisfaction']:.1f}%")
            m5.metric("Baseline Staff", f"{row['staff_count']}", f"Tier {int(rec_staff)}")
            m6.metric("Staffing Gap", f"+{staffing_gap} Surge Tier" if staffing_gap > 0 else "Nominal", delta_color="inverse")

            # Contributing reasons & anomaly status
            with st.expander(f"🔍 Diagnostic Breakdown for {service_name.upper()}", expanded=(risk_cat in ["HIGH", "CRITICAL"])):
                r_col1, r_col2 = st.columns([2, 1])
                with r_col1:
                    st.markdown("**Key Operational Strain Drivers:**")
                    for reason in row["risk_reasons"]:
                        st.markdown(f"- {reason}")
                with r_col2:
                    st.markdown("**Operational Anomaly Status:**")
                    if is_anom:
                        st.error(f"🚨 Statistical Anomaly Detected (Score: {row['anomaly_score']:.2f})")
                        for factor in row["contributing_factors"]:
                            st.caption(f"• {factor}")
                    else:
                        st.success("✅ Nominal Operational Distribution")

            st.markdown("<br>", unsafe_allow_html=True)


# =============================================================
# PAGE 3 — AI RISK RADAR & EXPLANATION
# =============================================================
elif active_page == "3. AI Risk Radar":
    st.markdown("### 🎯 Multi-Vector AI Operational Risk Radar")
    st.markdown("Deconstructs hospital operational pressure into 5 distinct vectors with feature-level diagnostic attribution.")

    col_select, col_empty = st.columns([1, 2])
    with col_select:
        radar_service = st.selectbox(
            "Select Department to Inspect",
            options=["emergency", "ICU", "general_medicine", "surgery"],
            index=0 if selected_service in ["ALL DEPARTMENTS", "emergency"] else ["emergency", "ICU", "general_medicine", "surgery"].index(selected_service),
        )

    radar_row = week_df[week_df["service"] == radar_service].iloc[0]
    explanation = explain_flagged_department(radar_service, selected_week, df_all)

    radar_col, explain_col = st.columns([1.1, 1.2])

    with radar_col:
        st.markdown(f"#### 📊 Operational Pressure Vectors: {radar_service.upper()}")
        fig_radar = plot_radar_risk(radar_service, explanation["score_breakdown"])
        st.plotly_chart(fig_radar, use_container_width=True)

    with explain_col:
        st.markdown(f"#### 🧠 WHY IS {radar_service.upper()} FLAGGED?")
        st.markdown(f"""
            <div class="alert-card {explanation['risk_category'].lower()}">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-weight: 700; font-size: 15px; color: #F8FAFC;">
                        Classification: {explanation['risk_category']}
                    </span>
                    <span style="font-size: 18px; font-weight: 800; color: #38BDF8;">
                        Score: {explanation['operational_risk_score']}/100
                    </span>
                </div>
                <div style="font-size: 13px; line-height: 1.5; color: #E2E8F0;">
                    {explanation['summary_narrative']}
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("**Evidence-Based Factor Attribution:**")
        for driver in explanation["key_drivers"]:
            st.markdown(f"- 🔸 **{driver}**")

        with st.expander("Detailed Quantitative Feature Breakdown"):
            st.json(explanation["actual_metrics"])


# =============================================================
# PAGE 4 — DEMAND FORECAST
# =============================================================
elif active_page == "4. Demand Forecast":
    st.markdown("### 📈 Projected Operational Demand (1-Week Ahead)")
    st.markdown("Uses autoregressive Ridge Regression on historical lags to anticipate next week's patient admissions.")

    forecast_service = st.selectbox(
        "Select Department for Forecast",
        options=["emergency", "ICU", "general_medicine", "surgery"],
        index=0 if selected_service in ["ALL DEPARTMENTS", "emergency"] else ["emergency", "ICU", "general_medicine", "surgery"].index(selected_service),
    )

    # Generate forecast for the next week
    forecast_df = forecaster.predict_next_week(week_df)
    target_forecast_row = forecast_df[forecast_df["service"] == forecast_service].iloc[0]
    f_val = float(target_forecast_row["forecasted_next_admitted"])
    p_tier = float(target_forecast_row["projected_staffing_tier"])

    fig_forecast = plot_demand_forecast(df_all, forecast_service, selected_week, f_val)
    st.plotly_chart(fig_forecast, use_container_width=True)

    fc_col1, fc_col2, fc_col3, fc_col4 = st.columns(4)
    fc_col1.metric("Current Admissions", f"{target_forecast_row['current_admitted']} pts")
    fc_col2.metric("Projected Next Week Demand", f"{f_val:.1f} pts", f"{f_val - target_forecast_row['current_admitted']:+.1f} pts")
    fc_col3.metric("Projected Staffing Tier", f"Tier {int(p_tier)}.0", "Surge Required" if p_tier >= 2.0 else "Nominal Tier")
    fc_col4.metric("Forecast Model MAE", "1.77 pts", "Held-out Test Evaluated")

    st.info("""
        ℹ️ **Operational Note**: Demand projections operate at the weekly aggregated department level.
        When projected admissions cross **≥ 6 patients**, the department enters Tier 2 surge staffing requirements.
    """)


# =============================================================
# PAGE 5 — RESOURCE OPTIMIZATION
# =============================================================
elif active_page == "5. Resource Optimization":
    st.markdown("### ⚖️ Resource Optimization & Constrained Staff Balancing")
    st.markdown("Identifies departmental staffing gaps and generates safe inter-departmental float allocations.")

    st.markdown("#### 📋 Current Departmental Staffing Matrix")

    opt_records = opt_plan["department_status"]
    opt_table_data = []
    for d in opt_records:
        opt_table_data.append({
            "Department": d["service"].upper(),
            "Baseline Staff": d["staff_count"],
            "Recommended Tier": f"Tier {int(d['recommended_staff_tier'])}",
            "Staffing Deficit": "🚨 +1 Surge Shift" if d["staffing_gap"] > 0 else "✅ None",
            "Occupancy Pressure": f"{d['max_occupancy']}/14 ({d['occupancy_rate']*100:.0f}%)",
            "Relative Pressure": f"{d['relative_pressure']}%",
        })

    st.dataframe(pd.DataFrame(opt_table_data), use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 🎯 AI Allocation Directives")

    if opt_plan["allocation_plan"]:
        for alloc in opt_plan["allocation_plan"]:
            if alloc["action"] == "INTER_DEPARTMENTAL_FLOAT":
                st.markdown(f"""
                    <div class="alert-card high">
                        <div style="font-weight: 700; color: #FB923C; font-size: 14px;">
                            🔄 INTER-DEPARTMENTAL STAFF FLOAT DIRECTIVE
                        </div>
                        <div style="font-size: 13px; color: #F8FAFC; margin-top: 6px;">
                            <b>Action:</b> Deploy <b>{alloc['units']} float staff member</b> from 
                            <b>{alloc['from_department'].upper()}</b> to <b>{alloc['to_department'].upper()}</b>.
                        </div>
                        <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">
                            <b>Clinical Rationale:</b> {alloc['justification']}
                        </div>
                        <div style="font-size: 12px; color: #38BDF8; margin-top: 6px;">
                            <b>Post-Float Headcounts:</b> {alloc['from_department']}: {alloc['donor_post_float_staff']} | {alloc['to_department']}: {alloc['recipient_post_float_staff']}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="alert-card critical">
                        <div style="font-weight: 700; color: #F87171; font-size: 14px;">
                            🚨 EXTERNAL RESERVE ACTIVATION DIRECTIVE
                        </div>
                        <div style="font-size: 13px; color: #F8FAFC; margin-top: 6px;">
                            <b>Action:</b> Activate <b>1 on-call reserve shift</b> for <b>{alloc['to_department'].upper()}</b>.
                        </div>
                        <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">
                            <b>Clinical Rationale:</b> {alloc['justification']}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.success("✅ All departments operating under nominal staffing tiers. No float reallocations required.")


# =============================================================
# PAGE 6 — WHAT-IF RESOURCE SIMULATOR (THE WOW FEATURE)
# =============================================================
elif active_page == "6. What-If Simulator":
    st.markdown("### 🔮 Interactive What-If Resource Simulator")
    st.markdown("Simulate the operational impact of dynamic staff reinforcements on hospital risk before committing resources.")

    st.markdown("""
        <div style="background: rgba(30, 41, 59, 0.6); padding: 14px 20px; border-radius: 10px; margin-bottom: 20px; font-size: 13px; color: #CBD5E1;">
            <b>Decision Support Simulator:</b> Adjust additional staff allocations per department. The simulator dynamically recalculates
            staffing gaps, caregiver workload ratios, and simulated operational risk scores across the hospital.
        </div>
    """, unsafe_allow_html=True)

    sim_col1, sim_col2 = st.columns([1, 1.2])

    with sim_col1:
        st.markdown("#### 🎛️ Adjust Reinforcement Shifts")
        add_emg = st.slider("Emergency Additional Staff", min_value=0, max_value=3, value=1 if week_df[week_df['service']=='emergency']['is_surge_staffing_active'].values[0] else 0)
        add_icu = st.slider("ICU Additional Staff", min_value=0, max_value=3, value=1 if week_df[week_df['service']=='ICU']['is_surge_staffing_active'].values[0] else 0)
        add_med = st.slider("General Medicine Additional Staff", min_value=0, max_value=3, value=0)
        add_srg = st.slider("Surgery Additional Staff", min_value=0, max_value=3, value=1 if week_df[week_df['service']=='surgery']['is_surge_staffing_active'].values[0] else 0)

        added_map = {
            "emergency": add_emg,
            "ICU": add_icu,
            "general_medicine": add_med,
            "surgery": add_srg,
        }

    # Recalculate simulated scores
    current_scores = {}
    simulated_scores = {}

    for _, row in week_df.iterrows():
        s = row["service"]
        c_score = row["operational_risk_score"]
        current_scores[s] = c_score

        # Simulate risk reduction:
        # Additional staff neutralizes the 20-point surge tier penalty if allocated
        added = added_map.get(s, 0)
        reduction = 0.0
        if row["recommended_staff"] >= 2.0 and added >= 1:
            reduction += 20.0  # staffing gap neutralized
        # Additional staff reduces workload ratio
        reduction += min(6.0, added * 3.0)

        sim_score = max(20.0, round(c_score - reduction, 1))
        simulated_scores[s] = sim_score

    curr_avg = round(np.mean(list(current_scores.values())), 1)
    sim_avg = round(np.mean(list(simulated_scores.values())), 1)
    risk_delta = round(curr_avg - sim_avg, 1)

    with sim_col2:
        st.markdown("#### ⚡ Dynamic Risk Impact Comparison")
        st.markdown(f"""
            <div class="sim-box">
                <div style="font-size: 13px; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.08em;">Hospital Mean Operational Risk</div>
                <div style="display: flex; justify-content: center; align-items: center; gap: 24px; margin-top: 12px;">
                    <div>
                        <div style="font-size: 14px; color: #EF4444; font-weight: 600;">Current Risk</div>
                        <div style="font-size: 40px; font-weight: 800; color: #F87171;">{curr_avg}</div>
                    </div>
                    <div style="font-size: 32px; color: #38BDF8;">➔</div>
                    <div>
                        <div style="font-size: 14px; color: #10B981; font-weight: 600;">Simulated Risk</div>
                        <div style="font-size: 40px; font-weight: 800; color: #34D399;">{sim_avg}</div>
                    </div>
                </div>
                <div style="margin-top: 14px; font-size: 14px; font-weight: 700; color: #38BDF8;">
                    📉 Net Risk Reduction: -{risk_delta} points ({risk_delta/curr_avg*100:.1f}%)
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    fig_sim = plot_simulator_delta_chart(current_scores, simulated_scores)
    st.plotly_chart(fig_sim, use_container_width=True)


# =============================================================
# PAGE 7 — AI ACTION CENTER
# =============================================================
elif active_page == "7. AI Action Center":
    st.markdown("### 🚨 SENTINEL AI — PRIORITY ACTIONS")
    st.markdown("Automated clinical operations directives prioritized by urgency and operational impact.")

    if recommendations:
        for idx, rec in enumerate(recommendations):
            sev = rec["severity"].lower()
            st.markdown(f"""
                <div class="alert-card {sev}">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-size: 16px; font-weight: 800; color: #F8FAFC;">
                            ACTION #{idx+1}: {rec['category'].replace('_', ' ')}
                        </span>
                        <span class="badge-{sev}">{rec['severity']}</span>
                    </div>
                    <div style="margin-top: 8px; font-size: 14px; color: #E2E8F0;">
                        <b>Department:</b> <span style="color: #38BDF8;">{rec['affected_department'].upper()}</span>
                    </div>
                    <div style="font-size: 13px; color: #CBD5E1; margin-top: 4px;">
                        <b>Detected Issue:</b> {rec['reason']}
                    </div>
                    <div style="font-size: 13px; color: #FACC15; margin-top: 6px;">
                        <b>Recommended Action:</b> {rec['suggested_action']}
                    </div>
                    <div style="font-size: 12px; color: #94A3B8; margin-top: 8px; background: rgba(15,23,42,0.5); padding: 8px; border-radius: 6px;">
                        <b>Supporting Quantitative Data:</b> {rec['supporting_data']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.success("✅ Zero active operational crises for this operating week. All services within normal parameters.")


# =============================================================
# PAGE 8 — OPERATIONAL TIMELINE
# =============================================================
elif active_page == "8. Operational Timeline":
    st.markdown("### ⏱️ Operational Timeline & Historical Incident Feed")
    st.markdown("Chronological heatmap of operational bed pressure and anomalous events across the 52-week operating cycle.")

    fig_timeline = plot_department_timeline(df_all)
    st.plotly_chart(fig_timeline, use_container_width=True)

    st.markdown("#### 🚨 Historical Anomaly Incidents Log (Top 10 High-Pressure Events)")
    anom_summary = anomaly_detector.get_anomalies_summary(detected_df)
    anom_table_data = []
    for a in anom_summary[:10]:
        anom_table_data.append({
            "Week": a["week"],
            "Department": a["affected_department"].upper(),
            "Anomaly Score": a["anomaly_score"],
            "Admissions": a["patients_admitted"],
            "Peak Beds": f"{a['max_occupancy']}/14",
            "Stay (Days)": a["avg_stay"],
            "Satisfaction": f"{a['avg_satisfaction']:.1f}%",
            "Key Contributing Factors": ", ".join(a["contributing_factors"]),
        })

    st.dataframe(pd.DataFrame(anom_table_data), use_container_width=True, hide_index=True)

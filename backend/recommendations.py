"""
Healthcare Sentinel - Recommendation Engine & AI Explanations
Module: backend/recommendations.py

Generates prioritized operational recommendations and provides feature-grounded
diagnostic explanations for why specific departments are flagged.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
from backend.features import engineer_features
from backend.risk_engine import OperationalRiskEngine


class RecommendationEngine:
    """
    Synthesizes forecasting, anomaly detection, risk evaluation, and resource
    optimization outputs into concrete, actionable operational directives.
    """

    @staticmethod
    def generate_recommendations(
        week_df: pd.DataFrame,
        risk_results: Optional[pd.DataFrame] = None,
        optimization_plan: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generates actionable, prioritized operational directives for hospital administration.

        Parameters:
            week_df (pd.DataFrame): Department records for the current operating week.
            risk_results (pd.DataFrame, optional): Evaluated risk scores.
            optimization_plan (dict, optional): Resource optimizer float plan.

        Returns:
            List of structured recommendation cards.
        """
        recommendations = []
        target_week = int(week_df["week"].iloc[0])

        # 1. Staffing Reallocations from Optimizer Plan
        if optimization_plan and "allocation_plan" in optimization_plan:
            for item in optimization_plan["allocation_plan"]:
                if item["action"] == "INTER_DEPARTMENTAL_FLOAT":
                    recommendations.append({
                        "recommendation_id": f"REC-STF-{target_week}-{item['to_department']}",
                        "affected_department": item["to_department"],
                        "affected_week": target_week,
                        "category": "STAFFING_REALLOCATION",
                        "severity": "HIGH",
                        "reason": (
                            f"{item['to_department']} requires Tier 2 surge staffing due to high admission load. "
                            f"{item['from_department']} has safe capacity buffer."
                        ),
                        "supporting_data": {
                            "recipient_unit": item["to_department"],
                            "donor_unit": item["from_department"],
                            "units_to_float": item["units"],
                            "donor_post_staff": item["donor_post_float_staff"],
                            "recipient_post_staff": item["recipient_post_float_staff"],
                        },
                        "suggested_action": (
                            f"Deploy 1 float caregiver from {item['from_department']} to {item['to_department']} "
                            f"to cover high-demand shift requirements."
                        ),
                    })
                elif item["action"] == "ACTIVATE_ON_CALL_RESERVE":
                    recommendations.append({
                        "recommendation_id": f"REC-STF-RES-{target_week}-{item['to_department']}",
                        "affected_department": item["to_department"],
                        "affected_week": target_week,
                        "category": "STAFFING_ESCALATION",
                        "severity": "CRITICAL",
                        "reason": f"Hospital-wide staffing buffer exhausted; {item['to_department']} in surge tier.",
                        "supporting_data": {
                            "unit": item["to_department"],
                            "action_type": "ON_CALL_ACTIVATION",
                        },
                        "suggested_action": f"Activate 1 on-call reserve shift for {item['to_department']}.",
                    })

        # 2. Capacity & Bed Bottleneck Warnings
        for _, row in week_df.iterrows():
            service = str(row["service"])
            occ = int(row["max_occupancy"])
            stay = float(row["avg_stay"])
            adm = int(row["patients_admitted"])
            sat = float(row["avg_satisfaction"])

            # Bed Saturation Intervention
            if occ >= 14:
                recommendations.append({
                    "recommendation_id": f"REC-CAP-{target_week}-{service}",
                    "affected_department": service,
                    "affected_week": target_week,
                    "category": "CAPACITY_INTERVENTION",
                    "severity": "CRITICAL",
                    "reason": f"{service} has reached 100% capacity ceiling (14/14 occupied beds).",
                    "supporting_data": {
                        "peak_occupancy": occ,
                        "capacity_ceiling": 14,
                        "average_stay_days": round(stay, 2),
                    },
                    "suggested_action": (
                        f"Institute immediate discharge expediting rounds in {service}; review elective surgical "
                        f"admissions and evaluate temporary diversion to step-down beds."
                    ),
                })
            elif occ >= 13:
                recommendations.append({
                    "recommendation_id": f"REC-CAP-WARN-{target_week}-{service}",
                    "affected_department": service,
                    "affected_week": target_week,
                    "category": "CAPACITY_ALERT",
                    "severity": "HIGH",
                    "reason": f"{service} is operating near maximum capacity ({occ}/14 beds).",
                    "supporting_data": {
                        "peak_occupancy": occ,
                        "capacity_ceiling": 14,
                    },
                    "suggested_action": f"Alert bed management coordinator to hold 2 emergency reserve beds in {service}.",
                })

            # Prolonged Stay / Throughput Intervention
            if stay >= 11.0:
                recommendations.append({
                    "recommendation_id": f"REC-THRU-{target_week}-{service}",
                    "affected_department": service,
                    "affected_week": target_week,
                    "category": "THROUGHPUT_OPTIMIZATION",
                    "severity": "MODERATE",
                    "reason": f"Prolonged length of stay ({stay:.1f} days) is tying up department beds.",
                    "supporting_data": {
                        "average_stay": round(stay, 2),
                        "patients_admitted": adm,
                    },
                    "suggested_action": (
                        f"Initiate multidisciplinary discharge planning huddles in {service} to identify transfer "
                        f"and discharge readiness barriers."
                    ),
                })

            # Patient Experience & Satisfaction Recovery
            if sat <= 70.0:
                recommendations.append({
                    "recommendation_id": f"REC-SAT-{target_week}-{service}",
                    "affected_department": service,
                    "affected_week": target_week,
                    "category": "QUALITY_ASSURANCE",
                    "severity": "MODERATE",
                    "reason": f"Patient satisfaction score has dropped to {sat:.1f}% under operational load.",
                    "supporting_data": {
                        "satisfaction_score": round(sat, 2),
                        "workload_admissions": adm,
                    },
                    "suggested_action": (
                        f"Dispatch patient experience coordinator to {service} to address operational friction "
                        f"and support nursing leadership."
                    ),
                })

        return recommendations


def explain_flagged_department(
    service: str,
    week: int,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Answers: 'Why is this department currently flagged?'
    Provides a precise, quantitative diagnosis referencing actual calculated metrics.
    """
    match = df[(df["service"] == service) & (df["week"] == week)]
    if match.empty:
        return {
            "error": f"No operational records found for service '{service}' at week {week}."
        }

    row = match.iloc[0]
    risk_score, category, reasons, components = OperationalRiskEngine.calculate_score(row)

    # Compute baseline comparison
    service_history = df[df["service"] == service]
    mean_adm = service_history["patients_admitted"].mean()
    mean_stay = service_history["avg_stay"].mean()
    mean_sat = service_history["avg_satisfaction"].mean()

    adm_pct_diff = round(((row["patients_admitted"] - mean_adm) / mean_adm) * 100, 1)
    stay_diff_days = round(row["avg_stay"] - mean_stay, 2)
    sat_diff_pts = round(row["avg_satisfaction"] - mean_sat, 1)

    narrative = (
        f"{service.upper()} is classified as [{category}] risk with an Operational Pressure Score "
        f"of {risk_score}/100 in Week {week}. "
    )

    findings = []
    if row["max_occupancy"] >= 14:
        findings.append(f"Bed capacity is at 100% saturation (14/14 occupied beds).")
    elif row["max_occupancy"] >= 12:
        findings.append(f"Bed capacity is under acute pressure ({int(row['max_occupancy'])}/14 occupied beds).")

    if row["recommended_staff"] >= 2.0:
        findings.append(f"Patient volume ({int(row['patients_admitted'])}) triggered mandatory Tier 2 surge staffing.")

    if adm_pct_diff > 15:
        findings.append(f"Admissions are {adm_pct_diff:+}% above the departmental historical norm ({mean_adm:.1f}).")

    if stay_diff_days > 1.5:
        findings.append(f"Average length of stay ({row['avg_stay']:.1f} days) is {stay_diff_days:+} days above normal.")

    if sat_diff_pts < -5.0:
        findings.append(f"Patient satisfaction ({row['avg_satisfaction']:.1f}%) is {sat_diff_pts} points below baseline.")

    explanation = {
        "service": service,
        "week": week,
        "risk_category": category,
        "operational_risk_score": risk_score,
        "summary_narrative": narrative + " ".join(findings),
        "key_drivers": findings if findings else ["All metrics within normal operational thresholds."],
        "actual_metrics": {
            "patients_admitted": int(row["patients_admitted"]),
            "historical_mean_admissions": round(mean_adm, 2),
            "max_occupancy": int(row["max_occupancy"]),
            "capacity_ceiling": 14,
            "avg_stay": round(float(row["avg_stay"]), 2),
            "historical_mean_stay": round(mean_stay, 2),
            "staff_count": int(row["staff_count"]),
            "recommended_staff_tier": float(row["recommended_staff"]),
            "avg_satisfaction": round(float(row["avg_satisfaction"]), 2),
        },
        "score_breakdown": components,
    }

    return explanation

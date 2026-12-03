"""
Healthcare Sentinel - Operational Risk Engine
Module: backend/risk_engine.py

Calculates an explainable 0-100 operational risk score categorized into
LOW, MODERATE, HIGH, and CRITICAL with factor-level attribution.
"""

from typing import Dict, Any, List, Tuple
import pandas as pd


class OperationalRiskEngine:
    """
    Transparent risk scoring engine combining bed saturation, admission volume,
    staffing tier escalation, throughput delay, and care satisfaction friction.
    """

    # Maximum points per component (Sums to 100.0)
    WEIGHT_OCCUPANCY: float = 35.0
    WEIGHT_ADMISSIONS: float = 25.0
    WEIGHT_STAFFING: float = 20.0
    WEIGHT_STAY: float = 10.0
    WEIGHT_SATISFACTION: float = 10.0

    @classmethod
    def calculate_score(cls, row: pd.Series) -> Tuple[float, str, List[str], Dict[str, float]]:
        """
        Calculates operational risk score (0-100), risk tier, and explanations.

        Parameters:
            row (pd.Series): Single operational record.

        Returns:
            Tuple of:
                - risk_score (float, 0-100)
                - risk_category (str: LOW, MODERATE, HIGH, CRITICAL)
                - contributing_reasons (List[str])
                - component_scores (Dict[str, float])
        """
        reasons: List[str] = []
        components: Dict[str, float] = {}

        # 1. Bed Occupancy Pressure (0 - 35 pts)
        occ = float(row["max_occupancy"])
        occ_ratio = min(1.0, max(0.0, occ / 14.0))
        pts_occ = round(occ_ratio * cls.WEIGHT_OCCUPANCY, 2)
        components["occupancy_pts"] = pts_occ
        if occ >= 14:
            reasons.append(f"Bed Ceiling Saturation: unit at peak capacity of 14/14 beds (+{pts_occ} pts)")
        elif occ >= 12:
            reasons.append(f"High Bed Utilization: {int(occ)}/14 occupied beds (+{pts_occ} pts)")

        # 2. Patient Demand Volume (0 - 25 pts)
        adm = float(row["patients_admitted"])
        adm_ratio = min(1.0, max(0.0, adm / 10.0))
        pts_adm = round(adm_ratio * cls.WEIGHT_ADMISSIONS, 2)
        components["admissions_pts"] = pts_adm
        if adm >= 8:
            reasons.append(f"Acute Inflow Surge: {int(adm)} admissions this week (+{pts_adm} pts)")
        elif adm >= 6:
            reasons.append(f"Elevated Inflow Demand: {int(adm)} admissions (+{pts_adm} pts)")

        # 3. Staffing Tier Escalation (0 - 20 pts)
        rec_staff = float(row["recommended_staff"])
        gap = max(0.0, rec_staff - 1.0)
        pts_staff = round(gap * cls.WEIGHT_STAFFING, 2)
        components["staffing_pts"] = pts_staff
        if rec_staff >= 2.0:
            reasons.append(f"Staffing Tier Escalation: surge tier 2.0 required for safe care (+{pts_staff} pts)")

        # 4. Length-of-Stay Throughput Delay (0 - 10 pts)
        stay = float(row["avg_stay"])
        stay_ratio = min(1.0, max(0.0, stay / 14.0))
        pts_stay = round(stay_ratio * cls.WEIGHT_STAY, 2)
        components["stay_pts"] = pts_stay
        if stay >= 10.0:
            reasons.append(f"Throughput Delay: prolonged average stay of {stay:.1f} days (+{pts_stay} pts)")

        # 5. Satisfaction Strain / Care Friction (0 - 10 pts)
        sat = float(row["avg_satisfaction"])
        # Friction increases as satisfaction drops below 100 towards 60
        sat_friction = min(1.0, max(0.0, (100.0 - sat) / 40.0))
        pts_sat = round(sat_friction * cls.WEIGHT_SATISFACTION, 2)
        components["satisfaction_pts"] = pts_sat
        if sat <= 72.0:
            reasons.append(f"Patient Care Strain: satisfaction index at {sat:.1f}% (+{pts_sat} pts)")

        # Total Risk Score
        total_score = round(sum(components.values()), 1)

        # Categorize Tier
        if total_score >= 80.0:
            category = "CRITICAL"
        elif total_score >= 65.0:
            category = "HIGH"
        elif total_score >= 40.0:
            category = "MODERATE"
        else:
            category = "LOW"

        if not reasons:
            reasons.append(f"Nominal operating parameters across all indicators (Score: {total_score})")

        return total_score, category, reasons, components

    @classmethod
    def evaluate_dataframe(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Applies risk engine to an entire operational dataset."""
        df_out = df.copy()

        scores = []
        categories = []
        reasons_list = []

        for _, row in df_out.iterrows():
            score, cat, reasons, _ = cls.calculate_score(row)
            scores.append(score)
            categories.append(cat)
            reasons_list.append(reasons)

        df_out["operational_risk_score"] = scores
        df_out["risk_category"] = categories
        df_out["risk_reasons"] = reasons_list
        return df_out

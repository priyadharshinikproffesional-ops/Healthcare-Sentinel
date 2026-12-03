"""
Healthcare Sentinel - Resource Optimizer
Module: backend/resource_optimizer.py

Calculates departmental staffing deficits, relative resource strain,
and performs constrained staff-float reallocations across hospital units.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np


class ResourceOptimizer:
    """
    Constrained resource optimizer that identifies staffing gaps and computes
    safe inter-departmental staff-float transfers for any given operating week.
    """

    @staticmethod
    def analyze_weekly_resources(week_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyzes resource pressure across all departments for a single operating week.

        Parameters:
            week_df (pd.DataFrame): Records for all 4 services in a specific week.

        Returns:
            Dict containing staffing gaps, relative pressure rankings, and allocations.
        """
        if len(week_df) == 0:
            return {"error": "Empty dataset provided for weekly analysis."}

        target_week = int(week_df["week"].iloc[0])
        department_status = []
        deficit_departments = []
        surplus_departments = []

        total_baseline_staff = int(week_df["staff_count"].sum())
        total_admitted = int(week_df["patients_admitted"].sum())

        for _, row in week_df.iterrows():
            service = str(row["service"])
            admissions = int(row["patients_admitted"])
            occupancy = int(row["max_occupancy"])
            staff_count = int(row["staff_count"])
            rec_staff = float(row["recommended_staff"])

            # Staffing gap: surge tier difference (0 if nominal, 1 if tier 2)
            surge_gap = 1 if rec_staff >= 2.0 else 0

            # Workload intensity
            patient_per_staff = round(admissions / staff_count, 3)
            occ_rate = round(occupancy / 14.0, 3)

            # Relative resource pressure score (0 - 100)
            pressure = round(
                (0.50 * occ_rate + 0.30 * (admissions / 10.0) + 0.20 * surge_gap) * 100,
                1,
            )

            status = {
                "service": service,
                "staff_count": staff_count,
                "recommended_staff_tier": rec_staff,
                "staffing_gap": surge_gap,
                "patients_admitted": admissions,
                "max_occupancy": occupancy,
                "occupancy_rate": occ_rate,
                "patient_per_staff": patient_per_staff,
                "relative_pressure": pressure,
            }
            department_status.append(status)

            if surge_gap > 0:
                deficit_departments.append(status)
            elif occ_rate <= 0.70 and admissions <= 4:
                # Department has capacity buffer to act as float donor
                surplus_departments.append(status)

        # Sort departments by relative operational pressure (highest first)
        department_status.sort(key=lambda x: x["relative_pressure"], reverse=True)

        # Constrained staff allocation / float optimization
        # Goal: Reassign available float units from low-pressure to high-pressure units
        allocations = []
        available_donors = list(surplus_departments)

        for deficit_unit in deficit_departments:
            target_service = deficit_unit["service"]
            if available_donors:
                # Pick donor with the lowest relative pressure
                available_donors.sort(key=lambda x: x["relative_pressure"])
                donor = available_donors.pop(0)
                allocations.append({
                    "action": "INTER_DEPARTMENTAL_FLOAT",
                    "from_department": donor["service"],
                    "to_department": target_service,
                    "units": 1,
                    "donor_baseline_staff": donor["staff_count"],
                    "donor_post_float_staff": donor["staff_count"] - 1,
                    "recipient_baseline_staff": deficit_unit["staff_count"],
                    "recipient_post_float_staff": deficit_unit["staff_count"] + 1,
                    "justification": (
                        f"Float 1 staff from {donor['service']} (low pressure: {donor['relative_pressure']}%, "
                        f"occupancy: {donor['max_occupancy']}/14) to reinforce {target_service} "
                        f"(elevated pressure: {deficit_unit['relative_pressure']}%, tier 2 surge)."
                    ),
                })
            else:
                allocations.append({
                    "action": "ACTIVATE_ON_CALL_RESERVE",
                    "from_department": "ON_CALL_RESERVE_POOL",
                    "to_department": target_service,
                    "units": 1,
                    "justification": (
                        f"No internal department has surplus buffer. Activate 1 on-call reserve shift "
                        f"for {target_service} to satisfy tier 2 staffing requirements."
                    ),
                })

        return {
            "week": target_week,
            "total_baseline_staff": total_baseline_staff,
            "total_patients_admitted": total_admitted,
            "department_status": department_status,
            "deficit_count": len(deficit_departments),
            "deficit_departments": [d["service"] for d in deficit_departments],
            "surplus_departments": [d["service"] for d in surplus_departments],
            "allocation_plan": allocations,
        }

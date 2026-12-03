"""
Healthcare Sentinel - Feature Engineering
Module: backend/features.py

Extracts grounded, operational hospital metrics and service-level trends
from weekly department summaries without inventing unsupported proxy variables.
"""

from typing import List
import numpy as np
import pandas as pd

# The empirical peak bed capacity ceiling observed across all departments
BED_CAPACITY_CEILING: float = 14.0


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes grounded operational indicators for hospital situational awareness,
    risk evaluation, and resource planning.

    Parameters:
        df (pd.DataFrame): Validated dataframe containing the 8 canonical columns.

    Returns:
        pd.DataFrame: Feature-enriched dataframe sorted by week and service.
    """
    df_feat = df.copy().sort_values(by=["service", "week"]).reset_index(drop=True)

    # 1. Staffing Gap & Surge Indicators
    # recommended_staff is 1.0 (nominal) or 2.0 (surge tier).
    # staffing_gap = 0.0 when nominal, 1.0 when department demands an elevated staffing tier.
    df_feat["staffing_gap"] = (df_feat["recommended_staff"] - 1.0).clip(lower=0.0)
    df_feat["is_surge_staffing_active"] = (df_feat["recommended_staff"] >= 2.0).astype(int)

    # 2. Occupancy Pressure Indicators
    # Peak occupancy relative to departmental capacity ceiling (14 beds)
    df_feat["occupancy_pressure"] = (df_feat["max_occupancy"] / BED_CAPACITY_CEILING).clip(0.0, 1.0)
    df_feat["is_near_capacity"] = (df_feat["max_occupancy"] >= 13).astype(int)
    df_feat["is_at_capacity_ceiling"] = (df_feat["max_occupancy"] >= 14).astype(int)

    # 3. Admission Pressure Indicators
    # Admissions normalized by department-level historical mean
    service_mean_adm = df_feat.groupby("service")["patients_admitted"].transform("mean")
    df_feat["admission_pressure"] = df_feat["patients_admitted"] / service_mean_adm
    df_feat["is_high_volume"] = (df_feat["patients_admitted"] >= 6).astype(int)

    # 4. Staff Utilization Indicators
    # Workload ratios based on assigned baseline staff count
    df_feat["patient_to_staff_ratio"] = df_feat["patients_admitted"] / df_feat["staff_count"]
    df_feat["bed_to_staff_ratio"] = df_feat["max_occupancy"] / df_feat["staff_count"]

    # 5. Service-Level Trends & Temporal Lags (computed within each service line)
    df_feat["patients_admitted_lag1"] = (
        df_feat.groupby("service")["patients_admitted"].shift(1)
    )
    df_feat["patients_admitted_lag2"] = (
        df_feat.groupby("service")["patients_admitted"].shift(2)
    )
    df_feat["max_occupancy_lag1"] = (
        df_feat.groupby("service")["max_occupancy"].shift(1)
    )

    # Rolling 3-week statistics
    df_feat["rolling_mean_adm_3w"] = (
        df_feat.groupby("service")["patients_admitted"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
    )
    df_feat["rolling_mean_occ_3w"] = (
        df_feat.groupby("service")["max_occupancy"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
    )

    # Fill initial boundary lags with first available observation, then current value fallback
    df_feat["patients_admitted_lag1"] = (
        df_feat["patients_admitted_lag1"].bfill().fillna(df_feat["patients_admitted"])
    )
    df_feat["patients_admitted_lag2"] = (
        df_feat["patients_admitted_lag2"].bfill().fillna(df_feat["patients_admitted"])
    )
    df_feat["max_occupancy_lag1"] = (
        df_feat["max_occupancy_lag1"].bfill().fillna(df_feat["max_occupancy"])
    )
    df_feat["rolling_mean_adm_3w"] = (
        df_feat["rolling_mean_adm_3w"].bfill().fillna(df_feat["patients_admitted"])
    )
    df_feat["rolling_mean_occ_3w"] = (
        df_feat["rolling_mean_occ_3w"].bfill().fillna(df_feat["max_occupancy"])
    )

    # Short-term demand trend: week-over-week admission change
    df_feat["admission_trend"] = df_feat["patients_admitted"] - df_feat["patients_admitted_lag1"]

    # 6. Composite Operational Pressure Indicator [0.0 to 1.0]
    # Integrates occupancy (40%), admission surge (35%), and staffing tier (25%)
    df_feat["operational_pressure_indicator"] = (
        0.40 * df_feat["occupancy_pressure"]
        + 0.35 * (df_feat["patients_admitted"] / 10.0)
        + 0.25 * df_feat["staffing_gap"]
    ).round(4)

    # Restore canonical sort by week, then service
    df_feat = df_feat.sort_values(by=["week", "service"]).reset_index(drop=True)
    return df_feat


def get_feature_column_names() -> List[str]:
    """Returns list of engineered feature names."""
    return [
        "staffing_gap",
        "is_surge_staffing_active",
        "occupancy_pressure",
        "is_near_capacity",
        "is_at_capacity_ceiling",
        "admission_pressure",
        "is_high_volume",
        "patient_to_staff_ratio",
        "bed_to_staff_ratio",
        "patients_admitted_lag1",
        "patients_admitted_lag2",
        "max_occupancy_lag1",
        "rolling_mean_adm_3w",
        "rolling_mean_occ_3w",
        "admission_trend",
        "operational_pressure_indicator",
    ]

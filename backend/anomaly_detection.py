"""
Healthcare Sentinel - Anomaly Detection
Module: backend/anomaly_detection.py

Detects anomalous operational surges, throughput bottlenecks, and quality drops
using Isolation Forest combined with explainable departmental Z-scores.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class HospitalAnomalyDetector:
    """
    Unsupervised operational anomaly detector for hospital service lines.
    Combines Isolation Forest with feature-attribution diagnostics.
    """

    def __init__(self, contamination: float = 0.08, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )
        self.feature_columns = [
            "patients_admitted",
            "max_occupancy",
            "avg_stay",
            "avg_satisfaction",
        ]
        self.service_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> "HospitalAnomalyDetector":
        """
        Fits the detector on historical data and computes service-level baselines.
        """
        # 1. Compute departmental statistics for attribution
        for service, group in df.groupby("service"):
            self.service_stats[service] = {}
            for col in self.feature_columns:
                mean_val = float(group[col].mean())
                std_val = float(group[col].std())
                self.service_stats[service][col] = {
                    "mean": mean_val,
                    "std": std_val if std_val > 1e-4 else 1.0,
                }

        # 2. Fit Isolation Forest
        X = df[self.feature_columns].values
        self.model.fit(X)
        self.is_fitted = True
        return self

    def _determine_contributing_factors(
        self, row: pd.Series, z_threshold: float = 1.6
    ) -> List[str]:
        """Identifies specific metrics that caused the operational deviation."""
        service = row["service"]
        stats = self.service_stats.get(service, {})
        factors = []

        # Check admissions surge
        adm_mean = stats.get("patients_admitted", {}).get("mean", 5.0)
        adm_std = stats.get("patients_admitted", {}).get("std", 2.0)
        z_adm = (row["patients_admitted"] - adm_mean) / adm_std
        if z_adm >= z_threshold:
            factors.append(f"Admissions Surge ({int(row['patients_admitted'])} pts, +{z_adm:.1f}σ above baseline)")

        # Check occupancy ceiling
        if row["max_occupancy"] >= 14:
            factors.append("Bed Ceiling Saturation (14/14 peak beds occupied)")
        elif row["max_occupancy"] >= 13:
            factors.append(f"Near-Capacity Strain ({int(row['max_occupancy'])}/14 beds occupied)")

        # Check length of stay bottleneck
        stay_mean = stats.get("avg_stay", {}).get("mean", 7.5)
        stay_std = stats.get("avg_stay", {}).get("std", 2.0)
        z_stay = (row["avg_stay"] - stay_mean) / stay_std
        if z_stay >= z_threshold:
            factors.append(f"Length-of-Stay Bottleneck ({row['avg_stay']:.1f} days, +{z_stay:.1f}σ)")

        # Check satisfaction drop
        sat_mean = stats.get("avg_satisfaction", {}).get("mean", 80.0)
        sat_std = stats.get("avg_satisfaction", {}).get("std", 6.0)
        z_sat = (row["avg_satisfaction"] - sat_mean) / sat_std
        if z_sat <= -z_threshold:
            factors.append(f"Satisfaction Deficit ({row['avg_satisfaction']:.1f}%, {z_sat:.1f}σ below normal)")

        # Fallback if isolation forest triggered on multivariate joint interaction
        if not factors:
            factors.append("Multivariate operational interaction (concurrent elevation across demand and capacity)")

        return factors

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs anomaly detection on the provided dataframe.

        Returns DataFrame with columns:
            [original columns] + is_anomaly, anomaly_score, contributing_factors
        """
        if not self.is_fitted:
            raise RuntimeError("Anomaly detector must be fitted before running detection.")

        df_out = df.copy()
        X = df_out[self.feature_columns].values

        # Isolation forest: -1 for anomaly, 1 for normal
        raw_preds = self.model.predict(X)
        is_anomaly = raw_preds == -1

        # Decision function: lower values mean more anomalous.
        # Normalize to [0.0, 1.0] where 1.0 = highly anomalous
        raw_scores = self.model.decision_function(X)
        # Invert and scale: typical range is approx [-0.3, 0.2]
        score_min, score_max = -0.35, 0.25
        normalized_scores = 1.0 - np.clip((raw_scores - score_min) / (score_max - score_min + 1e-6), 0.0, 1.0)

        df_out["is_anomaly"] = is_anomaly
        df_out["anomaly_score"] = np.round(normalized_scores, 4)

        # Attribute contributing factors
        factors_list = []
        for idx, row in df_out.iterrows():
            if row["is_anomaly"]:
                factors_list.append(self._determine_contributing_factors(row))
            else:
                factors_list.append([])
        df_out["contributing_factors"] = factors_list

        return df_out

    def get_anomalies_summary(self, detected_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Returns structured list of flagged anomaly incidents."""
        anomalies = detected_df[detected_df["is_anomaly"]].copy()
        results = []
        for _, row in anomalies.iterrows():
            results.append({
                "week": int(row["week"]),
                "affected_department": str(row["service"]),
                "anomaly_flag": True,
                "anomaly_score": float(row["anomaly_score"]),
                "patients_admitted": int(row["patients_admitted"]),
                "max_occupancy": int(row["max_occupancy"]),
                "avg_stay": float(row["avg_stay"]),
                "avg_satisfaction": float(row["avg_satisfaction"]),
                "contributing_factors": row["contributing_factors"],
            })
        return results

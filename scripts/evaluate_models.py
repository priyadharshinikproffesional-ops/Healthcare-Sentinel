"""
Healthcare Sentinel - Comprehensive Model Evaluation Pipeline
Script: scripts/evaluate_models.py

Evaluates trained ML models, rule-based engines, and optimization results,
saving a structured report to models/evaluation_report.json.
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.data_loader import load_cleaned_data
from backend.features import engineer_features
from backend.preprocessing import temporal_train_test_split
from backend.prediction import DemandForecaster, OccupancyPredictor
from backend.anomaly_detection import HospitalAnomalyDetector
from backend.risk_engine import OperationalRiskEngine
from backend.resource_optimizer import ResourceOptimizer
from backend.recommendations import RecommendationEngine, explain_flagged_department


def main():
    print("--- EVALUATION PIPELINE START ---")
    data_path = "data/cleaned_healthcare_data.csv"
    df = load_cleaned_data(data_path)
    train_df, test_df = temporal_train_test_split(df, split_week=40)

    report = {
        "dataset_metadata": {
            "source": data_path,
            "total_records": len(df),
            "temporal_range_weeks": [int(df["week"].min()), int(df["week"].max())],
            "departments": list(df["service"].unique()),
            "train_records": len(train_df),
            "test_records": len(test_df),
        }
    }

    # -------------------------------------------------------------
    # 1. MACHINE-LEARNING PREDICTIONS EVALUATION
    # -------------------------------------------------------------
    print("1. Evaluating Machine-Learning Models...")
    forecaster = DemandForecaster.load("models/demand_forecaster.joblib")
    forecast_metrics = forecaster.evaluate(test_df)

    occ_predictor = OccupancyPredictor.load("models/occupancy_predictor.joblib")
    occ_metrics = occ_predictor.evaluate(test_df)

    import joblib
    anomaly_detector: HospitalAnomalyDetector = joblib.load("models/anomaly_detector.joblib")
    detected_df = anomaly_detector.detect(df)
    anomaly_count = int(detected_df["is_anomaly"].sum())

    report["machine_learning_models"] = {
        "demand_forecaster": {
            "algorithm": "Ridge Regression (alpha=1.5) with temporal lags and harmonic seasonal terms",
            "target_variable": "patients_admitted (week t+1)",
            "train_mae": round(forecaster.metrics.get("train_mae", 0.0), 3),
            "train_rmse": round(forecaster.metrics.get("train_rmse", 0.0), 3),
            "train_r2": round(forecaster.metrics.get("train_r2", 0.0), 3),
            "test_mae": round(forecast_metrics.get("test_mae", 0.0), 3),
            "test_rmse": round(forecast_metrics.get("test_rmse", 0.0), 3),
            "test_r2": round(forecast_metrics.get("test_r2", 0.0), 3),
        },
        "operational_occupancy_predictor": {
            "algorithm": "Multivariate Ridge Regression (alpha=1.0)",
            "target_variable": "max_occupancy (weekly peak beds)",
            "train_mae": round(occ_predictor.metrics.get("train_mae", 0.0), 3),
            "train_rmse": round(occ_predictor.metrics.get("train_rmse", 0.0), 3),
            "train_r2": round(occ_predictor.metrics.get("train_r2", 0.0), 3),
            "test_mae": round(occ_metrics.get("test_mae", 0.0), 3),
            "test_rmse": round(occ_metrics.get("test_rmse", 0.0), 3),
            "test_r2": round(occ_metrics.get("test_r2", 0.0), 3),
        },
        "anomaly_detector": {
            "algorithm": "Isolation Forest (contamination=0.08) + Departmental Z-Scores",
            "input_features": anomaly_detector.feature_columns,
            "total_anomalies_detected": anomaly_count,
            "anomaly_rate_pct": round((anomaly_count / len(df)) * 100, 2),
            "mean_anomaly_score": round(float(detected_df["anomaly_score"].mean()), 3),
        },
    }

    # -------------------------------------------------------------
    # 2. RULE-BASED OPERATIONAL DECISIONS EVALUATION
    # -------------------------------------------------------------
    print("2. Evaluating Rule-Based Operational Decisions...")
    risk_df = OperationalRiskEngine.evaluate_dataframe(df)
    risk_distribution = risk_df["risk_category"].value_counts().to_dict()

    bed_ceiling_events = int((df["max_occupancy"] >= 14).sum())
    near_capacity_events = int((df["max_occupancy"] >= 13).sum())
    surge_tier_events = int((df["recommended_staff"] >= 2.0).sum())

    report["rule_based_decisions"] = {
        "risk_engine": {
            "methodology": "Explainable 0-100 Multi-Factor Weighted Scoring Engine",
            "weights": {
                "occupancy_pressure": "35%",
                "admission_volume": "25%",
                "staffing_tier_surge": "20%",
                "stay_duration_load": "10%",
                "satisfaction_friction": "10%",
            },
            "category_distribution": risk_distribution,
            "mean_operational_risk_score": round(float(risk_df["operational_risk_score"].mean()), 2),
            "max_operational_risk_score": round(float(risk_df["operational_risk_score"].max()), 2),
        },
        "operational_threshold_triggers": {
            "bed_ceiling_saturation_events_14_beds": bed_ceiling_events,
            "near_capacity_warnings_13_beds": near_capacity_events,
            "tier_2_surge_staffing_activations": surge_tier_events,
        },
    }

    # -------------------------------------------------------------
    # 3. OPTIMIZATION RESULTS EVALUATION
    # -------------------------------------------------------------
    print("3. Evaluating Optimization & Allocation Results...")
    total_internal_floats = 0
    total_reserve_activations = 0
    weeks_with_deficits = 0

    for w in sorted(df["week"].unique()):
        w_df = df[df["week"] == w]
        plan = ResourceOptimizer.analyze_weekly_resources(w_df)
        if plan["deficit_count"] > 0:
            weeks_with_deficits += 1
            for alloc in plan["allocation_plan"]:
                if alloc["action"] == "INTER_DEPARTMENTAL_FLOAT":
                    total_internal_floats += 1
                elif alloc["action"] == "ACTIVATE_ON_CALL_RESERVE":
                    total_reserve_activations += 1

    report["optimization_results"] = {
        "methodology": "Constrained Cross-Departmental Staff Float & Capacity Balancing",
        "weeks_with_staffing_deficits": weeks_with_deficits,
        "total_internal_floats_facilitated": total_internal_floats,
        "total_on_call_reserve_activations": total_reserve_activations,
        "internal_mitigation_ratio_pct": round(
            (total_internal_floats / (total_internal_floats + total_reserve_activations + 1e-6)) * 100, 1
        ),
    }

    # -------------------------------------------------------------
    # 4. DEMO RUN (WEEK 10 CRITICAL CASE)
    # -------------------------------------------------------------
    demo_week = 10
    demo_df = df[df["week"] == demo_week]
    demo_risk = OperationalRiskEngine.evaluate_dataframe(demo_df)
    demo_opt = ResourceOptimizer.analyze_weekly_resources(demo_df)
    demo_recs = RecommendationEngine.generate_recommendations(demo_df, demo_risk, demo_opt)
    demo_explanation = explain_flagged_department("emergency", demo_week, df)

    report["demonstration_case_week_10"] = {
        "emergency_explanation": demo_explanation,
        "sample_recommendations": demo_recs[:2],
        "optimization_allocation": demo_opt["allocation_plan"],
    }

    # Save to models/evaluation_report.json
    out_path = Path("models/evaluation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nEvaluation report successfully saved to {out_path.resolve()}")
    print("\n--- SUMMARY METRICS ---")
    print(f"Demand Forecaster Test MAE: {report['machine_learning_models']['demand_forecaster']['test_mae']} pts")
    print(f"Occupancy Predictor Test R²: {report['machine_learning_models']['operational_occupancy_predictor']['test_r2']}")
    print(f"Risk Engine Average Score:   {report['rule_based_decisions']['risk_engine']['mean_operational_risk_score']}/100")
    print(f"Optimization Internal Mitigations: {total_internal_floats} shifts ({report['optimization_results']['internal_mitigation_ratio_pct']}%)")


if __name__ == "__main__":
    main()

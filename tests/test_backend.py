"""
Healthcare Sentinel - Backend Test Suite
File: tests/test_backend.py

Automated test suite verifying data loading, feature engineering,
anomaly detection, risk scoring, resource optimization, and recommendations.
"""

import sys
from pathlib import Path
import unittest
import pandas as pd
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.data_loader import load_cleaned_data, EXPECTED_COLUMNS
from backend.features import engineer_features, get_feature_column_names
from backend.anomaly_detection import HospitalAnomalyDetector
from backend.prediction import DemandForecaster, OccupancyPredictor
from backend.risk_engine import OperationalRiskEngine
from backend.resource_optimizer import ResourceOptimizer
from backend.recommendations import RecommendationEngine, explain_flagged_department
from backend.bed_alerts import check_bed_alert


class TestHealthcareSentinelBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_path = "data/cleaned_healthcare_data.csv"
        cls.df = load_cleaned_data(cls.data_path)

    # 1. Dataset Loading Tests
    def test_data_loader_structure(self):
        self.assertEqual(len(self.df), 208, "Dataset must contain exactly 208 rows")
        for col in EXPECTED_COLUMNS:
            self.assertIn(col, self.df.columns, f"Expected column {col} missing")
        self.assertEqual(self.df.isna().sum().sum(), 0, "Cleaned dataset should have 0 null values")
        self.assertEqual(self.df["service"].nunique(), 4, "Must have exactly 4 services")
        self.assertEqual(self.df["week"].nunique(), 52, "Must span exactly 52 weeks")

    # 2. Feature Engineering Tests
    def test_feature_engineering(self):
        feat_df = engineer_features(self.df)
        self.assertEqual(len(feat_df), 208)
        feature_names = get_feature_column_names()
        for f in feature_names:
            self.assertIn(f, feat_df.columns, f"Feature {f} not found in output")

        # Range verifications
        self.assertTrue((feat_df["occupancy_pressure"] >= 0.0).all())
        self.assertTrue((feat_df["occupancy_pressure"] <= 1.0).all())
        self.assertTrue((feat_df["staffing_gap"].isin([0.0, 1.0])).all())
        self.assertTrue((feat_df["operational_pressure_indicator"] >= 0.0).all())
        self.assertTrue((feat_df["operational_pressure_indicator"] <= 1.0).all())

    # 3. Anomaly Detection Tests
    def test_anomaly_detection(self):
        detector = HospitalAnomalyDetector(contamination=0.08, random_state=42)
        detector.fit(self.df)
        detected_df = detector.detect(self.df)

        self.assertIn("is_anomaly", detected_df.columns)
        self.assertIn("anomaly_score", detected_df.columns)
        self.assertIn("contributing_factors", detected_df.columns)

        # Check that anomaly count is reasonable
        anomalies = detector.get_anomalies_summary(detected_df)
        self.assertGreater(len(anomalies), 0, "Should detect at least 1 anomaly")
        self.assertLess(len(anomalies), 50, "Should not flag excessive anomalies")

        # Verify attribution structure
        first_anom = anomalies[0]
        self.assertIn("affected_department", first_anom)
        self.assertIn("contributing_factors", first_anom)
        self.assertTrue(len(first_anom["contributing_factors"]) > 0)

    # 4. Demand & Occupancy Prediction Tests
    def test_prediction_models(self):
        forecaster = DemandForecaster(alpha=1.0)
        forecaster.fit(self.df)
        week1_df = self.df[self.df["week"] == 1]
        preds = forecaster.predict_next_week(week1_df)

        self.assertEqual(len(preds), 4, "Should forecast for all 4 departments")
        self.assertIn("forecasted_next_admitted", preds.columns)
        self.assertTrue((preds["forecasted_next_admitted"] >= 1.0).all())

        occ_pred = OccupancyPredictor(alpha=1.0)
        occ_pred.fit(self.df)
        occ_results = occ_pred.predict(week1_df)
        self.assertEqual(len(occ_results), 4)
        self.assertTrue((occ_results >= 1.0).all() and (occ_results <= 14.0).all())

    # 5. Operational Risk Engine Tests
    def test_risk_calculation(self):
        sample_row = self.df.iloc[0]
        score, cat, reasons, comp = OperationalRiskEngine.calculate_score(sample_row)

        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        self.assertIn(cat, ["LOW", "MODERATE", "HIGH", "CRITICAL"])
        self.assertIsInstance(reasons, list)
        self.assertGreater(len(reasons), 0)

        # Test extreme critical case: occupancy=14, admissions=10, recommended_staff=2.0
        critical_row = sample_row.copy()
        critical_row["max_occupancy"] = 14
        critical_row["patients_admitted"] = 10
        critical_row["recommended_staff"] = 2.0
        critical_row["avg_stay"] = 14.0
        critical_row["avg_satisfaction"] = 60.0
        crit_score, crit_cat, crit_reasons, _ = OperationalRiskEngine.calculate_score(critical_row)
        self.assertGreaterEqual(crit_score, 85.0)
        self.assertEqual(crit_cat, "CRITICAL")

    # 6. Resource Optimization Tests
    def test_resource_optimization(self):
        # Week 7 has Emergency admitted=9 (surge tier 2) and GenMed admitted=2 (nominal tier 1)
        w7_df = self.df[self.df["week"] == 7]
        plan = ResourceOptimizer.analyze_weekly_resources(w7_df)

        self.assertEqual(plan["week"], 7)
        self.assertIn("department_status", plan)
        self.assertIn("allocation_plan", plan)
        self.assertGreaterEqual(plan["deficit_count"], 1)

        # Check allocation plan structure
        for alloc in plan["allocation_plan"]:
            self.assertIn("action", alloc)
            self.assertIn("to_department", alloc)
            self.assertIn("justification", alloc)

    # 7. Recommendation Engine & AI Explanation Tests
    def test_recommendation_and_explanation(self):
        w10_df = self.df[self.df["week"] == 10]
        opt_plan = ResourceOptimizer.analyze_weekly_resources(w10_df)
        recs = RecommendationEngine.generate_recommendations(w10_df, optimization_plan=opt_plan)

        self.assertIsInstance(recs, list)
        self.assertGreater(len(recs), 0)
        for r in recs:
            self.assertIn("recommendation_id", r)
            self.assertIn("affected_department", r)
            self.assertIn("severity", r)
            self.assertIn("suggested_action", r)

        # Test AI Explanation
        explanation = explain_flagged_department("emergency", 10, self.df)
        self.assertEqual(explanation["service"], "emergency")
        self.assertEqual(explanation["week"], 10)
        self.assertIn("summary_narrative", explanation)
        self.assertIn("actual_metrics", explanation)
        self.assertIn("key_drivers", explanation)

# 8. Bed Capacity Alert Tests
    def test_bed_capacity_alert(self):
        critical_row = self.df.iloc[0].copy()

        critical_row["available_beds"] = 3
        critical_row["required_beds"] = 8

        alert = check_bed_alert(critical_row)

        self.assertTrue(alert["active"])
        self.assertEqual(alert["severity"], "CRITICAL")
        self.assertEqual(alert["available_beds"], 3)
        self.assertEqual(alert["required_beds"], 8)
        self.assertEqual(alert["shortage"], 5)
        self.assertIn("BED CAPACITY", alert["title"])


if __name__ == "__main__":
    unittest.main()
    



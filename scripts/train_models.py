"""
Healthcare Sentinel - Model Training Pipeline
Script: scripts/train_models.py

Trains forecasting models and anomaly detectors on data/cleaned_healthcare_data.csv
and saves artifacts to models/.
"""

import sys
from pathlib import Path
import joblib

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.data_loader import load_cleaned_data
from backend.preprocessing import temporal_train_test_split
from backend.prediction import DemandForecaster, OccupancyPredictor
from backend.anomaly_detection import HospitalAnomalyDetector


def main():
    print("--- 1. LOADING CLEANED DATASET ---")
    data_path = "data/cleaned_healthcare_data.csv"
    df = load_cleaned_data(data_path)
    print(f"Loaded {len(df)} rows across {df['week'].nunique()} weeks and {df['service'].nunique()} services.")

    print("\n--- 2. TEMPORAL TRAIN/TEST SPLIT (Leakage Prevention) ---")
    # Weeks 1..40 train (160 rows), Weeks 41..52 test (48 rows)
    train_df, test_df = temporal_train_test_split(df, split_week=40)
    print(f"Train split: {len(train_df)} rows (Weeks 1 to 40)")
    print(f"Test split:  {len(test_df)} rows (Weeks 41 to 52)")

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- 3. TRAINING DEMAND FORECASTER (Ridge Regression) ---")
    forecaster = DemandForecaster(alpha=1.5)
    forecaster.fit(train_df)
    eval_metrics = forecaster.evaluate(test_df)
    forecaster_path = str(models_dir / "demand_forecaster.joblib")
    forecaster.save(forecaster_path)
    print(f"Forecaster saved to {forecaster_path}")
    print(f"Train MAE: {forecaster.metrics['train_mae']:.3f} | RMSE: {forecaster.metrics['train_rmse']:.3f}")
    print(f"Test  MAE: {eval_metrics.get('test_mae', 0.0):.3f} | RMSE: {eval_metrics.get('test_rmse', 0.0):.3f}")

    print("\n--- 4. TRAINING OCCUPANCY PREDICTOR (Ridge Regression) ---")
    occ_predictor = OccupancyPredictor(alpha=1.0)
    occ_predictor.fit(train_df)
    occ_eval = occ_predictor.evaluate(test_df)
    occ_path = str(models_dir / "occupancy_predictor.joblib")
    occ_predictor.save(occ_path)
    print(f"Occupancy predictor saved to {occ_path}")
    print(f"Train R²: {occ_predictor.metrics['train_r2']:.3f} | MAE: {occ_predictor.metrics['train_mae']:.3f}")
    print(f"Test  R²: {occ_eval.get('test_r2', 0.0):.3f} | MAE: {occ_eval.get('test_mae', 0.0):.3f}")

    print("\n--- 5. FITTING ANOMALY DETECTOR (Isolation Forest) ---")
    anomaly_detector = HospitalAnomalyDetector(contamination=0.08, random_state=42)
    anomaly_detector.fit(df)
    detected_df = anomaly_detector.detect(df)
    anomaly_count = int(detected_df["is_anomaly"].sum())
    anomaly_path = str(models_dir / "anomaly_detector.joblib")
    joblib.dump(anomaly_detector, anomaly_path)
    print(f"Anomaly detector saved to {anomaly_path}")
    print(f"Identified {anomaly_count} operational anomalies out of {len(df)} records ({anomaly_count/len(df):.1%}).")

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()

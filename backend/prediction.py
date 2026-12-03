"""
Healthcare Sentinel - Demand & Occupancy Forecasting
Module: backend/prediction.py

Trains and deploys defensible Ridge Regression forecasting models for
weekly patient admissions and operational peak occupancy.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from backend.preprocessing import add_temporal_cyclical_features, create_service_dummies
from backend.features import engineer_features


class DemandForecaster:
    """
    Forecasting model for predicting next week's patient admissions per department
    using regularized Ridge Regression on temporal lags and department indicators.
    """

    FEATURE_COLS = [
        "patients_admitted",
        "patients_admitted_lag1",
        "rolling_mean_adm_3w",
        "max_occupancy",
        "avg_stay",
        "week_sin",
        "week_cos",
        "service_ICU",
        "service_emergency",
        "service_general_medicine",
        "service_surgery",
    ]

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha, positive=False)
        self.is_fitted = False
        self.metrics: Dict[str, float] = {}

    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Builds feature matrix X and target y (next week's admissions per service).
        """
        df_feat = engineer_features(df)
        df_feat = add_temporal_cyclical_features(df_feat)
        df_feat = create_service_dummies(df_feat)

        # Create target: next week's patients_admitted for each service
        df_feat["target_next_adm"] = (
            df_feat.groupby("service")["patients_admitted"].shift(-1)
        )

        # Drop the final week per service (since week 53 target is not in historical dataset)
        valid_df = df_feat.dropna(subset=["target_next_adm"]).reset_index(drop=True)

        X = valid_df[self.FEATURE_COLS]
        y = valid_df["target_next_adm"]
        return X, y

    def fit(self, train_df: pd.DataFrame) -> "DemandForecaster":
        """Fits Ridge regression on prepared training data."""
        X, y = self.prepare_training_data(train_df)
        self.model.fit(X, y)
        self.is_fitted = True

        # In-sample metrics
        preds = np.clip(self.model.predict(X), 1.0, 12.0)
        self.metrics["train_mae"] = float(mean_absolute_error(y, preds))
        self.metrics["train_rmse"] = float(np.sqrt(mean_squared_error(y, preds)))
        self.metrics["train_r2"] = float(r2_score(y, preds))
        return self

    def evaluate(self, test_df: pd.DataFrame) -> Dict[str, float]:
        """Evaluates model on held-out test data."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before evaluation.")

        X_test, y_test = self.prepare_training_data(test_df)
        if len(X_test) == 0:
            return self.metrics

        preds = np.clip(self.model.predict(X_test), 1.0, 12.0)
        eval_metrics = {
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "test_r2": float(r2_score(y_test, preds)),
        }
        self.metrics.update(eval_metrics)
        return eval_metrics

    def predict_next_week(self, current_week_df: pd.DataFrame) -> pd.DataFrame:
        """
        Forecasts next week's patient admissions given the latest week's department data.

        Returns DataFrame with columns:
            [service, current_admitted, forecasted_next_admitted, expected_surge_tier]
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before generating forecasts.")

        # Ensure feature engineering is present
        df_feat = engineer_features(current_week_df)
        df_feat = add_temporal_cyclical_features(df_feat)
        df_feat = create_service_dummies(df_feat)

        # Take latest record per department
        latest_records = df_feat.sort_values("week").groupby("service").last().reset_index()

        X = latest_records[self.FEATURE_COLS].copy()
        X = X.fillna(0.0)
        raw_preds = self.model.predict(X)
        clipped_preds = np.clip(raw_preds, 1.0, 12.0)

        results = []
        for i, row in latest_records.iterrows():
            f_adm = float(clipped_preds[i])
            results.append({
                "service": row["service"],
                "base_week": int(row["week"]),
                "forecast_week": int(row["week"]) + 1,
                "current_admitted": int(row["patients_admitted"]),
                "forecasted_next_admitted": round(f_adm, 2),
                # If projected admissions >= 6, expected surge staffing tier is 2.0
                "projected_staffing_tier": 2.0 if f_adm >= 5.5 else 1.0,
            })

        return pd.DataFrame(results)

    def save(self, model_path: str = "models/demand_forecaster.joblib") -> None:
        """Persists trained model artifact and metadata."""
        out_p = Path(model_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "feature_cols": self.FEATURE_COLS,
            "metrics": self.metrics,
            "alpha": self.alpha,
        }, out_p)

    @classmethod
    def load(cls, model_path: str = "models/demand_forecaster.joblib") -> "DemandForecaster":
        """Loads persisted model artifact."""
        data = joblib.load(model_path)
        instance = cls(alpha=data.get("alpha", 1.0))
        instance.model = data["model"]
        instance.metrics = data.get("metrics", {})
        instance.is_fitted = True
        return instance


class OccupancyPredictor:
    """
    Predicts peak weekly bed occupancy (max_occupancy) from patient admissions,
    length of stay, and department characteristics.
    """

    FEATURE_COLS = [
        "patients_admitted",
        "avg_stay",
        "service_ICU",
        "service_emergency",
        "service_general_medicine",
        "service_surgery",
    ]

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)
        self.is_fitted = False
        self.metrics: Dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> "OccupancyPredictor":
        df_proc = create_service_dummies(train_df)
        X = df_proc[self.FEATURE_COLS]
        y = df_proc["max_occupancy"]

        self.model.fit(X, y)
        self.is_fitted = True

        preds = np.clip(self.model.predict(X), 1.0, 14.0)
        self.metrics["train_mae"] = float(mean_absolute_error(y, preds))
        self.metrics["train_rmse"] = float(np.sqrt(mean_squared_error(y, preds)))
        self.metrics["train_r2"] = float(r2_score(y, preds))
        return self

    def evaluate(self, test_df: pd.DataFrame) -> Dict[str, float]:
        df_proc = create_service_dummies(test_df)
        X_test = df_proc[self.FEATURE_COLS]
        y_test = df_proc["max_occupancy"]

        preds = np.clip(self.model.predict(X_test), 1.0, 14.0)
        eval_metrics = {
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "test_r2": float(r2_score(y_test, preds)),
        }
        self.metrics.update(eval_metrics)
        return eval_metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df_proc = create_service_dummies(df)
        X = df_proc[self.FEATURE_COLS]
        return np.clip(self.model.predict(X), 1.0, 14.0)

    def save(self, model_path: str = "models/occupancy_predictor.joblib") -> None:
        out_p = Path(model_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "feature_cols": self.FEATURE_COLS,
            "metrics": self.metrics,
        }, out_p)

    @classmethod
    def load(cls, model_path: str = "models/occupancy_predictor.joblib") -> "OccupancyPredictor":
        data = joblib.load(model_path)
        instance = cls()
        instance.model = data["model"]
        instance.metrics = data.get("metrics", {})
        instance.is_fitted = True
        return instance

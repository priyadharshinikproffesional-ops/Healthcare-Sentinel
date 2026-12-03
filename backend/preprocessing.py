"""
Healthcare Sentinel - Preprocessing Module
Module: backend/preprocessing.py

Prepares time-series features, temporal splits, and panel data formatting
without forward-looking data leakage.
"""

from typing import Tuple, List
import numpy as np
import pandas as pd


def add_temporal_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds cyclical sine and cosine representations of the 52-week operating year.
    """
    df_out = df.copy()
    weeks_in_year = 52.0
    df_out["week_sin"] = np.sin(2 * np.pi * df_out["week"] / weeks_in_year)
    df_out["week_cos"] = np.cos(2 * np.pi * df_out["week"] / weeks_in_year)
    return df_out


def create_service_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encodes the 4 service categories in a consistent, deterministic order.
    """
    df_out = df.copy()
    services = ["ICU", "emergency", "general_medicine", "surgery"]
    for s in services:
        df_out[f"service_{s}"] = (df_out["service"] == s).astype(int)
    return df_out


def temporal_train_test_split(
    df: pd.DataFrame,
    split_week: int = 40,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset chronologically at `split_week` to prevent temporal leakage.
    Default: Weeks 1..40 train (160 rows), Weeks 41..52 test (48 rows).
    """
    train_df = df[df["week"] <= split_week].copy().reset_index(drop=True)
    test_df = df[df["week"] > split_week].copy().reset_index(drop=True)
    return train_df, test_df

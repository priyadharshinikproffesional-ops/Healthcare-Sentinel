"""
Healthcare Sentinel - Data Loader
Module: backend/data_loader.py

Safely loads the cleaned dataset, validates schema integrity, column types,
and ensures proper temporal sorting.
"""

from pathlib import Path
from typing import List, Optional
import pandas as pd

EXPECTED_COLUMNS: List[str] = [
    "week",
    "service",
    "patients_admitted",
    "avg_stay",
    "avg_satisfaction",
    "max_occupancy",
    "staff_count",
    "recommended_staff",
]

EXPECTED_SERVICES: set = {"ICU", "emergency", "general_medicine", "surgery"}


def load_cleaned_data(
    file_path: str = "data/cleaned_healthcare_data.csv",
) -> pd.DataFrame:
    """
    Safely loads and validates the cleaned healthcare dataset.

    Parameters:
        file_path (str): Relative or absolute path to cleaned CSV.

    Returns:
        pd.DataFrame: Validated DataFrame with correct dtypes and sorting.

    Raises:
        FileNotFoundError: If the data file does not exist.
        ValueError: If columns are missing or data contains invalid types/values.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {path.resolve()}")

    df = pd.read_csv(path)

    # 1. Validate Column Schema
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Retain exact canonical order
    df = df[EXPECTED_COLUMNS].copy()

    # 2. Check for missing values
    null_counts = df.isna().sum().to_dict()
    total_nulls = sum(null_counts.values())
    if total_nulls > 0:
        raise ValueError(f"Cleaned dataset contains unexpected null values: {null_counts}")

    # 3. Validate and enforce data types
    int_cols = ["week", "patients_admitted", "max_occupancy", "staff_count"]
    float_cols = ["avg_stay", "avg_satisfaction", "recommended_staff"]

    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    df["service"] = df["service"].astype(str).str.strip()

    # 4. Validate Department Categories
    found_services = set(df["service"].unique())
    invalid_services = found_services - EXPECTED_SERVICES
    if invalid_services:
        raise ValueError(f"Dataset contains unexpected service categories: {invalid_services}")

    # 5. Ensure chronological order
    df = df.sort_values(by=["week", "service"]).reset_index(drop=True)

    return df

"""
Healthcare Sentinel - Dataset Cleaning & Validation Pipeline
Script: scripts/clean_data.py

Cleans and validates the hospital operational summary dataset without
modifying the source file or discarding valid operational peak indicators.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np


def clean_dataset(
    input_path: str = "data/hospital_insights_summary.csv",
    output_path: str = "data/cleaned_healthcare_data.csv",
) -> dict:
    in_file = Path(input_path)
    out_file = Path(output_path)

    if not in_file.exists():
        raise FileNotFoundError(f"Source file not found at {in_file.resolve()}")

    # 1. Load the existing CSV
    df_raw = pd.read_csv(in_file)
    original_row_count = len(df_raw)

    transformations = []
    invalid_records = []

    # 2. Verify the expected 8 columns
    expected_columns = [
        "week",
        "service",
        "patients_admitted",
        "avg_stay",
        "avg_satisfaction",
        "max_occupancy",
        "staff_count",
        "recommended_staff",
    ]

    missing_cols = set(expected_columns) - set(df_raw.columns)
    extra_cols = set(df_raw.columns) - set(expected_columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if extra_cols:
        transformations.append(f"Identified extraneous columns (not expected): {extra_cols}")

    # Retain strictly the 8 expected columns in canonical order
    df = df_raw[expected_columns].copy()
    transformations.append(f"Enforced canonical column ordering: {expected_columns}")

    # 3. Check and remove exact duplicate rows
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        transformations.append(f"Removed {duplicate_count} exact duplicate row(s)")
    else:
        transformations.append("Verified: 0 duplicate rows detected")

    # 4. Check for missing values (NaN, None, inf, blank strings)
    missing_by_col = df.isna().sum().to_dict()
    total_missing = int(sum(missing_by_col.values()))

    # Check for empty strings in text columns
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        empty_str_count = int((df[col].astype(str).str.strip() == "").sum())
        if empty_str_count > 0:
            total_missing += empty_str_count
            missing_by_col[col] = missing_by_col.get(col, 0) + empty_str_count

    # 5. Convert numerical columns to appropriate numeric types
    int_columns = ["week", "patients_admitted", "max_occupancy", "staff_count"]
    float_columns = ["avg_stay", "avg_satisfaction", "recommended_staff"]

    for col in int_columns:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
    for col in float_columns:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    transformations.append(
        "Converted data types: int64 for ['week', 'patients_admitted', 'max_occupancy', 'staff_count']; "
        "float64 for ['avg_stay', 'avg_satisfaction', 'recommended_staff']"
    )

    # 6. Standardize service names while preserving original meaning
    service_mapping = {
        "icu": "ICU",
        "emergency": "emergency",
        "general_medicine": "general_medicine",
        "surgery": "surgery",
    }
    cleaned_service = df["service"].astype(str).str.strip()
    standardized_service = cleaned_service.str.lower().map(
        lambda s: service_mapping.get(s, s)
    )
    df["service"] = standardized_service

    valid_services = {"ICU", "emergency", "general_medicine", "surgery"}
    unknown_services = set(df["service"].unique()) - valid_services
    if unknown_services:
        invalid_records.append(f"Unknown service categories: {unknown_services}")
    transformations.append(
        "Standardized 'service' strings with whitespace stripping and canonical service naming"
    )

    # 7. Ensure week is treated as an ordered weekly index
    df = df.sort_values(by=["week", "service"]).reset_index(drop=True)
    transformations.append("Sorted dataset as ordered weekly sequence: primary 'week' (1..52), secondary 'service'")

    # 8. Validate numerical ranges & integrity constraints
    validation_flags = []

    # Check week range [1, 52]
    if (df["week"] < 1).any() or (df["week"] > 52).any():
        validation_flags.append("Week values out of expected annual range [1, 52]")

    # Check non-negative patient admissions
    if (df["patients_admitted"] < 0).any():
        validation_flags.append("Negative admissions detected")

    # Check average stay duration > 0
    if (df["avg_stay"] <= 0).any():
        validation_flags.append("Non-positive average stay detected")

    # Check satisfaction percentage [0, 100]
    if (df["avg_satisfaction"] < 0).any() or (df["avg_satisfaction"] > 100).any():
        validation_flags.append("Satisfaction score outside bounds [0, 100]")

    # Check max occupancy >= 0
    if (df["max_occupancy"] < 0).any():
        validation_flags.append("Negative occupancy detected")

    # Check staff count > 0
    if (df["staff_count"] <= 0).any():
        validation_flags.append("Non-positive staff count detected")

    # Check recommended_staff values in [1.0, 2.0]
    if not set(df["recommended_staff"].unique()).issubset({1.0, 2.0}):
        validation_flags.append(f"Unexpected recommended_staff values: {set(df['recommended_staff'].unique())}")

    # Check for duplicate (week, service) composite keys
    key_dupes = int(df.duplicated(subset=["week", "service"]).sum())
    if key_dupes > 0:
        validation_flags.append(f"Found {key_dupes} duplicate (week, service) combinations")

    if validation_flags:
        invalid_records.extend(validation_flags)
    else:
        transformations.append("All numerical range and integrity checks passed successfully (0 invalid values)")

    # 9. Verify operational peaks/outliers retained
    peak_occupancy_count = int((df["max_occupancy"] == 14).sum())
    peak_stay_count = int((df["avg_stay"] >= 13.0).sum())
    transformations.append(
        f"Retained operational peaks: {peak_occupancy_count} occurrences of max_occupancy=14, "
        f"{peak_stay_count} occurrences of avg_stay >= 13.0 days (no valid stress records dropped)"
    )

    # 10. Save cleaned copy without modifying original
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    cleaned_row_count = len(df)

    report = {
        "original_row_count": original_row_count,
        "cleaned_row_count": cleaned_row_count,
        "duplicates_removed": duplicate_count,
        "missing_values": total_missing,
        "missing_values_by_column": missing_by_col,
        "invalid_values_count": len(invalid_records),
        "invalid_values_details": invalid_records,
        "columns_retained": list(df.columns),
        "transformations_performed": transformations,
        "output_path": str(out_file.resolve()),
    }

    return report


if __name__ == "__main__":
    try:
        report = clean_dataset()
        print("--- CLEANING REPORT ---")
        for k, v in report.items():
            if k == "transformations_performed":
                print(f"{k}:")
                for t in v:
                    print(f"  - {t}")
            else:
                print(f"{k}: {v}")
        print("Cleaning completed successfully.")
    except Exception as e:
        print(f"Error during dataset cleaning: {e}", file=sys.stderr)
        sys.exit(1)

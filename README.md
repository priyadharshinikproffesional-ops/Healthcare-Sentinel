# Healthcare Sentinel: AI-Powered Hospital Operations Platform

Healthcare Sentinel is an AI-powered operational decision-support platform designed to monitor hospital capacity, predict patient demand surges, detect operational bottlenecks, and generate resource allocation recommendations across clinical departments.

---

## 1. System Architecture

Healthcare Sentinel adopts a modular, 3-tier operational intelligence architecture:

```mermaid
flowchart TD
    subgraph DataIngestion["1. Data Ingestion & Integrity Layer"]
        RAW["data/hospital_insights_summary.csv (Preserved Original)"]
        CLEAN["data/cleaned_healthcare_data.csv (208 records, 52 weeks)"]
        LOADER["backend/data_loader.py"]
    end

    subgraph FeatureStore["2. Operational Feature Engine"]
        FEAT["backend/features.py<br/>(staffing_gap, occupancy_pressure, admission_pressure, service trends)"]
        PREPROC["backend/preprocessing.py<br/>(temporal harmonics, deterministic one-hot dummies)"]
    end

    subgraph IntelligenceCore["3. AI & Analytical Processing Tier"]
        ML1["Demand Forecaster (Ridge Regression)<br/>Target: patients_admitted (t+1)"]
        ML2["Occupancy Predictor (Multivariate Ridge)<br/>Target: max_occupancy"]
        ML3["Anomaly Detector (Isolation Forest + Z-Scores)<br/>Target: Joint Operational Outliers"]
        RULE["Operational Risk Engine (0-100)<br/>Categories: LOW, MODERATE, HIGH, CRITICAL"]
        OPT["Resource Optimizer<br/>Constrained Inter-Departmental Float Allocation"]
    end

    subgraph DecisionLayer["4. Decision Support & Explanation Tier"]
        REC["backend/recommendations.py<br/>(Structured Directives: Staff Float, Bed Pacing, Quality Safeguards)"]
        EXP["AI Explanations: 'Why is this department flagged?'<br/>(Quantitative Feature-Level Attribution)"]
    end

    RAW --> CLEAN --> LOADER --> FEAT --> PREPROC
    PREPROC --> ML1
    PREPROC --> ML2
    FEAT --> ML3
    FEAT --> RULE
    ML1 --> OPT
    RULE --> OPT
    OPT --> REC
    RULE --> EXP
    FEAT --> EXP
```

---

## 2. Data Flow

1. **Ingestion & Validation**: `backend/data_loader.py` validates the 8 canonical fields (`week`, `service`, `patients_admitted`, `avg_stay`, `avg_satisfaction`, `max_occupancy`, `staff_count`, `recommended_staff`) ensuring 0 nulls, correct data types, and chronological integrity.
2. **Feature Enrichment**: `backend/features.py` computes operational pressures, ratios, and lags without data leakage.
3. **Model Execution**:
   - **Forecasting**: Predicts next week's patient admissions per department.
   - **Occupancy Prediction**: Estimates peak bed demand based on incoming volume and length of stay.
   - **Anomaly Detection**: Flags multidimensional operational spikes and quality anomalies.
4. **Risk Synthesis**: `backend/risk_engine.py` evaluates a 0–100 operational risk score with explicit point contributions.
5. **Optimization**: `backend/resource_optimizer.py` analyzes hospital-wide staffing gaps and suggests safe float transfers.
6. **Prescriptive Action**: `backend/recommendations.py` packages all findings into actionable clinical operations directives.

---

## 3. Models Used

| Model Component | Type / Algorithm | Target Variable | Rationale |
| :--- | :--- | :--- | :--- |
| **Demand Forecaster** | Ridge Regression ($\alpha=1.5$) | `patients_admitted` ($t+1$) | Prevents small-sample overfitting ($N=208$ total, 52/dept); stably weights autoregressive lags and seasonal Fourier terms. |
| **Occupancy Predictor** | Multivariate Ridge Regression | `max_occupancy` | Models physical queuing relationships ($r=0.672$ with `avg_stay`, $r=0.396$ with admissions) bounded to capacity ceiling (14). |
| **Anomaly Detector** | Isolation Forest + Z-Score attribution | Joint operational outliers | Efficiently isolates anomalous operational states (surges, bottlenecks) and provides factor-level clinical explanations. |
| **Risk Scoring Engine** | Multi-factor weighted score (0–100) | Operational Risk Tier | Transparent, auditable clinical operations scoring without black-box opacity. |
| **Resource Optimizer** | Constrained Float Allocation | Staff allocation directives | Conservatively reallocates available staff from low-stress units to surge units while preserving donor safety baselines. |

---

## 4. Key Operational Features

* `staffing_gap`: Surge tier requirement ($0.0$ for nominal Tier 1.0; $1.0$ for surge Tier 2.0).
* `occupancy_pressure`: Peak occupancy relative to 14-bed departmental ceiling (`max_occupancy / 14.0`).
* `admission_pressure`: Admission volume relative to departmental historical average.
* `patient_to_staff_ratio`: Patient load per assigned staff member (`patients_admitted / staff_count`).
* `bed_to_staff_ratio`: Bed care intensity per assigned staff member (`max_occupancy / staff_count`).
* `admission_trend`: Week-over-week difference in admissions (`patients_admitted - lag1`).
* `operational_pressure_indicator`: Normalized composite index $[0.0, 1.0]$ blending occupancy, volume, and staffing.

---

## 5. Evaluation Metrics & Results

Evaluation on held-out temporal test set (Weeks 41–52; 48 records):

| Pipeline Tier | Component | Metric | Score |
| :--- | :--- | :--- | :---: |
| **Machine Learning** | Demand Forecaster | Test MAE | **1.71 admissions** |
| | Demand Forecaster | Test RMSE | **2.09 admissions** |
| | Occupancy Predictor | Test R² | **0.55** |
| | Occupancy Predictor | Test MAE | **1.35 beds** |
| | Anomaly Detector | Anomaly Rate | **8.17% (17 / 208 events)** |
| **Rule-Based Engine** | Risk Engine | Mean Score | **60.3 / 100** |
| | Risk Engine | Category Breakdown | 15 Low, 108 Moderate, 85 High, 0 Critical |
| **Optimization** | Resource Optimizer | Internal Float Mitigations | **82.4%** of surge deficits resolved internally |

---

## 6. Important System Limitations

* **Weekly Aggregation**: The dataset records weekly departmental summaries. The system **does not** provide real-time/sub-second monitoring, individual patient telemetry, or bedside vital alarms.
* **No Medical Diagnosis or Treatment**: Healthcare Sentinel is purely an **operations, capacity, and workforce decision support system**. It does not perform clinical diagnosis, triage scoring, or medical treatment recommendations.
* **Aggregated Departmental Scope**: Operations are evaluated across 4 specific clinical departments (`ICU`, `emergency`, `general_medicine`, `surgery`) with a maximum observed capacity of 14 concurrent beds per service.

---

## 7. How to Run the Backend

### Prerequisites
* Python 3.10+
* Required packages: `pandas`, `numpy`, `scikit-learn`, `joblib`

### Running the Pipelines

1. **Clean the Raw Dataset**:
   ```bash
   python scripts/clean_data.py
   ```
2. **Train the ML Models**:
   ```bash
   python scripts/train_models.py
   ```
3. **Run Comprehensive Model Evaluation**:
   ```bash
   python scripts/evaluate_models.py
   ```
4. **Run the Automated Test Suite**:
   ```bash
   python -m unittest tests/test_backend.py
   ```

---

*Healthcare Sentinel Backend Architecture & Implementation — Operational Decision Support System.*

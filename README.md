# EngineAD V1

EngineAD is an experimental engine anomaly-detection system that analyzes
three vehicle datasets, extracts statistical features from principal
component signals, compares unsupervised anomaly models, and presents the
results through an interactive Streamlit dashboard.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset and Source Citation](#dataset-and-source-citation)
- [Project Architecture](#project-architecture)
- [Data Preprocessing](#data-preprocessing)
- [Feature Engineering](#feature-engineering)
- [Models](#models)
- [Experimental Setup](#experimental-setup)
- [Model Comparison and Results](#model-comparison-and-results)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Installation and Execution](#installation-and-execution)
- [Project Structure](#project-structure)

## Project Overview

EngineAD V1 detects anomalous engine operating behavior without relying on
anomalies for model training.

The project processes engine segments from Truck 1, Truck 2, and Truck 3.
Each segment is converted into 40 numerical features derived from eight
principal component signals, PC1 through PC8. Isolation Forest and One-Class
SVM are trained on normal operating segments and used to rank or classify
the remaining observations.

The generated reports contain model predictions, evaluation metrics,
confusion matrices, precision-recall curves, score distributions, and
vehicle drift analysis. A Streamlit dashboard provides an interactive view
of vehicle distributions, model performance, anomaly scores, and individual
segments.

## Problem Statement

Engine anomalies can indicate abnormal operating behavior, but anomaly labels
are often limited or unavailable. Traditional supervised classification
requires a sufficiently representative set of known anomalies.

This project addresses the problem using unsupervised and semi-supervised
learning:

- Train only on normal engine segments.
- Learn an expected operating boundary or isolation pattern.
- Identify segments that differ substantially from normal behavior.
- Compare model behavior across different vehicles.
- Evaluate whether the models generalize under vehicle-to-vehicle distribution
  shift.

## Dataset and Source Citation

### Local dataset

The project uses the following project-provided files:

```text
data/raw/truck_1-1.pickle
data/raw/truck_2-1.pickle
data/raw/truck_3-1.pickle
```

These files contain segmented engine observation data with principal
component values, vehicle identifiers, and labels. The project documentation
defines each segment as containing 300 observations.

### Dataset summary

| Vehicle | Total segments | Normal | Anomalous |
| --- | ---: | ---: | ---: |
| Truck 1 | 11,023 | 10,761 | 262 |
| Truck 2 | 21,690 | 17,508 | 4,182 |
| Truck 3 | 5,135 | 4,336 | 799 |
| **Total** | **37,848** | **32,605** | **7,243** |

### Source citation

> **Dataset source:** Project-provided EngineAD raw data files in
> `data/raw/`.

The repository does not currently record the original publisher, DOI, URL,
license, or formal citation for the EngineAD dataset. Add the official source
and citation here before publishing the project or paper:

```text
[Dataset authors]. "[Dataset title]." [Publisher or repository], [year].
URL: [official dataset URL]. DOI: [if available].
```

Only load pickle files obtained from a trusted source. Python pickle data can
execute code during deserialization and must not be loaded from untrusted
uploads.

## Project Architecture

```mermaid
flowchart LR
    A[Raw pickle files] --> B[Segment inspection]
    B --> C[Feature extraction]
    C --> D[Combined processed dataset]
    D --> E[StandardScaler]
    E --> F[Isolation Forest]
    E --> G[One-Class SVM]
    F --> H[Scores and predictions]
    G --> H
    H --> I[Vehicle and model evaluation]
    I --> J[Report images and CSV files]
    J --> K[Streamlit dashboard]
```

The main stages are:

1. Inspect the raw vehicle files and segment structure.
2. Extract five statistics for each PC1-PC8 signal.
3. Combine the three vehicles into a single feature dataset.
4. Fit scaling using normal Truck 1 segments only.
5. Train Isolation Forest and One-Class SVM.
6. Generate default-threshold and validation-tuned predictions.
7. Evaluate models within and across vehicles.
8. Display summaries and segment-level results in Streamlit.

## Data Preprocessing

The preprocessing pipeline:

- Preserves `vehicle_id`, `segment_index`, `label`, and
  `anomaly_fraction`.
- Identifies a segment as anomalous when at least one observation in the
  segment has label `1`.
- Removes metadata columns from model input features.
- Validates that no missing values, infinite values, constant features, or
  duplicate feature rows are present.
- Applies `StandardScaler` to the numerical features.
- Fits the scaler only on normal Truck 1 segments for the cross-vehicle
  validation experiment.
- Uses the same fitted scaler to transform Truck 2 and the remaining
  evaluation data.

The combined processed file is:

```text
data/processed/all_trucks_features.csv
```

## Feature Engineering

For every segment, the project extracts:

- Mean
- Standard deviation
- Minimum
- Maximum
- Median

These statistics are calculated for eight principal component signals:

```text
PC1_mean ... PC1_median
PC2_mean ... PC2_median
...
PC8_mean ... PC8_median
```

This produces:

```text
8 signals x 5 statistics = 40 model features
```

The feature matrix does not include raw observations or temporal order.
This makes the V1 baseline computationally simple, but it also means that
time-dependent patterns between or within segments are not modeled directly.

## Models

### Isolation Forest

Isolation Forest identifies anomalies by measuring how quickly random
partitions isolate an observation. It was configured with:

- 200 estimators
- Maximum 256 samples per tree
- `contamination="auto"`
- Random state `42`
- Parallel training with `n_jobs=-1`

An anomaly score is calculated as the negative decision function value so that
a larger score represents a more unusual segment.

### One-Class SVM

One-Class SVM learns a boundary around normal operating behavior using an RBF
kernel. It was configured with:

- RBF kernel
- `nu=0.05`
- `gamma="scale"`
- Cache size of 512 MB
- A maximum of 5,000 normal training samples

The training sample is selected randomly using seed `42`.

### Thresholding

For the default-threshold experiment, scores at or above zero are classified
as anomalous. The project also calculates a validation threshold from the
Truck 2 precision-recall curve that maximizes F1 score.

Tuning on validation labels is useful for threshold investigation, but it
does not provide an independent estimate of generalization performance.

## Experimental Setup

### Cross-vehicle validation

- **Training:** Normal Truck 1 segments
- **Validation:** All Truck 2 segments
- **Additional retrospective evaluation:** Truck 1 and Truck 3
- **Scaling:** Fitted only on the normal Truck 1 training set
- **Random seed:** 42

Truck 2 contains 21,690 segments: 17,508 normal and 4,182 anomalous.

### Reported metrics

The project compares:

- Accuracy
- Precision
- Recall
- F1 score
- Average precision
- Confusion-matrix counts
- Precision-recall curves
- Anomaly-score distributions
- Vehicle-to-vehicle drift

## Model Comparison and Results

### Truck 2 validation — default thresholds

| Model | Accuracy | Precision | Recall | F1 | Average Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 70.61% | 18.68% | 15.64% | 17.02% | 20.47% |
| One-Class SVM | 68.17% | 24.76% | 31.92% | 27.89% | 22.48% |

One-Class SVM is the leading V1 baseline in this validation experiment:

- Better precision
- Better recall
- Better F1 score
- Better average precision

### Validation-F1 threshold investigation

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest | 37.70% | 21.44% | 83.76% | 34.14% |
| One-Class SVM | 19.37% | 19.29% | 99.95% | 32.34% |

The tuned thresholds increase recall but reduce overall accuracy. This
demonstrates that threshold selection depends heavily on the desired operating
trade-off.

### Earlier Truck 3 evaluation

| Model | Accuracy | Precision | Recall | F1 | Average Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 68.65% | 12.07% | 16.15% | 13.81% | 14.16% |
| One-Class SVM | 73.69% | 13.00% | 12.14% | 12.56% | 14.31% |

### Vehicle drift

Normal-feature distributions differ across vehicles. The largest standardized
mean differences observed include:

| Feature | Maximum absolute standardized drift |
| --- | ---: |
| `PC4_mean` | 0.8181 |
| `PC4_median` | 0.6346 |
| `PC2_min` | 0.6225 |

This vehicle-to-vehicle shift is likely to affect cross-vehicle generalization,
although the analysis does not establish it as the only cause.

### Generated visualizations

The report directory contains:

- `reports/vehicle_drift_heatmap.png`
- `reports/top_vehicle_drift_features.png`
- `reports/validation_confusion_matrices.png`
- `reports/validation_precision_recall.png`
- `reports/validation_score_distributions.png`
- `reports/validation_model_metrics.png`
- `reports/anomaly_score_distributions.png`
- `reports/precision_recall_comparison.png`
- `reports/model_metric_comparison.png`

![Vehicle drift heatmap](reports/vehicle_drift_heatmap.png)

![Top vehicle drift features](reports/top_vehicle_drift_features.png)

## Dashboard Screenshots

Run the dashboard, open `http://127.0.0.1:8501`, and capture screenshots of
the sections below. Add the exported images to `docs/screenshots/` and replace
the placeholders.

### Dataset overview

```text
Add screenshot: docs/screenshots/dashboard_dataset_overview.png
```

### Vehicle and model comparison

```text
Add screenshot: docs/screenshots/dashboard_vehicle_comparison.png
```

### Anomaly score analysis

```text
Add screenshot: docs/screenshots/dashboard_score_analysis.png
```

### Individual segment inspection

```text
Add screenshot: docs/screenshots/dashboard_segment_inspection.png
```

The dashboard includes:

- Dataset and vehicle counts
- Normal versus anomalous segment charts
- All-vehicle model metric comparison
- Model prediction error counts
- Isolation Forest and One-Class SVM score distributions
- Vehicle-wide segment inspection
- Actual-label and model-prediction comparison

## Limitations

- Neither model achieves production-ready precision or recall.
- Both models generate false positives and miss anomalous segments.
- The 40-feature representation excludes raw temporal sequences.
- Normal and anomalous behavior may overlap significantly.
- Anomaly score scales are model-specific.
- Truck 2 threshold tuning uses validation labels and may overfit the threshold.
- Truck 1 in-sample scoring is not an unbiased test result.
- Vehicle distributions differ, limiting cross-vehicle generalization.
- The results are sensitive to scaling and model hyperparameters.
- The original dataset source and license are not recorded in this repository.
- The dashboard is for research and retrospective evaluation, not operational
  engine-fault diagnosis.

## Future Improvements

- Add temporal features from consecutive observations and segments.
- Create features for rate of change, trend, peaks, and spectral content.
- Perform true held-out testing on Truck 3 or additional vehicles.
- Use independent threshold-calibration data instead of tuned Truck 2 labels.
- Compare robust distance models, Autoencoders, LOF, and time-series detectors.
- Apply vehicle-specific calibration and domain adaptation.
- Investigate false positives and false negatives by segment.
- Add cross-validation and confidence intervals.
- Tune contamination, `nu`, `gamma`, and sample size systematically.
- Add data quality and model drift monitoring.
- Add exported dashboard screenshots and formal dataset documentation.
- Add automated tests for preprocessing and metric calculations.
- Add model cards and a formal experiment configuration file.

## Installation and Execution

### Requirements

- Windows
- Python 3.10 or 3.11
- Virtual environment support
- Streamlit
- pandas
- NumPy
- scikit-learn
- Matplotlib
- joblib

### 1. Create a virtual environment

From the project root:

```powershell
py -3.10 -m venv .venv
```

### 2. Activate it

```powershell
.\\.venv\\Scripts\\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn matplotlib joblib streamlit
```

### 4. Verify the environment

```powershell
python test_env.py
```

### 5. Extract and prepare features

Run the pipeline scripts from the project root:

```powershell
python src/extract_mulit_vechile_feat.py
python src/prepare_train_test.py
```

### 6. Train the individual models

```powershell
python src/train_isolation_forest.py
python src/train_one_class_svm.py
```

### 7. Compare models

```powershell
python src/compare_models.py
```

### 8. Run cross-vehicle validation

```powershell
python src/validate_models.py
python src/visualize_validation.py
python src/score_all_vehicles.py
python src/evaluation_all_vehicles.py
python src/analyze_vehicle_drift.py
```

### 9. Run the dashboard

```powershell
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

```text
http://127.0.0.1:8501
```

## Project Structure

```text
EngineAD_project/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   │   ├── truck_1-1.pickle
│   │   ├── truck_2-1.pickle
│   │   └── truck_3-1.pickle
│   └── processed/
├── docs/
│   └── models_evalutation.md
├── models/
├── reports/
├── src/
│   ├── extract_mulit_vechile_feat.py
│   ├── prepare_train_test.py
│   ├── train_isolation_forest.py
│   ├── train_one_class_svm.py
│   ├── validate_models.py
│   ├── score_all_vehicles.py
│   ├── evaluation_all_vehicles.py
│   ├── analyze_vehicle_drift.py
│   └── compare_models.py
├── test_env.py
└── README.md
```

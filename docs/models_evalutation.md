# Engine Anomaly Detection — Model Evaluation Report

## 1. Project Objective

The objective is to detect anomalous engine operating behaviour using
unsupervised machine learning.

The project uses statistical features extracted from eight principal
component signals (PC1–PC8).

Each segment contains 300 observations, representing five minutes
of engine operation.

## 2. Feature Engineering

Version 1 uses 40 statistical features.

For each of the eight principal components, the following statistics
were extracted:

- Mean
- Standard deviation
- Minimum
- Maximum
- Median

Total features: 8 × 5 = 40.

Label-related information and vehicle identifiers were excluded
from model inputs.

## 3. Models Evaluated

### Isolation Forest

An unsupervised anomaly detection algorithm that isolates unusual
observations through random partitioning.

Configuration:

- Estimators: 200
- Maximum samples: 256
- Random state: 42
- Contamination: auto

### One-Class SVM

An unsupervised novelty detection algorithm that learns the boundary
of normal operating behaviour.

Configuration:

- Kernel: RBF
- Nu: 0.05
- Gamma: scale
- Training sample: up to 5,000 normal segments

## 4. Evaluation Methodology

### Earlier cross-vehicle evaluation

Training:

- Normal segments from Truck 1 and Truck 2.

Evaluation:

- Truck 3.

### Separate validation experiment

Training:

- 10,761 normal segments from Truck 1.

Validation:

- 21,690 segments from Truck 2.
- 17,508 normal segments.
- 4,182 anomalous segments.

The StandardScaler was fitted using only normal Truck 1
training data and then applied to Truck 2.

The validation experiment evaluated both models using their
default decision thresholds.

## 5. Truck 2 Validation Results

| Metric            | Isolation Forest | One-Class SVM |
| ----------------- | ---------------: | ------------: |
| Accuracy          |           70.61% |        68.17% |
| Precision         |           18.68% |        24.76% |
| Recall            |           15.64% |        31.92% |
| F1-score          |           17.02% |        27.89% |
| Average Precision |           20.47% |        22.48% |

## 6. Earlier Truck 3 Evaluation Results

| Metric            | Isolation Forest | One-Class SVM |
| ----------------- | ---------------: | ------------: |
| Accuracy          |           68.65% |        73.69% |
| Precision         |           12.07% |        13.00% |
| Recall            |           16.15% |        12.14% |
| F1-score          |           13.81% |        12.56% |
| Average Precision |           14.16% |        14.31% |

These results are from earlier cross-vehicle evaluation experiments.
Truck 3 should not be described as a completely untouched test set.

## 7. Vehicle Distribution Analysis

Normal operating feature distributions differ between vehicles.

Some of the largest observed differences include:

- PC4_mean: maximum absolute standardized mean difference = 0.8181.
- PC4_median: maximum absolute standardized mean difference = 0.6346.
- PC2_min: maximum absolute standardized mean difference = 0.6225.

These results indicate potential vehicle-to-vehicle distribution shift.

Distribution shift may contribute to model performance differences,
but it has not been established as the sole cause.

## 8. Model Selection

One-Class SVM is selected as the leading baseline model for
the current V1 project.

Reasons:

- Higher precision on Truck 2.
- Higher recall on Truck 2.
- Higher F1-score on Truck 2.
- Slightly higher Average Precision.

Isolation Forest is retained as a comparison baseline.

Neither model is considered production-ready.

## 9. Limitations

- Both models produce substantial false positives.
- Both models miss a considerable proportion of actual anomalies.
- Anomaly score distributions and ranking performance indicate
  limited separation between normal and anomalous segments.
- Vehicle operating distributions differ.
- Threshold tuning on Truck 2 labels does not provide an
  independent unbiased performance estimate.
- The current V1 feature set does not explicitly model
  temporal patterns across consecutive segments.

## 10. Future Improvements

Possible future improvements include:

- Temporal feature engineering (V2).
- Vehicle-specific calibration.
- Additional anomaly detection algorithms.
- Improved threshold calibration.
- Further investigation of false-positive and false-negative cases.

## 11. Final Conclusion

The EngineAD V1 project successfully implements a complete
unsupervised anomaly detection pipeline, including data
investigation, feature extraction, model training, evaluation,
and cross-vehicle analysis.

One-Class SVM performs better than Isolation Forest in the
Truck 2 validation experiment, although both models have
significant detection limitations.

The current V1 system provides an experimental baseline
for further engine anomaly detection research.

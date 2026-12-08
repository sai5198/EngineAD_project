
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    precision_recall_curve
)


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "processed" / "all_trucks_features.csv"

REPORT_DIR = PROJECT_DIR / "reports"
MODEL_DIR = PROJECT_DIR / "models"

RANDOM_STATE = 42
SVM_SAMPLE_SIZE = 5000

METADATA = [
    "label",
    "anomaly_fraction",
    "vehicle_id",
    "segment_index"
]


# --------------------------------------------------
# 2. LOAD AND SPLIT DATA
# --------------------------------------------------

def load_data():

    print("\nLoading feature dataset...")

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        col for col in df.columns
        if col not in METADATA
    ]

    # Training: normal Truck 1 segments only.
    train_df = df[
        (df["vehicle_id"] == "truck 1") &
        (df["label"] == 0)
    ].copy()

    # Validation: all Truck 2 segments.
    validation_df = df[
        df["vehicle_id"] == "truck 2"
    ].copy()

    X_train_raw = train_df[feature_columns]
    X_val_raw = validation_df[feature_columns]

    y_val = validation_df["label"].astype(int)

    print("\nTRAINING DATA")
    print("Truck 1 normal segments:", len(train_df))

    print("\nVALIDATION DATA")
    print("Truck 2 segments:", len(validation_df))
    print("Normal:", int((y_val == 0).sum()))
    print("Anomalous:", int((y_val == 1).sum()))

    return (
        X_train_raw,
        X_val_raw,
        y_val,
        feature_columns,
        validation_df
    )


# --------------------------------------------------
# 3. SCALE DATA WITHOUT LEAKAGE
# --------------------------------------------------

def scale_data(X_train_raw, X_val_raw):

    print("\nScaling features...")

    scaler = StandardScaler()

    # Fit only on normal Truck 1 training data.
    X_train = scaler.fit_transform(X_train_raw)

    # Apply the same scaler to Truck 2.
    X_val = scaler.transform(X_val_raw)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    return X_train, X_val, scaler


# --------------------------------------------------
# 4. EVALUATION HELPER
# --------------------------------------------------

def evaluate_predictions(y_true, predictions, scores, model_name):

    print(f"\n{model_name}")
    print("=" * 50)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y_true, scores
        )
    }


# --------------------------------------------------
# 5. THRESHOLD INVESTIGATION
# --------------------------------------------------

def find_best_f1_threshold(y_true, scores):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores
    )

    if len(thresholds) == 0:
        raise ValueError("Could not calculate validation thresholds.")

    # precision and recall contain one more entry than thresholds.
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index])
    )


# --------------------------------------------------
# 6. TRAIN AND VALIDATE ISOLATION FOREST
# --------------------------------------------------

def run_isolation_forest(X_train, X_val, y_val):

    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train)

    # Higher score = more anomalous.
    scores = -model.decision_function(X_val)

    # Default model decision threshold.
    default_predictions = np.where(scores >= 0, 1, 0)

    default_metrics = evaluate_predictions(
        y_val,
        default_predictions,
        scores,
        "Isolation Forest - Default Threshold"
    )

    threshold, validation_f1 = find_best_f1_threshold(
        y_val,
        scores
    )

    tuned_predictions = np.where(scores >= threshold, 1, 0)

    tuned_metrics = evaluate_predictions(
        y_val,
        tuned_predictions,
        scores,
        "Isolation Forest - Validation F1 Threshold"
    )

    print("\nSelected validation threshold:", threshold)
    print("Best validation F1:", round(validation_f1, 4))

    return {
        "model": model,
        "scores": scores,
        "default_predictions": default_predictions,
        "tuned_predictions": tuned_predictions,
        "threshold": threshold,
        "metrics": [default_metrics, tuned_metrics]
    }


# --------------------------------------------------
# 7. TRAIN AND VALIDATE ONE-CLASS SVM
# --------------------------------------------------

def run_one_class_svm(X_train, X_val, y_val):

    print("\nPreparing One-Class SVM training sample...")

    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(SVM_SAMPLE_SIZE, len(X_train))

    sample_indices = rng.choice(
        len(X_train),
        size=sample_size,
        replace=False
    )

    X_train_sample = X_train[sample_indices]

    print("SVM training sample:", len(X_train_sample))

    model = OneClassSVM(
        kernel="rbf",
        nu=0.05,
        gamma="scale",
        cache_size=512
    )

    print("\nTraining One-Class SVM...")

    model.fit(X_train_sample)

    # Higher score = more anomalous.
    scores = -model.decision_function(X_val)

    # Default model decision threshold.
    default_predictions = np.where(scores >= 0, 1, 0)

    default_metrics = evaluate_predictions(
        y_val,
        default_predictions,
        scores,
        "One-Class SVM - Default Threshold"
    )

    threshold, validation_f1 = find_best_f1_threshold(
        y_val,
        scores
    )

    tuned_predictions = np.where(scores >= threshold, 1, 0)

    tuned_metrics = evaluate_predictions(
        y_val,
        tuned_predictions,
        scores,
        "One-Class SVM - Validation F1 Threshold"
    )

    print("\nSelected validation threshold:", threshold)
    print("Best validation F1:", round(validation_f1, 4))

    return {
        "model": model,
        "scores": scores,
        "default_predictions": default_predictions,
        "tuned_predictions": tuned_predictions,
        "threshold": threshold,
        "metrics": [default_metrics, tuned_metrics]
    }


# --------------------------------------------------
# 8. SAVE VALIDATION RESULTS
# --------------------------------------------------

def save_results(
    validation_df,
    y_val,
    if_result,
    svm_result,
    scaler
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = validation_df[
        ["vehicle_id", "segment_index", "label", "anomaly_fraction"]
    ].copy()

    results["if_score"] = if_result["scores"]
    results["if_default_prediction"] = (
        if_result["default_predictions"]
    )
    results["if_tuned_prediction"] = (
        if_result["tuned_predictions"]
    )

    results["svm_score"] = svm_result["scores"]
    results["svm_default_prediction"] = (
        svm_result["default_predictions"]
    )
    results["svm_tuned_prediction"] = (
        svm_result["tuned_predictions"]
    )

    predictions_file = (
        REPORT_DIR / "validation_predictions.csv"
    )

    results.to_csv(predictions_file, index=False)

    metrics_df = pd.DataFrame(
        if_result["metrics"] + svm_result["metrics"]
    )

    metrics_file = (
        REPORT_DIR / "validation_model_metrics.csv"
    )

    metrics_df.to_csv(metrics_file, index=False)

    # Keep validation models separate from existing baseline models.
    joblib.dump(
        if_result["model"],
        MODEL_DIR / "isolation_forest_validation.pkl"
    )

    joblib.dump(
        svm_result["model"],
        MODEL_DIR / "one_class_svm_validation.pkl"
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "validation_scaler.pkl"
    )

    print("\nSaved validation predictions:", predictions_file)
    print("Saved validation metrics:", metrics_file)
    print("\nValidation models and scaler saved.")

    print("\nFINAL VALIDATION METRICS")
    print("=" * 65)
    print(metrics_df.round(4).to_string(index=False))


# --------------------------------------------------
# 9. MAIN
# --------------------------------------------------

def main():

    print("\nENGINE ANOMALY DETECTION")
    print("MODEL VALIDATION EXPERIMENT")
    print("=" * 60)

    (
        X_train_raw,
        X_val_raw,
        y_val,
        feature_columns,
        validation_df
    ) = load_data()

    X_train, X_val, scaler = scale_data(
        X_train_raw,
        X_val_raw
    )

    if_result = run_isolation_forest(
        X_train,
        X_val,
        y_val
    )

    svm_result = run_one_class_svm(
        X_train,
        X_val,
        y_val
    )

    save_results(
        validation_df,
        y_val,
        if_result,
        svm_result,
        scaler
    )

    print("\nVALIDATION EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()

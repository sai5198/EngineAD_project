
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

TRAIN_FILE = DATA_DIR / "train_normal_scaled.csv"
TEST_FILE = DATA_DIR / "test_scaled.csv"

MODEL_FILE = MODEL_DIR / "one_class_svm.pkl"
PREDICTIONS_FILE = REPORT_DIR / "one_class_svm_predictions.csv"


def main():
    # 1. Load datasets
    print("Loading datasets...")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    metadata_columns = [
        "label",
        "vehicle_id",
        "segment_index",
        "anomaly_fraction"
    ]

    feature_columns = [
        col for col in train_df.columns
        if col not in metadata_columns
    ]

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]

    y_test = test_df["label"].astype(int)

    print("Original training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    # 2. Sample training data to control memory usage
    sample_size = min(5000, len(X_train))

    X_train_sample = X_train.sample(
        n=sample_size,
        random_state=42
    )

    print("\nTraining sample size:", len(X_train_sample))

    # 3. Create One-Class SVM
    print("\nBuilding One-Class SVM...")

    model = OneClassSVM(
        kernel="rbf",
        nu=0.05,
        gamma="scale",
        cache_size=512
    )

    # 4. Train using normal segments
    print("\nTraining model...")

    model.fit(X_train_sample)

    print("Training completed!")

    # 5. Predict on unseen Truck 3
    print("\nPredicting on Truck 3...")

    predictions = model.predict(X_test)

    # 1 = normal, -1 = anomaly
    predictions = np.where(predictions == -1, 1, 0)

    # Higher score means more unusual.
    anomaly_scores = -model.decision_function(X_test)

    # 6. Evaluate
    print("\nMODEL EVALUATION")
    print("=" * 45)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    average_precision = average_precision_score(
        y_test, anomaly_scores
    )

    print("\nKey Metrics:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Average Precision: {average_precision:.4f}")

    # 7. Save results
    results = test_df[
        ["vehicle_id", "segment_index", "label", "anomaly_fraction"]
    ].copy()

    results["prediction"] = predictions
    results["anomaly_score"] = anomaly_scores

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)
    results.to_csv(PREDICTIONS_FILE, index=False)

    print("\nModel saved:", MODEL_FILE)
    print("Predictions saved:", PREDICTIONS_FILE)


if __name__ == "__main__":
    main()

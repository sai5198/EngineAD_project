
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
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

MODEL_FILE = MODEL_DIR / "isolation_forest.pkl"
PREDICTIONS_FILE = REPORT_DIR / "isolation_forest_predictions.csv"


def main():
    # 1. Load prepared datasets
    print("Loading training and testing datasets...")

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

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    # 2. Build the Isolation Forest model
    print("\nBuilding Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    # 3. Train using normal engine segments only
    print("\nTraining model...")

    model.fit(X_train)

    print("Training completed!")

    # 4. Predict on unseen Truck 3
    print("\nPredicting anomalies on Truck 3...")

    predictions = model.predict(X_test)

    # Isolation Forest:
    #  1 = normal
    # -1 = anomaly
    predictions = np.where(predictions == -1, 1, 0)

    # 5. Generate anomaly scores
    # Higher score means more unusual.
    anomaly_scores = -model.decision_function(X_test)

    # 6. Evaluate model performance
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

    pr_auc = average_precision_score(
        y_test, anomaly_scores
    )

    print("\nKey Metrics:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    # 7. Save predictions for later analysis
    results = test_df[
        ["vehicle_id", "segment_index", "label", "anomaly_fraction"]
    ].copy()

    results["prediction"] = predictions
    results["anomaly_score"] = anomaly_scores

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(PREDICTIONS_FILE, index=False)
    joblib.dump(model, MODEL_FILE)

    print("\nSaved model:", MODEL_FILE)
    print("Saved predictions:", PREDICTIONS_FILE)


if __name__ == "__main__":
    main()

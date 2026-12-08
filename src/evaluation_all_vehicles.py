
import os
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# --------------------------------------------------
# 1. LOAD PREDICTIONS
# --------------------------------------------------

INPUT_PATH = "reports/all_vehicle_model_scores.csv"
OUTPUT_PATH = "reports/all_vehicle_evaluation_metrics.csv"

print("\nENGINE ANOMALY DETECTION")
print("ALL-VEHICLE MODEL EVALUATION")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)

print("Loaded dataset:", df.shape)

# --------------------------------------------------
# 2. EVALUATE EACH VEHICLE AND MODEL
# --------------------------------------------------

results = []

vehicles = sorted(df["vehicle_id"].unique())

models = [
    {
        "name": "Isolation Forest",
        "prediction": "if_prediction",
        "score": "if_score"
    },
    {
        "name": "One-Class SVM",
        "prediction": "svm_prediction",
        "score": "svm_score"
    }
]

for vehicle in vehicles:

    vehicle_data = df[
        df["vehicle_id"] == vehicle
    ]

    y_true = vehicle_data["label"]

    print(f"\n{vehicle.upper()}")
    print("-" * 50)

    for model in models:

        y_pred = vehicle_data[model["prediction"]]
        scores = vehicle_data[model["score"]]

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        accuracy = accuracy_score(y_true, y_pred)

        precision = precision_score(
            y_true, y_pred, zero_division=0
        )

        recall = recall_score(
            y_true, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_true, y_pred, zero_division=0
        )

        ap = average_precision_score(
            y_true, scores
        )

        predicted_anomaly_rate = y_pred.mean()
        actual_anomaly_rate = y_true.mean()

        results.append({
            "Vehicle": vehicle,
            "Model": model["name"],
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Average Precision": ap,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "Predicted Anomalies": int(y_pred.sum()),
            "Actual Anomalies": int(y_true.sum()),
            "Predicted Anomaly Rate": predicted_anomaly_rate,
            "Actual Anomaly Rate": actual_anomaly_rate
        })

        print(f"\nModel: {model['name']}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"Average Precision: {ap:.4f}")

        print("\nConfusion Matrix Counts:")
        print("True Positives:", tp)
        print("False Positives:", fp)
        print("True Negatives:", tn)
        print("False Negatives:", fn)

# --------------------------------------------------
# 3. SAVE RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(results)

os.makedirs("reports", exist_ok=True)

metrics_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 60)
print("ALL-VEHICLE EVALUATION SUMMARY")
print("=" * 60)

display_columns = [
    "Vehicle",
    "Model",
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

print(
    metrics_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nSaved evaluation metrics:", OUTPUT_PATH)

print("\nALL-VEHICLE EVALUATION COMPLETED!")

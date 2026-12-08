
import os
import joblib
import pandas as pd

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATA_PATH = "data/processed/all_trucks_features.csv"

IF_MODEL_PATH = "models/isolation_forest_validation.pkl"
SVM_MODEL_PATH = "models/one_class_svm_validation.pkl"
SCALER_PATH = "models/validation_scaler.pkl"

OUTPUT_PATH = "reports/all_vehicle_model_scores.csv"

print("\nENGINE ANOMALY DETECTION")
print("ALL-VEHICLE MODEL SCORING")
print("=" * 55)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading feature dataset...")

df = pd.read_csv(DATA_PATH)

metadata_columns = [
    "label",
    "anomaly_fraction",
    "vehicle_id",
    "segment_index"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

X = df[feature_columns]

print("Dataset shape:", df.shape)
print("Feature count:", len(feature_columns))

# --------------------------------------------------
# 3. LOAD SAVED MODELS
# --------------------------------------------------

print("\nLoading trained models and scaler...")

scaler = joblib.load(SCALER_PATH)
if_model = joblib.load(IF_MODEL_PATH)
svm_model = joblib.load(SVM_MODEL_PATH)

# --------------------------------------------------
# 4. SCALE FEATURES
# --------------------------------------------------

print("\nScaling all vehicle features...")

X_scaled = scaler.transform(X)

print("Scaling completed.")

# --------------------------------------------------
# 5. ISOLATION FOREST PREDICTIONS
# --------------------------------------------------

print("\nScoring with Isolation Forest...")

if_scores = -if_model.decision_function(X_scaled)

if_predictions = (if_scores >= 0).astype(int)

# --------------------------------------------------
# 6. ONE-CLASS SVM PREDICTIONS
# --------------------------------------------------

print("\nScoring with One-Class SVM...")

svm_scores = -svm_model.decision_function(X_scaled)

svm_predictions = (svm_scores >= 0).astype(int)

# --------------------------------------------------
# 7. BUILD RESULTS
# --------------------------------------------------

results = df[
    ["vehicle_id", "segment_index", "label"]
].copy()

results["if_score"] = if_scores
results["if_prediction"] = if_predictions

results["svm_score"] = svm_scores
results["svm_prediction"] = svm_predictions

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

results.to_csv(OUTPUT_PATH, index=False)

print("\nSaved:", OUTPUT_PATH)

# --------------------------------------------------
# 9. VEHICLE-WISE SUMMARY
# --------------------------------------------------

print("\nVEHICLE-WISE PREDICTION SUMMARY")
print("=" * 65)

for vehicle in sorted(results["vehicle_id"].unique()):

    vehicle_data = results[
        results["vehicle_id"] == vehicle
    ]

    print(f"\n{vehicle.upper()}")

    print("Total segments:", len(vehicle_data))

    print(
        "Isolation Forest predicted anomalies:",
        int(vehicle_data["if_prediction"].sum())
    )

    print(
        "One-Class SVM predicted anomalies:",
        int(vehicle_data["svm_prediction"].sum())
    )

    print(
        "Actual anomalous segments (for retrospective evaluation):",
        int(vehicle_data["label"].sum())
    )

print("\nALL-VEHICLE SCORING COMPLETED!")

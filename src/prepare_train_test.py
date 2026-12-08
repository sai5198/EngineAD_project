
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "all_trucks_features.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# Vehicle-based split
TRAIN_VEHICLES = ["truck 1", "truck 2"]
TEST_VEHICLE = "truck 3"

METADATA_COLUMNS = [
    "label",
    "vehicle_id",
    "segment_index",
    "anomaly_fraction"
]


def main():
    print("Loading combined dataset...")

    df = pd.read_csv(INPUT_FILE)

    # Separate training and testing vehicles.
    train_df = df[
        df["vehicle_id"].isin(TRAIN_VEHICLES)
    ].copy()

    test_df = df[
        df["vehicle_id"] == TEST_VEHICLE
    ].copy()

    if len(train_df) + len(test_df) != len(df):
        raise ValueError("Some vehicles are missing from the split.")

    # Separate normal training segments.
    train_normal = train_df[
        train_df["label"] == 0
    ].copy()

    # Exclude labels and metadata from model inputs.
    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    X_train_normal = train_normal[feature_columns]
    X_train_all = train_df[feature_columns]
    X_test = test_df[feature_columns]

    print("\nTraining vehicles:", TRAIN_VEHICLES)
    print("Testing vehicle:", TEST_VEHICLE)

    print("\nTraining segments:", len(train_df))
    print("Normal training segments:", len(train_normal))
    print("Testing segments:", len(test_df))

    print("\nFitting scaler on normal training data only...")

    scaler = StandardScaler()
    scaler.fit(X_train_normal)

    # Transform using the same fitted scaler.
    X_train_normal_scaled = scaler.transform(X_train_normal)
    X_train_all_scaled = scaler.transform(X_train_all)
    X_test_scaled = scaler.transform(X_test)

    def build_output(X_scaled, original_df):
        output = pd.DataFrame(
            X_scaled,
            columns=feature_columns,
            index=original_df.index
        )

        for column in METADATA_COLUMNS:
            output[column] = original_df[column].values

        return output

    train_normal_output = build_output(
        X_train_normal_scaled, train_normal
    )

    train_all_output = build_output(
        X_train_all_scaled, train_df
    )

    test_output = build_output(
        X_test_scaled, test_df
    )

    # Save prepared datasets.
    train_normal_output.to_csv(
        OUTPUT_DIR / "train_normal_scaled.csv",
        index=False
    )

    train_all_output.to_csv(
        OUTPUT_DIR / "train_all_scaled.csv",
        index=False
    )

    test_output.to_csv(
        OUTPUT_DIR / "test_scaled.csv",
        index=False
    )

    print("\nPreparation completed!")

    print("\nSaved datasets:")
    print("1. train_normal_scaled.csv")
    print("2. train_all_scaled.csv")
    print("3. test_scaled.csv")

    print("\nTraining normal label distribution:")
    print(train_normal_output["label"].value_counts())

    print("\nTesting label distribution:")
    print(test_output["label"].value_counts())

    print("\nFeature count:", len(feature_columns))
    print("Training normal shape:", X_train_normal_scaled.shape)
    print("Testing shape:", X_test_scaled.shape)

    print("\nAll datasets saved successfully!")


if __name__ == "__main__":
    main()

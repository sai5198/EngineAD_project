
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "truck_1_features.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "truck_1_scaled.csv"
)


def main():
    print("Loading feature dataset...")

    df = pd.read_csv(INPUT_FILE)

    # Keep labels and vehicle IDs separate.
    feature_columns = [
        col for col in df.columns
        if col not in ["label", "vehicle_id"]
    ]

    X = df[feature_columns]

    print("Original feature shape:", X.shape)

    # Scale the numerical features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scaled_df = pd.DataFrame(
        X_scaled,
        columns=feature_columns
    )

    # Restore the original labels and vehicle IDs.
    scaled_df["label"] = df["label"].values
    scaled_df["vehicle_id"] = df["vehicle_id"].values

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    scaled_df.to_csv(OUTPUT_FILE, index=False)

    print("\nScaling completed!")
    print("Scaled dataset shape:", scaled_df.shape)

    print("\nFeature means:")
    print(scaled_df[feature_columns].mean().round(3))

    print("\nFeature standard deviations:")
    print(
        scaled_df[feature_columns]
        .std(ddof=0)
        .round(3)
    )

    print("\nLabel distribution:")
    print(scaled_df["label"].value_counts())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

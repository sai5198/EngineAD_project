
import pickle
import gc
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "all_trucks_features.csv"
)

FILES = [
    RAW_DIR / "truck_1-1.pickle",
    RAW_DIR / "truck_2-1.pickle",
    RAW_DIR / "truck_3-1.pickle",
]


def extract_segment_features(segment):
    features = {}

    for i in range(1, 9):
        component = f"PC{i}"
        values = segment[component].to_numpy()

        features[f"{component}_mean"] = np.mean(values)
        features[f"{component}_std"] = np.std(values)
        features[f"{component}_min"] = np.min(values)
        features[f"{component}_max"] = np.max(values)
        features[f"{component}_median"] = np.median(values)

    return features


def main():
    all_features = []

    for file_path in FILES:
        print("\nLoading:", file_path.name)

        with open(file_path, "rb") as file:
            dataset = pickle.load(file)

        print("Total segments:", len(dataset))

        for index, segment in enumerate(dataset):
            features = extract_segment_features(segment)

            labels = segment["label"].to_numpy()

            # A segment is anomalous if any observation is anomalous.
            features["label"] = int(np.any(labels == 1))

            # Keep this for analysis, not model training.
            features["anomaly_fraction"] = np.mean(labels == 1)

            features["vehicle_id"] = segment["vehicle_id"].iloc[0]
            features["segment_index"] = index

            all_features.append(features)

        print("Completed:", file_path.name)

        del dataset
        gc.collect()

    feature_df = pd.DataFrame(all_features)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 50)
    print("MULTI-VEHICLE FEATURE EXTRACTION COMPLETE")
    print("=" * 50)

    print("Dataset shape:", feature_df.shape)

    print("\nVehicle distribution:")
    print(feature_df["vehicle_id"].value_counts())

    print("\nLabel distribution:")
    print(feature_df["label"].value_counts())

    print("\nAnomaly distribution by vehicle:")
    print(
        pd.crosstab(
            feature_df["vehicle_id"],
            feature_df["label"]
        )
    )

    print("\nMissing values:", feature_df.isnull().sum().sum())
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

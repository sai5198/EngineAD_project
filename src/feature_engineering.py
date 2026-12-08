
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "raw" / "truck_1-1.pickle"

OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "truck_1_features.csv"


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

    print("Loading dataset...")

    with open(DATA_FILE, "rb") as file:
        dataset = pickle.load(file)

    print("Total segments:", len(dataset))

    all_features = []

    for index, segment in enumerate(dataset):

        features = extract_segment_features(segment)

        # Preserve the segment's original label
        features["label"] = int(segment["label"].iloc[0])

        # Preserve vehicle information
        features["vehicle_id"] = segment["vehicle_id"].iloc[0]

        all_features.append(features)

        if (index + 1) % 1000 == 0:
            print(f"Processed {index + 1} segments")

    # Convert extracted features into a DataFrame
    feature_df = pd.DataFrame(all_features)

    # Create output directory if it doesn't exist
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save the processed dataset
    feature_df.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature extraction completed!")

    print("Dataset shape:", feature_df.shape)

    print("\nLabel distribution:")
    print(feature_df["label"].value_counts())

    print("\nMissing values:")
    print(feature_df.isnull().sum().sum())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

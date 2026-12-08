
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "truck_1_features.csv"
)


def main():

    print("Loading processed dataset...")

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        column for column in df.columns
        if column not in ["label", "vehicle_id"]
    ]

    print("\n1. Dataset information")
    print("----------------------")
    print("Shape:", df.shape)
    print("Feature count:", len(feature_columns))

    print("\n2. Missing values")
    print("-----------------")
    print(df.isnull().sum().sum())

    print("\n3. Infinite values")
    print("------------------")

    feature_array = df[feature_columns].to_numpy()

    print("Total infinite values:",
          np.isinf(feature_array).sum())

    print("\n4. Constant features")
    print("--------------------")

    constant_features = [
        col for col in feature_columns
        if df[col].nunique() <= 1
    ]

    if constant_features:
        print(constant_features)
    else:
        print("No constant features found.")

    print("\n5. Duplicate feature rows")
    print("-------------------------")

    duplicates = df.duplicated(
        subset=feature_columns
    ).sum()

    print("Duplicate rows:", duplicates)

    print("\n6. Feature statistics")
    print("---------------------")

    print(
        df[feature_columns]
        .describe()
        .round(3)
        .to_string()
    )

    print("\n7. Feature averages by class")
    print("-----------------------------")

    class_means = df.groupby("label")[feature_columns].mean()

    print(class_means.round(3).to_string())

    print("\nValidation completed!")


if __name__ == "__main__":
    main()

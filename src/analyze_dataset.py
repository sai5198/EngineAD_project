import pickle
from pathlib import Path
import pandas as pd

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "raw" / "truck_1-1.pickle"


def main():
    print("loading dataset from:", DATA_FILE)
    with open(DATA_FILE, "rb") as f:
        dataset = pickle.load(f)
    print("dataset loaded")
    print("Total segments:", len(dataset))

    # Combine all segments into a single DataFrame.
    combined_df = pd.concat(dataset, ignore_index=True)
    print("Combined DataFrame shape:", combined_df.shape)

    print("\n---vehicle info---")
    print(combined_df["vehicle_id"].value_counts())
    print("\n---label distribution--- ")
    print(combined_df["label"].value_counts())
    print("\n---label percentage---")
    print(combined_df["label"].value_counts(normalize=True) * 100)
    print("\n---missing values---")
    print(combined_df.isnull().sum())
    print("\n--- Feature statistics ---")
    print(combined_df.describe())

if __name__ == "__main__":
    main()
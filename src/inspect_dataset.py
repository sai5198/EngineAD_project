
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# First vehicle dataset
DATA_FILE = PROJECT_DIR / "data" / "raw" / "truck_1-1.pickle"


def inspect_object(obj, name="dataset", depth=0):
    """Inspect common Python data structures without dumping all data."""

    indent = "  " * depth
  
    print(f"\n{indent}--- {name} ---")
    print(f"{indent}Type: {type(obj)}")

    if isinstance(obj, pd.DataFrame):
        print(f"{indent}Shape: {obj.shape}")
        print(f"{indent}Columns: {list(obj.columns)}")
        print(f"{indent}Data types:\n{obj.dtypes}")
        print(f"{indent}Memory: {obj.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        print(f"{indent}First 5 rows:\n{obj.head()}")

        print(f"\n{indent}Missing values:\n{obj.isnull().sum()}")

    elif isinstance(obj, pd.Series):
        print(f"{indent}Shape: {obj.shape}")
        print(f"{indent}Data type: {obj.dtype}")
        print(f"{indent}First 5 values:\n{obj.head()}")

    elif isinstance(obj, np.ndarray):
        print(f"{indent}Shape: {obj.shape}")
        print(f"{indent}Data type: {obj.dtype}")
        print(f"{indent}Memory: {obj.nbytes / 1024**2:.2f} MB")
        print(f"{indent}First values:\n{obj.flatten()[:10]}")

    elif isinstance(obj, dict):
        print(f"{indent}Number of keys: {len(obj)}")
        print(f"{indent}Keys: {list(obj.keys())[:30]}")

        for key, value in list(obj.items())[:10]:
            if depth < 2:
                inspect_object(value, str(key), depth + 1)

    elif isinstance(obj, (list, tuple)):
        print(f"{indent}Length: {len(obj)}")

        if len(obj) > 0:
            inspect_object(obj[0], "first element", depth + 1)

    else:
        print(f"{indent}Value: {str(obj)[:300]}")


def main():
    print("=" * 55)
    print("ENGINEAD - DATASET INSPECTION")
    print("=" * 55)

    if not DATA_FILE.exists():
        print("\nDataset file not found!")
        print(f"Expected location: {DATA_FILE}")
        print("Check whether you downloaded truck_1-1.pickle.")
        return

    print(f"\nLoading: {DATA_FILE.name}")
    print(f"File size: {DATA_FILE.stat().st_size / 1024**2:.2f} MB")

    print("\nLoading pickle file...")

    # Only load pickle files obtained from the trusted official source.
    with DATA_FILE.open("rb") as file:
        dataset = pickle.load(file)

    print("\nDataset loaded successfully!")

    inspect_object(dataset)

    print("\n" + "=" * 55)
    print("INSPECTION COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()

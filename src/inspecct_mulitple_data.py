
import pickle
import gc
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

FILES = [
    RAW_DIR / "truck_1-1.pickle",
    RAW_DIR / "truck_2-1.pickle",
    RAW_DIR / "truck_3-1.pickle",
]


def inspect_vehicle(file_path):
    print("\n" + "=" * 55)
    print("INSPECTING:", file_path.name)
    print("=" * 55)

    if not file_path.exists():
        print("File not found!")
        return

    with open(file_path, "rb") as file:
        dataset = pickle.load(file)

    print("Total segments:", len(dataset))

    label_counts = Counter()
    vehicle_ids = set()
    segment_lengths = Counter()
    inconsistent_segments = 0
    missing_values = 0
    reference_columns = None
    column_mismatch = False

    for segment in dataset:
        segment_lengths[len(segment)] += 1

        if reference_columns is None:
            reference_columns = list(segment.columns)
        elif list(segment.columns) != reference_columns:
            column_mismatch = True

        labels = segment["label"].unique()

        if len(labels) != 1:
            inconsistent_segments += 1
        else:
            label_counts[int(labels[0])] += 1

        vehicle_ids.update(segment["vehicle_id"].unique())

        if segment.isnull().values.any():
            missing_values += 1

    print("Segment lengths:", segment_lengths)
    print("Columns:", reference_columns)
    print("Vehicle IDs:", vehicle_ids)
    print("Normal segments:", label_counts[0])
    print("Anomalous segments:", label_counts[1])
    print("Inconsistent segments:", inconsistent_segments)
    print("Segments with missing values:", missing_values)
    print("Column mismatch:", column_mismatch)

    del dataset
    gc.collect()


def main():
    for file_path in FILES:
        inspect_vehicle(file_path)


if __name__ == "__main__":
    main()

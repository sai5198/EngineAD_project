import pickle
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

FILES = [
    RAW_DIR / "truck_2-1.pickle",
    RAW_DIR / "truck_3-1.pickle",
]


def inspect_mixed_segments(file_path):
    print("\n" + "=" * 55)
    print("VEHICLE:", file_path.name)
    print("=" * 55)

    if not file_path.exists():
        print(f"\nDataset file not found: {file_path}")
        return

    with file_path.open("rb") as file:
        dataset = pickle.load(file)

    mixed_count = 0
    anomaly_counts = Counter()

    for index, segment in enumerate(dataset):
        labels = segment["label"].to_numpy()
        unique_labels = set(labels)

        if len(unique_labels) > 1:
            mixed_count += 1

            counts = Counter(labels)
            anomaly_positions = [
                i for i, value in enumerate(labels)
                if value == 1
            ]

            anomaly_counts.update(counts)

            print(f"\nSegment index: {index}")
            print("Label counts:", dict(counts))
            print("Anomaly observations:", len(anomaly_positions))
            if anomaly_positions:
                print("First anomaly position:", anomaly_positions[0])
                print("Last anomaly position:", anomaly_positions[-1])

    print("\nTotal mixed segments:", mixed_count)
    print("Mixed-segment label counts:", dict(anomaly_counts))


def main():
    for file_path in FILES:
        inspect_mixed_segments(file_path)


if __name__ == "__main__":
    main()

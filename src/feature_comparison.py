
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "raw" / "truck_1-1.pickle"


def main():

    print("Loading dataset...")

    with open(DATA_FILE, "rb") as file:
        dataset = pickle.load(file)

    # Sample segments to reduce memory usage
    normal_segments = []
    anomaly_segments = []

    for segment in dataset:

        label = segment["label"].iloc[0]

        if label == 0 and len(normal_segments) < 200:
            normal_segments.append(segment)

        elif label == 1 and len(anomaly_segments) < 200:
            anomaly_segments.append(segment)

        if len(normal_segments) == 200 and len(anomaly_segments) == 200:
            break

    df = pd.concat(
        normal_segments + anomaly_segments,
        ignore_index=True
    )

    features = [f"PC{i}" for i in range(1, 9)]

    fig, axes = plt.subplots(4, 2, figsize=(14, 14))

    for i, ax in enumerate(axes.flat):

        df.boxplot(
            column=features[i],
            by="label",
            ax=ax
        )

        ax.set_title(features[i])
        ax.set_xlabel("0 = Normal, 1 = Anomaly")

    plt.suptitle("Feature Distribution Comparison")
    plt.tight_layout()

    output = PROJECT_DIR / "reports" / "feature_comparison.png"
    plt.savefig(output, dpi=150)

    print("Chart saved:", output)

    plt.show()


if __name__ == "__main__":
    main()

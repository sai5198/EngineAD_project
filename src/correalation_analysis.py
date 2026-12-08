
import pickle
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "raw" / "truck_1-1.pickle"


def main():
    print("Loading dataset...")

    with open(DATA_FILE, "rb") as file:
        dataset = pickle.load(file)

    # Select segments at regular intervals throughout the dataset
    step = max(1, len(dataset) // 500)
    sampled_segments = dataset[::step][:500]

    df = pd.concat(sampled_segments, ignore_index=True)

    features = [f"PC{i}" for i in range(1, 9)]

    correlation = df[features].corr()

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f"
    )

    plt.title("Principal Component Correlation - Representative Sample")
    plt.tight_layout()

    output = PROJECT_DIR / "reports" / "correlation_analysis.png"
    output.parent.mkdir(exist_ok=True)

    plt.savefig(output, dpi=150)
    print("Saved:", output)

    plt.show()


if __name__ == "__main__":
    main()

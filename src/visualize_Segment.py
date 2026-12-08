
import pickle
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "raw" / "truck_1-1.pickle"


def main():

    print("Loading EngineAD dataset...")

    with open(DATA_FILE, "rb") as file:
        dataset = pickle.load(file)

    normal_segment = None
    anomaly_segment = None

    # Find one segment of each type
    for index, segment in enumerate(dataset):

        label = segment["label"].iloc[0]

        if label == 0 and normal_segment is None:
            normal_segment = (index, segment)

        elif label == 1 and anomaly_segment is None:
            anomaly_segment = (index, segment)

        if normal_segment is not None and anomaly_segment is not None:
            break

    print("Normal segment:", normal_segment[0])
    print("Anomaly segment:", anomaly_segment[0])

    features = [f"PC{i}" for i in range(1, 9)]

    fig, axes = plt.subplots(4, 2, figsize=(15, 12))

    for i, ax in enumerate(axes.flat):

        feature = features[i]

        ax.plot(
            normal_segment[1][feature].values,
            label="Normal",
            linewidth=1.2
        )

        ax.plot(
            anomaly_segment[1][feature].values,
            label="Anomaly",
            linewidth=1.2
        )

        ax.set_title(feature)
        ax.set_xlabel("Observation index")
        ax.set_ylabel("Component value")
        ax.legend()

    plt.suptitle(
        "EngineAD - Normal vs Anomalous Behaviour",
        fontsize=16
    )

    plt.tight_layout()

    output = PROJECT_DIR / "reports" / "normal_vs_anomaly.png"
    output.parent.mkdir(exist_ok=True)

    plt.savefig(output, dpi=150)
    print("Chart saved to:", output)

    plt.show()


if __name__ == "__main__":
    main()

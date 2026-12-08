import pickle
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / 'data'
RESULTS_DIR = PROJECT_DIR / 'results'

def main():
    print("Loading dataset from:", DATA_DIR / "raw" / "truck_1-1.pickle")
    with open(DATA_DIR / "raw" / "truck_1-1.pickle", "rb") as f:
        dataset = pickle.load(f)
    normal_segments = 0
    anomaly_segments = 0
    mixed_segments = 0

    for i, segment in enumerate(dataset):
        labels = segment['label'].unique()
        if len(labels) > 1:
            mixed_segments += 1
        elif labels[0] == 0:
            normal_segments += 1
        elif labels[0] == 1:
            anomaly_segments += 1
    print("\n------SEGMENT ANALYSIS------")
    print(f"Normal segments: {normal_segments}")
    print(f"Abnormal segments: {anomaly_segments}")
    print(f"Mixed segments: {mixed_segments}")
    print(f"Anomaly segments: {anomaly_segments}")
    print("----------------------------")

    print("total observations:", sum(len(segment) for segment in dataset))
    print("total segments:", len(dataset))
    print("total anomaly segments:", anomaly_segments)
if __name__ == "__main__":
    main()  


from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR / "data" / "processed" / "all_trucks_features.csv"
)

REPORT_DIR = PROJECT_DIR / "reports"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    print("Loading multi-vehicle feature dataset...")
    df = pd.read_csv(DATA_FILE)
    print("\nActual vehicle IDs:")
    print(df["vehicle_id"].unique())

    print("\nVehicle ID data type:")
    print(df["vehicle_id"].dtype)

    print("\nVehicle ID counts:")
    print(df["vehicle_id"].value_counts())

    print("Dataset shape:", df.shape)

    # Keep normal segments only.
    normal_df = df[df["label"] == 0].copy()

    print("\nNormal segment distribution:")
    print(normal_df["vehicle_id"].value_counts())

    # Identify the 40 feature columns.
    metadata = [
        "label",
        "anomaly_fraction",
        "vehicle_id",
        "segment_index"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in metadata
    ]

    print("\nNumber of features:", len(feature_columns))

    return normal_df, feature_columns


# --------------------------------------------------
# 3. CALCULATE STANDARDIZED MEAN DIFFERENCES
# --------------------------------------------------

def calculate_drift(normal_df, feature_columns):

    print("\nCalculating vehicle differences...")

    vehicles = ["truck 1", "truck 2", "truck 3"]

    comparisons = [
        ("truck 1", "truck 2"),
        ("truck 1", "truck 3"),
        ("truck 2", "truck 3")
    ]

    drift_results = []

    for feature in feature_columns:

        row = {"feature": feature}

        for vehicle_a, vehicle_b in comparisons:

            group_a = normal_df.loc[
                normal_df["vehicle_id"] == vehicle_a,
                feature
            ].dropna()

            group_b = normal_df.loc[
                normal_df["vehicle_id"] == vehicle_b,
                feature
            ].dropna()

            mean_a = group_a.mean()
            mean_b = group_b.mean()

            std_a = group_a.std()
            std_b = group_b.std()

            n_a = len(group_a)
            n_b = len(group_b)

            # Pooled standard deviation.
            pooled_std = np.sqrt(
                (
                    (n_a - 1) * std_a**2
                    + (n_b - 1) * std_b**2
                )
                / (n_a + n_b - 2)
            )

            if pooled_std == 0 or np.isnan(pooled_std):
                effect_size = np.nan
            else:
                effect_size = (mean_b - mean_a) / pooled_std

            comparison_name = (
                f"{vehicle_a}_vs_{vehicle_b}"
            )

            row[comparison_name] = effect_size

        drift_results.append(row)

    drift_df = pd.DataFrame(drift_results)

    # Largest absolute differences across comparisons.
    comparison_columns = [
        "truck 1_vs_truck 2",
        "truck 1_vs_truck 3",
        "truck 2_vs_truck 3"
    ]

    drift_df["max_absolute_drift"] = (
        drift_df[comparison_columns].abs().max(axis=1)
    )

    drift_df = drift_df.sort_values(
        "max_absolute_drift",
        ascending=False
    )

    return drift_df


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

def save_results(drift_df):

    output = REPORT_DIR / "vehicle_drift_effect_sizes.csv"

    drift_df.to_csv(output, index=False)

    print("\nSaved:", output)

    
    comparison_columns = [
        "truck 1_vs_truck 2",
        "truck 1_vs_truck 3",
        "truck 2_vs_truck 3"
    ]

    print("\nTOP 10 VEHICLE DRIFT FEATURES")
    print("=" * 70)

    print(
        drift_df[
            ["feature"] + comparison_columns
            + ["max_absolute_drift"]
        ].head(10).round(4).to_string(index=False)
    )



# --------------------------------------------------
# 5. VEHICLE DRIFT HEATMAP
# --------------------------------------------------

def plot_drift_heatmap(drift_df):

    comparison_columns = [
        "truck 1_vs_truck 2",
        "truck 1_vs_truck 3",
        "truck 2_vs_truck 3"
    ]
    display_names = [
        "Truck 1 vs Truck 2",
        "Truck 1 vs Truck 3",
        "Truck 2 vs Truck 3"
    ]

    values = drift_df.set_index("feature")[
        comparison_columns
    ]

    fig, ax = plt.subplots(figsize=(10, 14))

    image = ax.imshow(
        values.values,
        aspect="auto",
        cmap="coolwarm",
        vmin=-2,
        vmax=2
    )

    ax.set_xticks(range(len(comparison_columns)))
    ax.set_xticklabels(display_names, rotation=20)

    ax.set_yticks(range(len(values.index)))
    ax.set_yticklabels(values.index)

    ax.set_title("Normal Operating Feature Differences Across Trucks")

    fig.colorbar(
        image,
        ax=ax,
        label="Standardized Mean Difference"
    )

    plt.tight_layout()

    output = REPORT_DIR / "vehicle_drift_heatmap.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved:", output)


# --------------------------------------------------
# 6. TOP FEATURE DISTRIBUTIONS
# --------------------------------------------------

def plot_top_features(normal_df, drift_df):

    top_features = (
        drift_df["feature"].head(6).tolist()
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes = axes.flatten()

    vehicles = ["truck 1", "truck 2", "truck 3"]
    display_names = ["Truck 1", "Truck 2", "Truck 3"]

    for ax, feature in zip(axes, top_features):

        data = [
            normal_df.loc[
                normal_df["vehicle_id"] == vehicle,
                feature
            ].dropna()
            for vehicle in vehicles
        ]

        ax.boxplot(
            data,
            tick_labels=display_names,
            showfliers=False
        )

        ax.set_title(feature)
        ax.set_ylabel("Feature value")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Normal Feature Distribution Across Vehicles"
    )

    plt.tight_layout()

    output = REPORT_DIR / "top_vehicle_drift_features.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved:", output)


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    print("\nENGINE ANOMALY DETECTION")
    print("VEHICLE DISTRIBUTION ANALYSIS")
    print("=" * 50)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    normal_df, feature_columns = load_data()

    drift_df = calculate_drift(
        normal_df,
        feature_columns
    )

    save_results(drift_df)

    plot_drift_heatmap(drift_df)

    plot_top_features(normal_df, drift_df)

    print("\nVehicle distribution analysis completed!")


if __name__ == "__main__":
    main()

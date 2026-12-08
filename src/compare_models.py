from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    precision_recall_curve
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = PROJECT_DIR / "reports"

IF_FILE = REPORT_DIR / "isolation_forest_predictions.csv"
SVM_FILE = REPORT_DIR / "one_class_svm_predictions.csv"


# --------------------------------------------------
# 2. LOAD AND VALIDATE PREDICTIONS
# --------------------------------------------------

def load_predictions():

    print("Loading model predictions...")

    if_df = pd.read_csv(IF_FILE)
    svm_df = pd.read_csv(SVM_FILE)

    # Keep only the columns needed for comparison.
    columns = [
        "vehicle_id",
        "segment_index",
        "label",
        "prediction",
        "anomaly_score"
    ]

    if_df = if_df[columns].copy()
    svm_df = svm_df[columns].copy()

    # Rename model-specific columns.
    if_df = if_df.rename(columns={
        "prediction": "if_prediction",
        "anomaly_score": "if_score"
    })

    svm_df = svm_df.rename(columns={
        "prediction": "svm_prediction",
        "anomaly_score": "svm_score"
    })

    # Match predictions using vehicle and segment IDs.
    df = pd.merge(
        if_df,
        svm_df,
        on=["vehicle_id", "segment_index"],
        suffixes=("_if", "_svm"),
        validate="one_to_one"
    )

    # Check that both models use the same actual labels.
    if not (df["label_if"] == df["label_svm"]).all():
        raise ValueError("Actual labels do not match between models!")

    df = df.rename(columns={"label_if": "label"})

    if len(df) != len(if_df) or len(df) != len(svm_df):
        raise ValueError("Prediction files do not contain matching segments!")

    print("Comparison dataset loaded:", df.shape)

    return df


# --------------------------------------------------
# 3. CALCULATE MODEL METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions, scores):

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y_true, scores
        )
    }


# --------------------------------------------------
# 4. CONFUSION MATRIX VISUALIZATION
# --------------------------------------------------

def plot_confusion_matrices(df):

    y_true = df["label"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = [
        ("Isolation Forest", "if_prediction"),
        ("One-Class SVM", "svm_prediction")
    ]

    for ax, (name, prediction_column) in zip(axes, models):

        cm = confusion_matrix(
            y_true,
            df[prediction_column],
            labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Normal", "Anomaly"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d",
            colorbar=False
        )

        ax.set_title(name)

    plt.tight_layout()

    output = REPORT_DIR / "confusion_matrix_comparison.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


# --------------------------------------------------
# 5. PRECISION-RECALL CURVE
# --------------------------------------------------

def plot_precision_recall(df):

    y_true = df["label"]

    models = [
        ("Isolation Forest", "if_score"),
        ("One-Class SVM", "svm_score")
    ]

    plt.figure(figsize=(8, 6))

    for name, score_column in models:

        precision, recall, _ = precision_recall_curve(
            y_true,
            df[score_column]
        )

        ap = average_precision_score(
            y_true,
            df[score_column]
        )

        plt.plot(
            recall,
            precision,
            label=f"{name} (AP = {ap:.4f})"
        )

    # Random-ranking baseline: anomaly prevalence.
    baseline = y_true.mean()

    plt.axhline(
        baseline,
        linestyle="--",
        label=f"Prevalence baseline ({baseline:.4f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = REPORT_DIR / "precision_recall_comparison.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


# --------------------------------------------------
# 6. ANOMALY SCORE DISTRIBUTIONS
# --------------------------------------------------

def plot_score_distributions(df):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    models = [
        ("Isolation Forest", "if_score"),
        ("One-Class SVM", "svm_score")
    ]

    for ax, (name, score_column) in zip(axes, models):

        normal_scores = df.loc[
            df["label"] == 0, score_column
        ]

        anomaly_scores = df.loc[
            df["label"] == 1, score_column
        ]

        ax.hist(
            normal_scores,
            bins=50,
            alpha=0.6,
            density=True,
            label="Normal"
        )

        ax.hist(
            anomaly_scores,
            bins=50,
            alpha=0.6,
            density=True,
            label="Anomaly"
        )

        ax.set_title(name)
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Density")
        ax.legend()

    fig.suptitle("Anomaly Score Distribution Comparison")

    plt.tight_layout()

    output = REPORT_DIR / "anomaly_score_distributions.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)


# --------------------------------------------------
# 7. METRIC COMPARISON
# --------------------------------------------------

def plot_metric_comparison(df):

    y_true = df["label"]

    metrics = {
        "Isolation Forest": calculate_metrics(
            y_true,
            df["if_prediction"],
            df["if_score"]
        ),

        "One-Class SVM": calculate_metrics(
            y_true,
            df["svm_prediction"],
            df["svm_score"]
        )
    }

    metrics_df = pd.DataFrame(metrics)

    print("\nMODEL METRICS")
    print("=" * 50)
    print(metrics_df.round(4))

    # Save numerical comparison.
    output_csv = REPORT_DIR / "model_comparison_metrics.csv"
    metrics_df.to_csv(output_csv)

    # Plot comparison.
    metrics_df.plot(
        kind="bar",
        figsize=(11, 6),
        ylim=(0, 1),
        rot=0
    )

    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metric")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(title="Model")

    plt.tight_layout()

    output_plot = REPORT_DIR / "model_metric_comparison.png"
    plt.savefig(output_plot, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved:", output_csv)
    print("Saved:", output_plot)


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nENGINE ANOMALY DETECTION")
    print("MODEL COMPARISON")
    print("=" * 50)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_predictions()

    print("\nActual label distribution:")
    print(df["label"].value_counts().sort_index())

    plot_confusion_matrices(df)

    plot_precision_recall(df)

    plot_score_distributions(df)

    plot_metric_comparison(df)

    print("\nAll comparison visualizations completed!")


if __name__ == "__main__":
    main()
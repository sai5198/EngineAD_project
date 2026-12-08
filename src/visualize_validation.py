
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_PATH = "reports/validation_predictions.csv"
OUTPUT_DIR = "reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nENGINE ANOMALY DETECTION")
print("TRUCK 2 VALIDATION VISUALIZATION")
print("=" * 55)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading validation predictions...")

df = pd.read_csv(INPUT_PATH)

y_true = df["label"]

print("Dataset shape:", df.shape)
print("Normal segments:", (y_true == 0).sum())
print("Anomalous segments:", (y_true == 1).sum())

# --------------------------------------------------
# 3. CONFUSION MATRIX COMPARISON
# --------------------------------------------------

print("\nGenerating confusion matrix comparison...")

if_predictions = df["if_default_prediction"]
svm_predictions = df["svm_default_prediction"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

models = [
    ("Isolation Forest", if_predictions),
    ("One-Class SVM", svm_predictions)
]

for ax, (name, predictions) in zip(axes, models):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Anomaly"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title(name)

plt.suptitle("Truck 2 - Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "validation_confusion_matrices.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved confusion matrix comparison.")

# --------------------------------------------------
# 4. PRECISION-RECALL CURVES
# --------------------------------------------------

print("\nGenerating precision-recall curves...")

plt.figure(figsize=(9, 6))

for name, score_column in [
    ("Isolation Forest", "if_score"),
    ("One-Class SVM", "svm_score")
]:

    scores = df[score_column]

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores
    )

    ap = average_precision_score(
        y_true,
        scores
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap:.3f})"
    )

# Random-ranking baseline = anomaly prevalence
baseline = y_true.mean()

plt.axhline(
    baseline,
    linestyle="--",
    label=f"Random baseline ({baseline:.3f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Truck 2 - Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(OUTPUT_DIR, "validation_precision_recall.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved precision-recall curves.")

# --------------------------------------------------
# 5. ANOMALY SCORE DISTRIBUTIONS
# --------------------------------------------------

print("\nGenerating anomaly score distributions...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

score_models = [
    ("Isolation Forest", "if_score"),
    ("One-Class SVM", "svm_score")
]

for ax, (name, score_column) in zip(axes, score_models):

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
    ax.grid(alpha=0.2)

plt.suptitle("Truck 2 - Anomaly Score Distributions")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "validation_score_distributions.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved anomaly score distributions.")

# --------------------------------------------------
# 6. DEFAULT-THRESHOLD METRIC COMPARISON
# --------------------------------------------------

print("\nGenerating model metric comparison...")

results = []

for name, predictions, score_column in [
    ("Isolation Forest", if_predictions, "if_score"),
    ("One-Class SVM", svm_predictions, "svm_score")
]:

    scores = df[score_column]

    results.append({
        "Model": name,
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
    })

metrics_df = pd.DataFrame(results)

print("\nDEFAULT-THRESHOLD METRICS")
print("=" * 55)
print(metrics_df.round(4).to_string(index=False))

metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

ax = metrics_df.set_index("Model")[metric_columns].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.7
)

ax.set_title("Truck 2 - Default Threshold Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_xlabel("")
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=0)
plt.legend(loc="upper right")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "validation_model_metrics.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved model metric comparison.")

# --------------------------------------------------
# 7. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 55)
print("TRUCK 2 VALIDATION VISUALIZATION COMPLETED!")
print("=" * 55)

print("\nGenerated files:")

print("1. reports/validation_confusion_matrices.png")
print("2. reports/validation_precision_recall.png")
print("3. reports/validation_score_distributions.png")
print("4. reports/validation_model_metrics.png")

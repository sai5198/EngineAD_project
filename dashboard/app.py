
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURES_PATH = BASE_DIR / "data" / "processed" / "all_trucks_features.csv"
PREDICTIONS_PATH = BASE_DIR / "reports" / "validation_predictions.csv"
METRICS_PATH = BASE_DIR / "reports" / "validation_model_metrics.csv"

st.set_page_config(
    page_title="EngineAD | Anomaly Intelligence",
    page_icon="🚛",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

@st.cache_data

@st.cache_data
def load_data():
    features = pd.read_csv(FEATURES_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)

    all_vehicle_metrics = pd.read_csv(
        BASE_DIR / "reports" / "all_vehicle_evaluation_metrics.csv"
    )

    all_vehicle_scores = pd.read_csv(
        BASE_DIR / "reports" / "all_vehicle_model_scores.csv"
    )

    return (
        features,
        predictions,
        metrics,
        all_vehicle_metrics,
        all_vehicle_scores
    )


features, predictions, metrics, all_vehicle_metrics, all_vehicle_scores = load_data()


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")
st.sidebar.markdown("### Vehicle Selection")

vehicles = sorted(features["vehicle_id"].unique())

selected_vehicle = st.sidebar.selectbox(
    "Choose vehicle",
    vehicles
)

st.sidebar.markdown("---")
st.sidebar.caption("EngineAD V1 | Statistical Features")

# --------------------------------------------------
# 4. DATASET OVERVIEW
# --------------------------------------------------

st.header("Dataset Overview")

total_segments = len(features)
total_anomalies = int(features["label"].sum())
total_normal = total_segments - total_anomalies

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Segments", f"{total_segments:,}")
col2.metric("Normal Segments", f"{total_normal:,}")
col3.metric("Anomalous Segments", f"{total_anomalies:,}")
col4.metric("Vehicles", features["vehicle_id"].nunique())

st.markdown("---")

# --------------------------------------------------
# 5. VEHICLE ANALYSIS
# --------------------------------------------------

st.header(f"Vehicle Analysis: {selected_vehicle.title()}")

vehicle_data = features[
    features["vehicle_id"] == selected_vehicle
]

normal_count = int((vehicle_data["label"] == 0).sum())
anomaly_count = int((vehicle_data["label"] == 1).sum())

col1, col2, col3 = st.columns(3)

col1.metric("Total Segments", f"{len(vehicle_data):,}")
col2.metric("Normal Segments", f"{normal_count:,}")
col3.metric("Anomalous Segments", f"{anomaly_count:,}")

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    ["Normal", "Anomalous"],
    [normal_count, anomaly_count]
)

ax.set_title("Segment Distribution")
ax.set_ylabel("Number of Segments")

st.pyplot(fig)
plt.close(fig)

# --------------------------------------------------
# 6. ALL-VEHICLE DISTRIBUTION
# --------------------------------------------------

st.header("Vehicle Distribution Comparison")

vehicle_summary = (
    features.groupby(["vehicle_id", "label"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={0: "Normal", 1: "Anomalous"})
)

st.dataframe(vehicle_summary, width="stretch")

fig, ax = plt.subplots(figsize=(9, 4))

vehicle_summary.plot(
    kind="bar",
    ax=ax
)

ax.set_title("Normal vs Anomalous Segments by Vehicle")
ax.set_xlabel("Vehicle")
ax.set_ylabel("Segment Count")
ax.legend(title="Segment Type")
ax.tick_params(axis="x", rotation=0)

st.pyplot(fig)
plt.close(fig)

# --------------------------------------------------
# 7. MODEL PERFORMANCE
# --------------------------------------------------


# --------------------------------------------------
# 7. ALL-VEHICLE MODEL PERFORMANCE
# --------------------------------------------------

st.markdown("---")
st.header("All-Vehicle Model Performance")

st.info(
    "Truck 2 is the validation vehicle. Truck 3 represents "
    "an additional cross-vehicle evaluation. Truck 1 results "
    "are in-sample and should not be treated as independent testing."
)

# Display evaluation table
st.subheader("Performance Metrics")

display_columns = [
    "Vehicle",
    "Model",
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

st.dataframe(
    all_vehicle_metrics[display_columns].round(4),
    width="stretch",
    hide_index=True
)

# Vehicle selection for comparison
st.subheader("Compare Models by Vehicle")

comparison_vehicle = st.selectbox(
    "Select evaluation vehicle",
    sorted(all_vehicle_metrics["Vehicle"].unique())
)

vehicle_metrics = all_vehicle_metrics[
    all_vehicle_metrics["Vehicle"] == comparison_vehicle
]

chart_data = vehicle_metrics.set_index("Model")[
    ["Precision", "Recall", "F1 Score", "Average Precision"]
]

st.bar_chart(chart_data)

# Confusion matrix counts
st.subheader("Prediction Error Analysis")

for _, row in vehicle_metrics.iterrows():

    st.write(f"**{row['Model']}**")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("True Positives", int(row["TP"]))
    col2.metric("False Positives", int(row["FP"]))
    col3.metric("True Negatives", int(row["TN"]))
    col4.metric("False Negatives", int(row["FN"]))


# --------------------------------------------------
# 8. TRUCK 2 ANOMALY SCORE ANALYSIS
# --------------------------------------------------

# --------------------------------------------------
# 8. ALL-VEHICLE ANOMALY SCORE ANALYSIS
# --------------------------------------------------

st.markdown("---")
st.header("Anomaly Score Analysis")

score_vehicle = st.selectbox(
    "Select vehicle for score analysis",
    sorted(all_vehicle_scores["vehicle_id"].unique()),
    key="score_vehicle"
)

vehicle_scores = all_vehicle_scores[
    all_vehicle_scores["vehicle_id"] == score_vehicle
].copy()

st.subheader(f"Anomaly Scores — {score_vehicle}")

st.caption(
    "Higher anomaly scores indicate that the model considers "
    "a segment more unusual. These are model scores, not probabilities."
)

score_col1, score_col2 = st.columns(2)

with score_col1:
    st.write("**Isolation Forest**")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vehicle_scores["if_score"], bins=40)
    ax.set_title("Isolation Forest Score Distribution")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close(fig)

with score_col2:
    st.write("**One-Class SVM**")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vehicle_scores["svm_score"], bins=40)
    ax.set_title("One-Class SVM Score Distribution")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Prediction Counts")

count_data = pd.DataFrame({
    "Model": ["Isolation Forest", "One-Class SVM"],
    "Predicted Anomalies": [
        int(vehicle_scores["if_prediction"].sum()),
        int(vehicle_scores["svm_prediction"].sum())
    ],
    "Actual Anomalies": [
        int(vehicle_scores["label"].sum()),
        int(vehicle_scores["label"].sum())
    ]
})

st.dataframe(count_data, width="stretch", hide_index=True)


# --------------------------------------------------
# 9. INDIVIDUAL SEGMENT INSPECTION
# --------------------------------------------------

# --------------------------------------------------
# 9. ALL-VEHICLE SEGMENT INSPECTION
# --------------------------------------------------

st.markdown("---")
st.header("Segment Inspection")

inspection_vehicle = st.selectbox(
    "Select vehicle",
    sorted(all_vehicle_scores["vehicle_id"].unique()),
    key="inspection_vehicle"
)

inspection_data = all_vehicle_scores[
    all_vehicle_scores["vehicle_id"] == inspection_vehicle
].copy()

available_segments = sorted(
    inspection_data["segment_index"].unique()
)

selected_segment = st.selectbox(
    "Select segment",
    available_segments
)

segment_row = inspection_data[
    inspection_data["segment_index"] == selected_segment
].iloc[0]

st.subheader(
    f"{inspection_vehicle} — Segment {selected_segment}"
)

# Actual label
if int(segment_row["label"]) == 1:
    st.error("Actual status: ANOMALOUS")
else:
    st.success("Actual status: NORMAL")

# Model predictions
col1, col2 = st.columns(2)

with col1:
    st.write("**Isolation Forest**")

    if int(segment_row["if_prediction"]) == 1:
        st.error("Predicted: ANOMALY")
    else:
        st.success("Predicted: NORMAL")

    st.metric(
        "Anomaly Score",
        f"{segment_row['if_score']:.5f}"
    )

with col2:
    st.write("**One-Class SVM**")

    if int(segment_row["svm_prediction"]) == 1:
        st.error("Predicted: ANOMALY")
    else:
        st.success("Predicted: NORMAL")

    st.metric(
        "Anomaly Score",
        f"{segment_row['svm_score']:.5f}"
    )

# Prediction agreement
if (
    int(segment_row["if_prediction"])
    == int(segment_row["svm_prediction"])
):
    st.info("Both models made the same prediction.")
else:
    st.warning("The models disagree on this segment.")

st.caption(
    "Actual labels are shown only for retrospective evaluation. "
    "They were not used as model input."
)


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "EngineAD V1 | Experimental Unsupervised Anomaly Detection System"
)

st.caption(
    "This dashboard is for research and evaluation, "
    "not operational engine fault diagnosis."
)

import os
from evidently import Report
from evidently.presets import DataDriftPreset
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import streamlit as st
import streamlit.components.v1 as components

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Monitoring Dashboard", layout="wide"
)

st.title("Customer Churn Monitoring Dashboard")
st.write("Model Monitoring and Data Drift Detection")

# Sidebar: CSV Uploader & Drift Controls
st.sidebar.header("Data Controls")
uploaded_file = st.sidebar.file_uploader(
    "Upload Production CSV (optional)", type=["csv"]
)

# Load Model
model = joblib.load("model/churn_model.pkl")

# Load Production Data (Uploaded CSV or Default)
if uploaded_file is not None:
  df = pd.read_csv(uploaded_file)
  st.sidebar.success("Loaded uploaded CSV file.")
else:
  df = pd.read_csv("data/production_data.csv")
  st.sidebar.info("Using default: data/production_data.csv")

# Sidebar: Generate Fresh Drift Report Button
st.sidebar.divider()
st.sidebar.header("Drift Report Controls")
generate_report = st.sidebar.button("Generate Fresh Drift Report")

report_path = "reports/drift_report.html"

if generate_report:
  with st.spinner("Generating Evidently Data Drift Report..."):
    train_df = pd.read_csv("data/train_data.csv")
    prod_df = df.copy()

    if "Churn" in train_df.columns:
      train_df = train_df.drop(columns=["Churn"])
    if "Churn" in prod_df.columns:
      prod_df = prod_df.drop(columns=["Churn"])

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=train_df, current_data=prod_df)

    os.makedirs("reports", exist_ok=True)
    snapshot.save_html(report_path)
    st.sidebar.success("Drift report updated!")

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Prediction
predictions = model.predict(X)

# Performance Metrics
accuracy = accuracy_score(y, predictions)
precision = precision_score(y, predictions, zero_division=0)
recall = recall_score(y, predictions, zero_division=0)
f1 = f1_score(y, predictions, zero_division=0)

# Display Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1 Score", f"{f1 * 100:.2f}%")

st.divider()

# Drift Status
st.subheader("Data Drift Status")

if accuracy < 0.70:
  st.error("Data Drift Detected")
else:
  st.success("No Significant Drift")

st.divider()

# Alert Status
st.subheader("Alert Status")

if accuracy >= 0.85:
  st.success("Model Performance is Excellent")
elif accuracy >= 0.70:
  st.info("Model Performance is Good")
elif accuracy >= 0.50:
  st.warning("Performance Degraded. Retraining Recommended")
else:
  st.error("Critical Alert. Immediate Retraining Required")

st.divider()

# Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y, predictions, labels=[0, 1])

cm_df = pd.DataFrame(
    cm,
    columns=["Predicted No Churn", "Predicted Churn"],
    index=["Actual No Churn", "Actual Churn"],
)

st.dataframe(cm_df, use_container_width=True)

st.divider()

# Production Dataset
st.subheader("Production Dataset")
st.dataframe(df, use_container_width=True)

st.divider()

# Prediction Results
st.subheader("Prediction Results")

results = X.copy()
results["Actual Churn"] = y
results["Predicted Churn"] = predictions

st.dataframe(results, use_container_width=True)

st.divider()

# Embedded Evidently Data Drift Report with Horizontal & Vertical Scroll
st.subheader("Evidently Data Drift Report")

if os.path.exists(report_path):
  with open(report_path, "r", encoding="utf-8") as f:
    html_content = f.read()

  scrollable_html = f"""
    <div style="width: 100%; overflow-x: auto; border: 1px solid #e6e9ef; border-radius: 8px;">
        <div style="min-width: 1100px;">
            {html_content}
        </div>
    </div>
    """
  st.iframe(scrollable_html, height=850)

else:
  st.warning(
      "Drift report not found. Click **Generate Fresh Drift Report** in the"
      " sidebar to create it."
  )

st.divider()

st.write("Dashboard Execution Completed Successfully")

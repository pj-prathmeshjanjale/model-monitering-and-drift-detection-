import os
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

# Load the data
train_df = pd.read_csv("data/train_data.csv")
production_df = pd.read_csv("data/production_data.csv")

# Remove the target column if present
if "Churn" in train_df.columns:
  train_df = train_df.drop(columns=["Churn"])
if "Churn" in production_df.columns:
  production_df = production_df.drop(columns=["Churn"])

# Create and run the data drift report (capture the returned Snapshot)
report = Report(metrics=[DataDriftPreset()])
snapshot = report.run(reference_data=train_df, current_data=production_df)

# Save the report from the snapshot
os.makedirs("reports", exist_ok=True)
snapshot.save_html("reports/drift_report.html")

print("=" * 50)
print("Data Drift Report generated successfully")
print("Location : reports/drift_report.html")
print("=" * 50)

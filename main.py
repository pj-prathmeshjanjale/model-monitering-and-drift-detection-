import joblib
import pandas as pd
from utils.preprocess import load_data, preprocess_data
from utils.metrics import (
    calculate_metrics,
    print_metrics,
    print_confusion_matrix,
    print_classification_report,
)

# Load and Preprocess Production Data
df = load_data("data/production_data.csv")
X, y = preprocess_data(df)

# Load Trained Model
model = joblib.load("model/churn_model.pkl")
print("\nModel Loaded Successfully")

# Predict
predictions = model.predict(X)
print("\nPredictions Completed Successfully")

# Calculate Metrics
metrics = calculate_metrics(y, predictions)

# Display Metrics
print_metrics(metrics)

# Display Confusion Matrix
print_confusion_matrix(y, predictions)

# Display Classification Report
print_classification_report(y, predictions)

# Alert System
accuracy = metrics["Accuracy"]

print("\nAlert Status")

if accuracy >= 0.85:
    print("Model Performance is Excellent")
elif accuracy >= 0.70:
    print("Model Performance is Good")
elif accuracy >= 0.50:
    print("Performance Degraded")
    print("Retraining Recommended")
else:
    print("Critical Alert")
    print("Immediate Retraining Required")

print("\nProject Execution Completed Successfully")

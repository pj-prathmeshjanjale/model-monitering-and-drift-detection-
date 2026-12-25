from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Resolve paths relative to the project root (model_monitoring_drift_detection)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"
DATA_PATH = BASE_DIR / "data" / "production_data.csv"

# Load the model
model = joblib.load(MODEL_PATH)

# Load the production data
df = pd.read_csv(DATA_PATH)
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Prediction (fixed lowercase 'x' -> uppercase 'X')
predictions = model.predict(X)

# Metrics
accuracy = accuracy_score(y, predictions)
precision = precision_score(y, predictions)
recall = recall_score(y, predictions)
f1 = f1_score(y, predictions)

# Print result
print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy  : {accuracy:.2f}")
print(f"Precision : {precision:.2f}")
print(f"Recall    : {recall:.2f}")
print(f"F1 Score  : {f1:.2f}")

print("\nConfusion Matrix")
print(confusion_matrix(y, predictions))

print("\nClassification Report")
print(classification_report(y, predictions))
print("========================================\n")

# Alert
if accuracy < 0.70:
    print("WARNING : Model Accuracy Dropped")
    print("Retraining Recommended")
else:
    print("Model Performance is Stable")

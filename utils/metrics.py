from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_metrics(y_true, y_pred):
  """Calculate model evaluation metrics."""
  metrics = {
      "Accuracy": accuracy_score(y_true, y_pred),
      "Precision": precision_score(y_true, y_pred),
      "Recall": recall_score(y_true, y_pred),
      "F1 Score": f1_score(y_true, y_pred),
  }
  return metrics


def print_metrics(metrics):
  """Print all evaluation metrics."""
  print("\nModel Evaluation Metrics")
  print("-" * 30)
  print(f"Accuracy:  {metrics['Accuracy']:.2f}")
  print(f"Precision: {metrics['Precision']:.2f}")
  print(f"Recall:    {metrics['Recall']:.2f}")
  print(f"F1 Score:  {metrics['F1 Score']:.2f}")
  print("-" * 30)


def print_confusion_matrix(y_true, y_pred):
  """Print confusion matrix."""
  cm = confusion_matrix(y_true, y_pred)
  print("\nConfusion Matrix")
  print(cm)


def print_classification_report(y_true, y_pred):
  """Print classification report."""
  print("\nClassification Report")
  print(classification_report(y_true, y_pred))


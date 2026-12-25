# model monitering and drift detection
# Customer Churn Model Monitoring & Data Drift Detection

**[Live Demo: Customer Churn Monitoring Dashboard](https://modeldriftdetect.streamlit.app/)**)

An end-to-end MLOps monitoring pipeline that tracks production model performance, detects covariate data drift using **Evidently**, triggers degradation alerts, and provides an interactive **Streamlit** dashboard.

## Features
- **Live Performance Tracking:** Evaluates incoming production batches (`production_data.csv`) against `churn_model.pkl` using Accuracy, Precision, Recall, F1 Score, and a Confusion Matrix.
- **Automated Data Drift Detection:** Compares feature distributions (`Age`, `MonthlyCharges`, `Tenure`, `ContractType`) between `train_data.csv` (reference) and `production_data.csv` (current) using **Evidently** to generate interactive HTML drift reports.
- **Tiered Alerting System:** Classifies model health into Excellent (`>=85%`), Good (`>=70%`), Degraded (`>=50%`), or Critical (`<50%`) to recommend retraining.
- **Interactive Streamlit Dashboard:** Supports custom CSV batch uploads, on-demand drift report generation, and embedded HTML drift visualizations.

## Project Structure
```text
model_monitoring_drift_detection/
├── dashboard/
│   └── app.py                  # Streamlit monitoring dashboard
├── data/
│   ├── train_data.csv          # Reference baseline dataset
│   └── production_data.csv     # Live incoming production batch
├── model/
│   └── churn_model.pkl         # Serialized trained model
├── monitoring/
│   ├── data_drift.py           # Evidently drift report generator
│   ├── performance_monitor.py  # Batch evaluation script
│   └── alerts.py               # Threshold-based alerting logic
├── reports/
│   └── drift_report.html       # Generated Evidently HTML report
├── utils/
│   ├── preprocess.py           # Data loading & feature preprocessing
│   └── metrics.py              # Classification metrics & reporting helpers
├── main.py                     # CLI end-to-end monitoring pipeline
├── requirements.txt            # Project dependencies
└── README.md

<img width="1917" height="881" alt="image" src="https://github.com/user-attachments/assets/448955f0-a464-4c1e-bd17-f1e1bb56da18" />

<img width="1912" height="870" alt="image" src="https://github.com/user-attachments/assets/e7f835a5-6bc0-4467-a74b-77902dc42074" />

<img width="1912" height="857" alt="image" src="https://github.com/user-attachments/assets/5e1fee27-ac80-416f-bcbc-8158c182302b" />


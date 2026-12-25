import joblib
import pandas as pd

from sklearn.metrics import accuracy_score

#load the model
model = joblib.load("model/churn_model.pkl")

#load the production data
df = pd.read_csv("data/production_data.csv")

x= df.drop("Churn",axis =1)
# Correct
y = df["Churn"]

prediction = model.predict(x)
accuracy = accuracy_score(y,prediction)

# alerts Rule

print("\n============Alerts Rules===========")
if accuracy is None or not (0.0 <= accuracy <= 1.0):
    print("Invalid accuracy value")
elif accuracy >= 0.85:
    print("Model status: Excellent")
    print("No action required")
elif accuracy >= 0.70:
    print("Model status: Good")
    print("Continue monitoring")
elif accuracy >= 0.50:
    print("Warning")
    print("Performance degrading")
    print("Retraining suggested")
else:
    print("CRITICAL ALERT")
    print("Model failure detected")
    print("Immediate retraining required")

print("\nAccuracy :",round(accuracy*100,2),"%")
print("\n====================================")
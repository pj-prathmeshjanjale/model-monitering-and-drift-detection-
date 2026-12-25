import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

#load dataset

data_path = os.path.join("data","train_data.csv")

df = pd.read_csv(data_path)
print("dataset loaded successfully")
print(df.head())

# feature and target
x=df.drop("Churn",axis=1)
y=df["Churn"]

#train test or split
x_train,x_test,y_train,y_test = train_test_split(

    x,y,test_size=0.2,random_state= 42
)

#model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(x_train,y_train)

print("Model Training completed")

#predictions
y_pred = model.predict(x_test)

# model evaluation
accuracy = accuracy_score(y_test,y_pred)

print("\nModel Accuracy:")
print(f"{accuracy*100:2f}%")

print("\n Classification Report:")
print(classification_report(y_test,y_pred))

print("\n Confusion Matrix: ")
print(confusion_matrix(y_test,y_pred))

# save model
os.makedirs("model",exist_ok=True)
model_path = os.path.join("model", "churn_model.pkl")
joblib.dump(model, model_path)
print(f"\n Model saved succefully")
print(f"Location: {model_path}")
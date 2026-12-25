import pandas as pd


def load_data(filepath):
  return pd.read_csv(filepath)


def preprocess_data(df):
  df = df.copy()

  # Encode ContractType if it is text (must match how churn_model.pkl was trained)
  if "ContractType" in df.columns and df["ContractType"].dtype == "object":
    contract_mapping = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
    df["ContractType"] = df["ContractType"].map(contract_mapping)

  X = df.drop(columns=["Churn"])
  y = df["Churn"]
  return X, y

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

BASE_DIR = "E:/Clients/Assignment1" 
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(DATA_DIR, "bank.csv"))
print(f"Dataset Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

df["balance_log"] = np.log1p(df["balance"].clip(lower=0))
df["duration_log"] = np.log1p(df["duration"].clip(lower=0))

df["balance_duration_ratio"] = df["balance"] / (df["duration"].replace(0, np.nan))
df["campaign_previous_ratio"] = df["campaign"] / (df["previous"].replace(0, np.nan))

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(0, inplace=True)

num_cols = [
    "age", "balance_log", "duration_log", "campaign", "pdays", "previous",
    "balance_duration_ratio", "campaign_previous_ratio"
]
cat_cols = [
    "job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"
]

X = df[num_cols + cat_cols]
y = df["y"].map({"no": 0, "yes": 1})

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

print("Transforming data...")
X_processed = preprocessor.fit_transform(X)
joblib.dump(preprocessor, os.path.join(PROCESSED_DIR, "preprocessor.pkl"))

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_processed, y)

print(f"After SMOTE: {X_res.shape[0]} samples (balanced classes)")
print(f"Class Distribution:\n{pd.Series(y_res).value_counts()}")

if np.any(np.isnan(X_res)) or np.any(np.isinf(X_res)):
    print("Warning: Detected NaN or Inf values, replacing with 0...")
    X_res = np.nan_to_num(X_res, nan=0.0, posinf=0.0, neginf=0.0)

X_res_df = pd.DataFrame(X_res.toarray() if hasattr(X_res, "toarray") else X_res)
X_res_df["target"] = y_res

processed_path = os.path.join(PROCESSED_DIR, "bank_processed.csv")
X_res_df.to_csv(processed_path, index=False)
print(f"Processed dataset saved to: {processed_path}")

print("Advanced preprocessing completed successfully!")

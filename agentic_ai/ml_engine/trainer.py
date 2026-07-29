# import openml
# import pandas as pd
# import numpy as np
# import joblib
# import random
# from scipy import stats
# from sklearn.ensemble import RandomForestClassifier
#
# # -----------------------------
# # Step 1: Extract dataset-level features
# # -----------------------------
# def extract_features(df):
#     numeric_df = df.select_dtypes(include=[np.number])
#
#     missing_pct = (df.isnull().sum().sum() / df.size) * 100
#
#     if numeric_df.shape[1] > 0:
#         skew_mean = numeric_df.skew().mean()
#         z_scores = np.abs(stats.zscore(numeric_df, nan_policy="omit"))
#         outlier_pct = (z_scores > 3).any(axis=1).sum() / df.shape[0] * 100
#     else:
#         skew_mean = 0
#         outlier_pct = 0
#
#     return {
#         "rows": df.shape[0],
#         "missing_pct": round(missing_pct, 2),
#         "outlier_pct": round(outlier_pct, 2),
#         "skew": round(skew_mean, 2)
#     }
#
# # -----------------------------
# # Step 2: Expert rule → scaling label
# # 0 = none, 1 = standard, 2 = robust
# # -----------------------------
# def decide_scaling_label(features):
#     if features["outlier_pct"] > 10 or features["skew"] > 1:
#         return 2  # robust scaling
#     elif features["rows"] > 0:
#         return 1  # standard scaling
#     else:
#         return 0  # no scaling
#
# # -----------------------------
# # Step 3: Fetch OpenML datasets
# # -----------------------------
# print("Fetching OpenML dataset list...")
# datasets = openml.datasets.list_datasets(output_format="dataframe")
#
# filtered = datasets[
#     (datasets["NumberOfInstances"] > 100) &
#     (datasets["NumberOfFeatures"] >= 5) &
#     (datasets["NumberOfFeatures"] <= 200)
# ]
#
# N = 500  # You can change to 1000 later
# dataset_ids = random.sample(list(filtered["did"]), N)
#
# print(f"Selected {len(dataset_ids)} datasets for training")
#
# # -----------------------------
# # Step 4: Build training data
# # -----------------------------
# records = []
#
# for did in dataset_ids:
#     try:
#         print(f"Processing dataset {did}")
#         dataset = openml.datasets.get_dataset(did)
#         df, _, _, _ = dataset.get_data(dataset_format="dataframe")
#
#         features = extract_features(df)
#         label = decide_scaling_label(features)
#
#         features["dataset_id"] = did
#         features["label"] = label
#
#         records.append(features)
#
#     except Exception as e:
#         print(f"Skipping dataset {did}: {e}")
#
# # -----------------------------
# # Step 5: Save training CSV
# # -----------------------------
# train_df = pd.DataFrame(records)
# train_df.to_csv("openml_scaling_training_data.csv", index=False)
#
# print("Training data saved as openml_scaling_training_data.csv")
#
# # -----------------------------
# # Step 6: Train ML model
# # -----------------------------
# X = train_df[["rows", "missing_pct", "outlier_pct", "skew"]]
# y = train_df["label"]
#
# model = RandomForestClassifier(n_estimators=100, random_state=42)
# model.fit(X, y)
#
# joblib.dump(model, "agentic_ai/models/scaling.pkl")
#
# print("Scaling model trained and saved as scaling.pkl")


import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# -------------------------------------------------
# PATHS (change here if needed)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "ml_engine",
    "openml_scaling_training_data.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "scaling.pkl")


# -------------------------------------------------
# SAFETY CHECKS
# -------------------------------------------------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV not found at: {CSV_PATH}")

os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------------------------------
# LOAD EXISTING CSV
# -------------------------------------------------
print("Loading existing CSV...")
df = pd.read_csv(CSV_PATH)

print(f"Total datasets in CSV: {len(df)}")

# Optional hard stop (recommended)
if len(df) < 100:
    raise ValueError("Not enough datasets to train a reliable model")


# -------------------------------------------------
# FEATURES & LABEL
# -------------------------------------------------
FEATURES = ["rows", "missing_pct", "outlier_pct", "skew"]
LABEL = "label"

X = df[FEATURES]
y = df[LABEL]


# -------------------------------------------------
# TRAIN / TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------
print("Training RandomForest model...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# -------------------------------------------------
# EVALUATION
# -------------------------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------
joblib.dump(model, MODEL_PATH)

print(f"\nModel saved successfully at:\n{MODEL_PATH}")

import os
import random
import openml
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------------
# Django-style BASE_DIR
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "encoding.pkl")

CSV_PATH = os.path.join(
    BASE_DIR,
    "ml_engine",
    "openml_encoding_training_data.csv"
)

# --------------------------------------------------
# Feature extraction
# --------------------------------------------------
def extract_features(df):
    cat_cols = df.select_dtypes(include=["object", "category"])
    categorical_count = cat_cols.shape[1]

    if categorical_count > 0:
        avg_cardinality = cat_cols.nunique().mean()
    else:
        avg_cardinality = 0

    missing_pct = (df.isnull().sum().sum() / df.size) * 100

    return {
        "rows": df.shape[0],
        "categorical_count": categorical_count,
        "avg_cardinality": round(avg_cardinality, 2),
        "missing_pct": round(missing_pct, 2)
    }

# --------------------------------------------------
# Expert rule → encoding label
# 0 = none, 1 = one-hot, 2 = label
# --------------------------------------------------
def decide_encoding_label(f):
    if f["categorical_count"] == 0:
        return 0
    elif f["avg_cardinality"] <= 10:
        return 1
    else:
        return 2

# --------------------------------------------------
# Step 1: Fetch OpenML datasets
# --------------------------------------------------
print("Fetching OpenML dataset list...")
datasets = openml.datasets.list_datasets(output_format="dataframe")

filtered = datasets[
    (datasets["NumberOfInstances"] > 100) &
    (datasets["NumberOfFeatures"] >= 5)
]

N = 500   # you can increase to 1000 later
dataset_ids = random.sample(list(filtered["did"]), N)

print(f"Selected {len(dataset_ids)} datasets")

# --------------------------------------------------
# Step 2: Build training data
# --------------------------------------------------
records = []

for did in dataset_ids:
    try:
        print(f"Processing dataset {did}")
        dataset = openml.datasets.get_dataset(did)
        df, _, _, _ = dataset.get_data(dataset_format="dataframe")

        features = extract_features(df)
        label = decide_encoding_label(features)

        features["dataset_id"] = did
        features["label"] = label

        records.append(features)

    except Exception as e:
        print(f"Skipping dataset {did}: {e}")

# --------------------------------------------------
# Step 3: Save CSV
# --------------------------------------------------
train_df = pd.DataFrame(records)
train_df.to_csv(CSV_PATH, index=False)

print(f"\nCSV saved at: {CSV_PATH}")
print(f"Total datasets in CSV: {len(train_df)}")

# --------------------------------------------------
# Step 4: Train-test split
# --------------------------------------------------
X = train_df[
    ["rows", "categorical_count", "avg_cardinality", "missing_pct"]
]
y = train_df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# Step 5: Train model
# --------------------------------------------------
print("\nTraining Encoding ML model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------------------
# Step 6: Evaluation
# --------------------------------------------------
train_preds = model.predict(X_train)
test_preds = model.predict(X_test)

train_acc = accuracy_score(y_train, train_preds)
test_acc = accuracy_score(y_test, test_preds)

print("\n📊 ENCODING MODEL RESULTS")
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy : {test_acc:.4f}")

print("\n📄 Classification Report (Test Set):")
print(classification_report(y_test, test_preds))

# --------------------------------------------------
# Step 7: Save model
# --------------------------------------------------
joblib.dump(model, MODEL_PATH)

print(f"\n✅ Encoding model saved at:\n{MODEL_PATH}")

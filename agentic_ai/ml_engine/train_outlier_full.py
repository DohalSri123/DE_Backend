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

MODEL_PATH = os.path.join(MODEL_DIR, "outlier.pkl")

CSV_PATH = os.path.join(
    BASE_DIR,
    "ml_engine",
    "openml_outlier_training_data.csv"
)

# --------------------------------------------------
# Feature extraction
# --------------------------------------------------
def extract_features(df):
    num_df = df.select_dtypes(include=[np.number])

    if num_df.shape[1] == 0:
        return None

    rows = df.shape[0]
    numeric_cols = num_df.shape[1]

    q1 = num_df.quantile(0.25)
    q3 = num_df.quantile(0.75)
    iqr = q3 - q1

    outlier_mask = (num_df < (q1 - 1.5 * iqr)) | (num_df > (q3 + 1.5 * iqr))
    outlier_pct = outlier_mask.sum().sum() / num_df.size * 100

    skew_mean = num_df.skew().abs().mean()

    return {
        "rows": rows,
        "numeric_cols": numeric_cols,
        "outlier_pct": round(outlier_pct, 2),
        "avg_skew": round(skew_mean, 2)
    }

# --------------------------------------------------
# Expert rule → outlier label
# --------------------------------------------------
def decide_outlier_label(f):
    if f["outlier_pct"] > 2 or f["avg_skew"] > 1:
        return 1
    return 0

# --------------------------------------------------
# Step 1: Fetch OpenML datasets
# --------------------------------------------------
print("Fetching OpenML dataset list...")
datasets = openml.datasets.list_datasets(output_format="dataframe")

filtered = datasets[
    (datasets["NumberOfInstances"] > 100) &
    (datasets["NumberOfFeatures"] >= 5)
]

N = 500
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
        if features is None:
            continue

        label = decide_outlier_label(features)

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
X = train_df[["rows", "numeric_cols", "outlier_pct", "avg_skew"]]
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
print("\nTraining Outlier Decision ML model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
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

print("\n📊 OUTLIER MODEL RESULTS")
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy : {test_acc:.4f}")

print("\n📄 Classification Report (Test Set):")
print(classification_report(y_test, test_preds))

# --------------------------------------------------
# Step 7: Save model
# --------------------------------------------------
joblib.dump(model, MODEL_PATH)

print(f"\n✅ Outlier model saved at:\n{MODEL_PATH}")

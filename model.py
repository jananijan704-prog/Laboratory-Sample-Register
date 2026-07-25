"""Trains a Random Forest classifier to predict delay_risk for a lab sample.

Features used (all available at the moment a sample is CREATED — i.e. before
processing/report dates exist, since the whole point is to predict risk up
front):
    - test_type
    - collected_by
    - day_of_week (derived from collected_date)
    - month (derived from collected_date)

processed_date and report_issued_date are deliberately excluded: they don't
exist yet at prediction time, so training on them would leak information the
model won't have in production and make the demo dishonest.
"""
import csv
import pickle
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "sample_data.csv"
MODEL_PATH = "models/delay_prediction.pkl"


def load_and_prepare(path=DATA_PATH):
    df = pd.read_csv(path)

    # Drop rows with no usable target or no collected_date — can't train on those
    df = df.dropna(subset=["collected_date", "delay_risk"])
    df = df[df["collected_date"].str.strip() != ""]

    df["collected_date_parsed"] = pd.to_datetime(df["collected_date"], format="%d-%m-%Y", errors="coerce")
    df = df.dropna(subset=["collected_date_parsed"])

    df["day_of_week"] = df["collected_date_parsed"].dt.dayofweek  # 0=Mon
    df["month"] = df["collected_date_parsed"].dt.month

    # Fill any missing categorical fields with a placeholder rather than dropping
    df["test_type"] = df["test_type"].fillna("Unknown").replace("", "Unknown")
    df["collected_by"] = df["collected_by"].fillna("Unknown").replace("", "Unknown")

    return df


def train():
    df = load_and_prepare()

    test_type_enc = LabelEncoder()
    collected_by_enc = LabelEncoder()

    X = pd.DataFrame({
        "test_type": test_type_enc.fit_transform(df["test_type"]),
        "collected_by": collected_by_enc.fit_transform(df["collected_by"]),
        "day_of_week": df["day_of_week"],
        "month": df["month"],
    })
    y = df["delay_risk"].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.2f}")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))

    bundle = {
        "model": clf,
        "test_type_encoder": test_type_enc,
        "collected_by_encoder": collected_by_enc,
        "feature_order": ["test_type", "collected_by", "day_of_week", "month"],
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()

import pickle
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "sample_data.csv"
MODEL_PATH = "models/delay_prediction.pkl"


def load_and_prepare(path=DATA_PATH):
    df = pd.read_csv(path)

    df = df.dropna(subset=["collected_date", "delay_risk"])
    df = df[df["collected_date"].str.strip() != ""]

    df["collected_date_parsed"] = pd.to_datetime(
        df["collected_date"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    df = df.dropna(subset=["collected_date_parsed"])

    df["day_of_week"] = df["collected_date_parsed"].dt.dayofweek
    df["month"] = df["collected_date_parsed"].dt.month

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
        "month": df["month"]
    })

    y = df["delay_risk"].map({"Yes": 1, "No": 0})

    # Change 2: Last 20% as test data
    split = int(len(X) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nHeld-out Test Accuracy")
    print(f"{accuracy:.2f}")

    print("\nPer-Class Precision and Recall")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No", "Yes"]
    ))

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No", "Yes"],
        output_dict=True
    )

    if report["No"]["recall"] < report["Yes"]["recall"]:
        print("\nWeakest class: No")
    else:
        print("\nWeakest class: Yes")

    bundle = {
        "model": clf,
        "test_type_encoder": test_type_enc,
        "collected_by_encoder": collected_by_enc,
        "feature_order": [
            "test_type",
            "collected_by",
            "day_of_week",
            "month"
        ]
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print("\nModel saved successfully.")


if __name__ == "__main__":
    train()
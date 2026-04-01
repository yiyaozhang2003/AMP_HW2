import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
DATA_PATH = Path("home-credit-default-risk/application_train.csv")
OUTPUT_DIR = Path("artifacts")


def load_dataset(data_path):
    # Load the Home Credit application training data and split off the target.
    df = pd.read_csv(data_path)

    if "TARGET" not in df.columns:
        raise ValueError("Expected Home Credit target column `TARGET` in the CSV.")

    X = df.drop(columns=["TARGET"]).copy()
    y = df["TARGET"].astype(int).copy()
    return X, y


def clean_home_credit_features(X):
    # Apply dataset-specific cleaning and a few lightweight engineered features.
    X = X.copy()

    if "SK_ID_CURR" in X.columns:
        X = X.drop(columns=["SK_ID_CURR"])

    for column in X.columns:
        if X[column].dtype == object:
            X[column] = X[column].astype(str).str.strip()
            X[column] = X[column].replace({"XNA": np.nan, "XAP": np.nan, "Unknown": np.nan})

    if "DAYS_EMPLOYED" in X.columns:
        X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].replace(365243, np.nan)

    if "DAYS_BIRTH" in X.columns:
        X["AGE_YEARS"] = (-X["DAYS_BIRTH"] / 365.25).round(1)

    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(X.columns):
        X["CREDIT_INCOME_RATIO"] = X["AMT_CREDIT"] / X["AMT_INCOME_TOTAL"].replace(0, np.nan)

    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(X.columns):
        X["ANNUITY_INCOME_RATIO"] = X["AMT_ANNUITY"] / X["AMT_INCOME_TOTAL"].replace(0, np.nan)

    if {"AMT_CREDIT", "AMT_ANNUITY"}.issubset(X.columns):
        X["CREDIT_ANNUITY_RATIO"] = X["AMT_CREDIT"] / X["AMT_ANNUITY"].replace(0, np.nan)

    ext_sources = [col for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if col in X.columns]
    if ext_sources:
        X["EXT_SOURCE_MEAN"] = X[ext_sources].mean(axis=1)

    return X


def save_split(X_part, y_part, output_path):
    # Save one split with features and target together in a CSV file.
    df = X_part.copy()
    df["target"] = y_part.to_numpy()
    df.to_csv(output_path, index=False)


def main():
    # Create train, validation, and test splits for the Home Credit training set.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(DATA_PATH)
    X = clean_home_credit_features(X)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    save_split(X_train, y_train, OUTPUT_DIR / "train.csv")
    save_split(X_val, y_val, OUTPUT_DIR / "val.csv")
    save_split(X_test, y_test, OUTPUT_DIR / "test.csv")

    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in X_train.columns if col not in numeric_features]

    metadata = {
        "source_data_path": str(DATA_PATH),
        "dataset_name": "Home Credit Default Risk",
        "source_target_column": "TARGET",
        "saved_target_column": "target",
        "random_state": RANDOM_STATE,
        "num_rows": int(len(X)),
        "num_features": int(X.shape[1]),
        "train_size": int(len(X_train)),
        "val_size": int(len(X_val)),
        "test_size": int(len(X_test)),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "positive_class_rate": float(y.mean()),
        "notes": [
            "Dropped applicant ID column `SK_ID_CURR`.",
            "Trimmed string columns and converted XNA/XAP/Unknown markers to missing values.",
            "Replaced anomalous `DAYS_EMPLOYED = 365243` with missing values.",
            "Added age and simple financial ratio features.",
            "All imputation/encoding/scaling remain in the training pipeline to avoid leakage.",
        ],
    }
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Saved:")
    print(OUTPUT_DIR / "train.csv")
    print(OUTPUT_DIR / "val.csv")
    print(OUTPUT_DIR / "test.csv")
    print(OUTPUT_DIR / "metadata.json")


if __name__ == "__main__":
    main()

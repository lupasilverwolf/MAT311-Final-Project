import os
import pandas as pd
from .load_data import load_dataset


def clean_dataset(df_train: pd.DataFrame, df_test: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by filling rows with missing values."""
    # Change all "none" in support calls to 0 so that I could use them numerically. 
    df_train["Support Calls"] = df_train["Support Calls"].replace("none", 0)
    df_test["Support Calls"] = df_test["Support Calls"].replace("none", 0)

    df_train["Payment Delay"] = (pd.to_datetime("2026-" + df_train["Last Payment Date"], format="%Y-%m-%d") - pd.to_datetime("2026-" + df_train["Last Due Date"], format="%Y-%m-%d")).dt.days
    df_test["Payment Delay"] = (pd.to_datetime("2026-" + df_test["Last Payment Date"], format="%Y-%m-%d") - pd.to_datetime("2026-" + df_test["Last Due Date"], format="%Y-%m-%d")).dt.days

    return df_train, df_test

if __name__ == "__main__":
    # Load the raw datasets
    df_train = load_dataset("data/train.csv")
    df_test = load_dataset("data/test.csv")

    # Clean the datasets
    df_train_clean, df_test_clean = clean_dataset(df_train, df_test)

    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)

    # Save the cleaned datasets
    df_train_clean.to_csv("data/processed/train_clean.csv", index=False)
    df_test_clean.to_csv("data/processed/test_clean.csv", index=False)

    print("Cleaned datasets saved successfully.")
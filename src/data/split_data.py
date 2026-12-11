import os
import pandas as pd
from sklearn.model_selection import train_test_split
from .load_data import load_dataset


def split_dataset(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.3,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the DataFrame into train and validation sets."""

    if not abs(train_frac + val_frac - 1.0) < 1e-8:
        raise ValueError("Fractions must sum to 1.0")

    X = df.drop(['Churn', 'Customer Status', 'CustomerID'], axis = 1)
    y = df["Churn"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        train_size=train_frac,
        random_state=seed,
        stratify=y
    )

    return X_train, X_val, y_train, y_val


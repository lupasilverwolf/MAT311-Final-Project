import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.preprocessing.pipelines import create_preprocessor
from src.features.build_features import (numeric_all, categoric_nostatus)


def train_logreg_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Train a model that uses logistic regression."""

    preprocessor = create_preprocessor(numeric_all, categoric_nostatus)

    steps = [('preprocessor', preprocessor), ('classifier', LogisticRegression())]
    model = Pipeline(steps)
    model.fit(X_train, y_train)
    return model
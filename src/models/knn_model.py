import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from src.preprocessing.pipelines import (create_preprocessor, numeric_knn_pipeline)
from src.features.build_features import (numeric_all, categoric_nostatus)


def train_knn_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Train and return a 3-NN classifier."""

    preprocessor = create_preprocessor(numeric_all, categoric_nostatus, numeric_pipeline=numeric_knn_pipeline)

    steps = [('preprocessor', preprocessor), ('classifier', KNeighborsClassifier())]
    model = Pipeline(steps)
    model.fit(X_train, y_train)
    return model

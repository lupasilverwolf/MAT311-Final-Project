import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from src.preprocessing.pipelines import (create_preprocessor, numeric_knn_tree_pipeline)
from src.features.build_features import (numeric_all, categoric_nostatus)


def train_tree_model(
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        max_depth: int | None = 10, 
        min_samples_split: int = 50, 
        min_samples_leaf: int = 20, 
        criterion: str = "log_loss"
        ) -> Pipeline:
    """Train a model that uses logistic regression."""

    preprocessor = create_preprocessor(numeric_all, categoric_nostatus, numeric_pipeline=numeric_knn_tree_pipeline)

    steps = [('preprocessor', preprocessor), ('classifier', DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,))]
    
    model = Pipeline(steps)
    model.fit(X_train, y_train)
    return model
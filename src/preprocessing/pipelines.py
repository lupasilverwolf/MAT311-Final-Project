
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


# Numeric pipeline: median imputation + scaling
numeric_simple_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Numeric pipeline: KNN imputation + scaling
numeric_knn_pipeline = Pipeline([
    ("imputer", KNNImputer(n_neighbors=5)),
    ("scaler", StandardScaler())
])

# Numeric pipeline: KNN imputation
numeric_knn_tree_pipeline = Pipeline([
    ("imputer", KNNImputer(n_neighbors=5)),
])


# Categorical pipeline: most frequent imputation + encoding
categoric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


def create_preprocessor(numeric_cols, categoric_cols, 
                        numeric_pipeline=numeric_simple_pipeline):
    """Create a ColumnTransformer for numerical and categorical features."""

    return ColumnTransformer([
        ("numerical", numeric_pipeline, numeric_cols),
        ("categorical", categoric_pipeline, categoric_cols)
    ])

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMNS = ("G1", "G2", "G3")
CLUSTER_FEATURES = [
    "age", "address", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "activities", "higher", "internet", "famrel", "freetime", "absences",
]


def early_warning_features(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in TARGET_COLUMNS]


def make_preprocessor(frame: pd.DataFrame, features: Iterable[str], *, scale: bool = True) -> ColumnTransformer:
    features = list(features)
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in features if column not in numeric]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop", verbose_feature_names_out=False)

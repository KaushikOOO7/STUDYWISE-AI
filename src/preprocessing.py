from collections.abc import Iterable

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_loader import NUMERIC_RANGES


def split_feature_types(features: Iterable[str]) -> tuple[list[str], list[str]]:
    features = list(features)
    return (
        [name for name in features if name in NUMERIC_RANGES],
        [name for name in features if name not in NUMERIC_RANGES],
    )


def make_preprocessor(features: Iterable[str], scaled: bool = True) -> ColumnTransformer:
    numeric, categorical = split_feature_types(features)
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scaled:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

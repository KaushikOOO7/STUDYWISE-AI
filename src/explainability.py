from collections.abc import Callable
from math import comb

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import RANDOM_STATE


def permutation_rankings(model, features, outcome, scoring) -> pd.DataFrame:
    result = permutation_importance(
        model, features, outcome, scoring=scoring, n_repeats=10, random_state=RANDOM_STATE,
    )
    return pd.DataFrame({
        "Feature": features.columns,
        "Importance": result.importances_mean,
        "Std": result.importances_std,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)


def native_rankings(pipeline) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    names = [
        name.split("__", 1)[1]
        for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    if hasattr(model, "coef_"):
        values = np.ravel(model.coef_)
        method = "Coefficient"
    elif hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        method = "Split importance"
    else:
        return pd.DataFrame(columns=["Encoded input", "Value", "Method"])
    return (
        pd.DataFrame({"Encoded input": names, "Value": values, "Method": method})
        .sort_values("Value", key=abs, ascending=False)
        .reset_index(drop=True)
    )


def local_contributions(
    predict: Callable[[pd.DataFrame], np.ndarray],
    student: pd.DataFrame,
    background: pd.DataFrame,
) -> dict:
    """Compute exact interventional SHAP values for the fixed training background."""
    features = list(background)
    count = len(features)
    masks = np.arange(1 << count)
    states = pd.concat([background] * len(masks), ignore_index=True)
    for position, name in enumerate(features):
        contains_feature = (masks & (1 << position)) != 0
        states.loc[np.repeat(contains_feature, len(background)), name] = student[name].iloc[0]
    expected = predict(states).reshape(len(masks), len(background)).mean(axis=1)
    sizes = np.array([int(mask).bit_count() for mask in masks])
    weights = [1 / (count * comb(count - 1, size)) for size in range(count)]
    effects = []
    for position in range(count):
        bit = 1 << position
        without = masks[(masks & bit) == 0]
        changes = expected[without | bit] - expected[without]
        effects.append(float(np.dot(changes, np.take(weights, sizes[without]))))
    ranking = (
        pd.DataFrame({"Feature": features, "Contribution": effects})
        .sort_values("Contribution", key=abs, ascending=False).reset_index(drop=True)
    )
    return {
        "baseline": float(expected[0]),
        "estimate": float(expected[-1]),
        "background_rows": len(background),
        "contributions": ranking,
    }

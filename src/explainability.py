from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance


def calculate_importance(model, x_test: pd.DataFrame, y_test, scoring: str, random_state: int = 42) -> pd.DataFrame:
    result = permutation_importance(model, x_test, y_test, scoring=scoring, n_repeats=10,
                                    random_state=random_state, n_jobs=-1)
    return pd.DataFrame({"Feature": x_test.columns, "Importance": result.importances_mean,
                         "Std": result.importances_std}).sort_values("Importance", ascending=False).reset_index(drop=True)

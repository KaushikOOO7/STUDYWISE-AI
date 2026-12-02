import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score, make_scorer, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from .clustering import train_clustering  # Existing training entry point
from .config import CV_FOLDS, EARLY_WARNING_FEATURES, GRADE_CUTOFF, RANDOM_STATE, RISK_THRESHOLD, TARGET
from .evaluation import (
    classification_details, classification_metrics, grade_estimates, regression_metrics,
    risk_probabilities, risk_subgroups,
)
from .explainability import native_rankings, permutation_rankings
from .preprocessing import make_preprocessor


def _grade_scorer(metric, sign=1):
    def score(estimator, features, outcome):
        return sign * metric(outcome, grade_estimates(estimator, features))

    return score


def _review_threshold(model, X, y, cv):
    forecast = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    candidates = []
    for threshold in np.arange(0.01, 1.0, 0.01).round(2):
        flagged = forecast >= threshold
        candidates.append({
            "Threshold": float(threshold),
            "OOF F1": float(f1_score(y, flagged, zero_division=0)),
            "CV recall": float(recall_score(y, flagged, zero_division=0)),
            "CV precision": float(precision_score(y, flagged, zero_division=0)),
            "CV flag rate": float(flagged.mean()),
        })
    results = pd.DataFrame(candidates)
    best = results.sort_values(["OOF F1", "CV recall", "Threshold"], ascending=False).iloc[0]
    return best.to_dict(), results


def _regressors():
    return [
        ("Linear Regression", LinearRegression(), {"fit_intercept": [True, False]}, True),
        ("Ridge Regression", Ridge(), {"alpha": [0.1, 1, 10, 50]}, True),
        ("Support Vector Regressor", SVR(), {"C": [1, 5, 20], "epsilon": [0.3, 1.0]}, True),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=160, random_state=RANDOM_STATE),
         {"max_depth": [5, None], "min_samples_leaf": [2, 6]}, False),
        ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=RANDOM_STATE),
         {"max_depth": [1, 2], "n_estimators": [75, 150]}, False),
        ("Extra Trees Regressor", ExtraTreesRegressor(n_estimators=160, random_state=RANDOM_STATE),
         {"max_features": [0.7, 1.0], "min_samples_leaf": [2, 6]}, False),
        ("HistGradientBoosting Regressor", HistGradientBoostingRegressor(random_state=RANDOM_STATE),
         {"max_leaf_nodes": [7, 15], "min_samples_leaf": [10, 20]}, False),
    ]


def _classifiers():
    return [
        ("Logistic Regression", LogisticRegression(max_iter=2000),
         {"C": [0.03, 0.1, 0.5, 1.0], "class_weight": [None, "balanced"]}, True),
        ("Random Forest Classifier", RandomForestClassifier(
            n_estimators=160, random_state=RANDOM_STATE,
         ), {"max_depth": [4, None], "min_samples_leaf": [3, 8], "class_weight": [None, "balanced"]}, False),
        ("Gradient Boosting Classifier", GradientBoostingClassifier(random_state=RANDOM_STATE),
         {"max_depth": [1, 2], "n_estimators": [60, 120]}, False),
        ("Extra Trees Classifier", ExtraTreesClassifier(
            n_estimators=160, class_weight="balanced", random_state=RANDOM_STATE,
         ), {"max_features": [0.7, 1.0], "min_samples_leaf": [3, 8]}, False),
    ]


def _fit_candidates(candidates, X, y, *, cv, scoring, selection, module, notify):
    scores = []
    models = {}
    with threadpool_limits(limits=1):
        for name, estimator, grid, scale in candidates:
            notify(f"Cross-validating {name}")
            pipeline = Pipeline([
                ("preprocessor", make_preprocessor(EARLY_WARNING_FEATURES, scaled=scale)),
                ("model", estimator),
            ])
            search = GridSearchCV(
                pipeline, {f"model__{key}": values for key, values in grid.items()},
                scoring=scoring, cv=cv, refit=selection, error_score="raise", n_jobs=1,
            ).fit(X, y)
            idx = search.best_index_
            row = {"Module": module, "Model": name, "Configurations evaluated": len(search.cv_results_["params"])}
            row["Hyperparameters"] = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
            for key in scoring:
                sign = -1 if key in {"MAE", "MSE"} else 1
                row[f"CV {key}"] = sign * float(search.cv_results_[f"mean_test_{key}"][idx])
                row[f"CV {key} std"] = float(search.cv_results_[f"std_test_{key}"][idx])
            scores.append(row)
            models[name] = search.best_estimator_
    return pd.DataFrame(scores), models


def train_regression(df: pd.DataFrame, notify=lambda _: None) -> dict:
    X = df[EARLY_WARNING_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y.lt(GRADE_CUTOFF),
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "MAE": _grade_scorer(mean_absolute_error, -1), "MSE": _grade_scorer(mean_squared_error, -1),
        "R2": _grade_scorer(r2_score),
    }
    comparison, models = _fit_candidates(
        _regressors(), X_train, y_train, cv=cv, scoring=scoring, selection="MAE", module="Regression", notify=notify,
    )
    comparison = comparison.sort_values("CV MAE", ignore_index=True)
    winner = comparison.iloc[0]["Model"]
    best = models[winner]
    notify("Evaluating the selected grade model on held-out records")
    with threadpool_limits(limits=1):
        estimated = grade_estimates(best, X_test)
        importance = permutation_rankings(best, X_test, y_test, scoring["MAE"])
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train).predict(X_test)
    return {
        "pipeline": best, "model_name": winner, "features": EARLY_WARNING_FEATURES,
        "test_metrics": regression_metrics(y_test, estimated), "comparison": comparison,
        "baseline_metrics": regression_metrics(y_test, baseline),
        "feature_importance": importance, "native_importance": native_rankings(best),
        "training_rows": len(X_train), "test_rows": len(X_test),
        "predictions": pd.DataFrame({"Observed grade": y_test.to_numpy(), "Predicted grade": estimated}),
        "background": X_train.sample(n=12, random_state=RANDOM_STATE).reset_index(drop=True),
    }


def train_classification(df: pd.DataFrame, notify=lambda _: None) -> dict:
    X = df[EARLY_WARNING_FEATURES]
    y = df[TARGET].lt(GRADE_CUTOFF).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "Accuracy": "accuracy", "Precision": make_scorer(precision_score, zero_division=0),
        "Recall": make_scorer(recall_score, zero_division=0), "F1": "f1", "ROC_AUC": "roc_auc",
        "AP": "average_precision",
    }
    comparison, models = _fit_candidates(
        _classifiers(), X_train, y_train, cv=cv, scoring=scoring,
        selection="AP", module="Classification", notify=notify,
    )
    comparison = comparison.sort_values(["CV AP", "CV ROC_AUC"], ascending=False, ignore_index=True)
    winner = comparison.iloc[0]["Model"]
    best = models[winner]
    notify("Tuning the review threshold on out-of-fold training probabilities")
    with threadpool_limits(limits=1):
        threshold_review, threshold_curve = _review_threshold(best, X_train, y_train, cv)
        threshold = threshold_review["Threshold"]
        notify("Evaluating the selected risk model on stratified held-out records")
        probabilities = risk_probabilities(best, X_test)
        importance = permutation_rankings(best, X_test, y_test, scoring["AP"])
    baseline = risk_probabilities(DummyClassifier(strategy="prior").fit(X_train, y_train), X_test)
    class_balance = [
        {"Partition": name, "At risk": int(values.sum()), "Not at risk": int(values.eq(0).sum())}
        for name, values in [("Cohort", y), ("Training", y_train), ("Holdout", y_test)]
    ]
    return {
        "pipeline": best, "model_name": winner, "features": EARLY_WARNING_FEATURES,
        "comparison": comparison, "class_balance": class_balance,
        "threshold": threshold, "threshold_review": threshold_review, "threshold_curve": threshold_curve,
        "baseline_metrics": classification_metrics(y_test, baseline >= RISK_THRESHOLD, baseline),
        "feature_importance": importance, "native_importance": native_rankings(best),
        "training_rows": len(X_train), "test_rows": len(X_test),
        "background": X_train.sample(n=12, random_state=RANDOM_STATE).reset_index(drop=True),
        "subgroup_audit": risk_subgroups(df.loc[X_test.index], y_test, probabilities, threshold),
        **classification_details(y_test, probabilities, threshold),
    }

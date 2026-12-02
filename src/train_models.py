from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline

from .data_loader import load_dataset
from .explainability import calculate_importance
from .preprocessing import CLUSTER_FEATURES, early_warning_features, make_preprocessor

SEED = 42


def train_all(data_path: str | Path, model_dir: str | Path = "models", report_dir: str | Path = "reports") -> dict:
    frame = load_dataset(data_path)
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    features = early_warning_features(frame)
    X, y = frame[features], frame["G3"].astype(float)
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = 5
    reg_candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=240, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=SEED),
    }
    comparison = []
    regression_scores = {}
    for name, estimator in reg_candidates.items():
        pipe = Pipeline([("preprocessor", make_preprocessor(frame, features)), ("model", estimator)])
        scores = cross_validate(pipe, x_train, y_train, cv=cv, scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}, n_jobs=-1)
        regression_scores[name] = -float(scores["test_mae"].mean())
        comparison.append({"task": "regression", "model": name, "cv_mae": regression_scores[name],
                           "cv_rmse": -float(scores["test_rmse"].mean()), "cv_r2": float(scores["test_r2"].mean())})
    best_reg_name = min(regression_scores, key=regression_scores.get)
    best_reg = Pipeline([("preprocessor", make_preprocessor(frame, features)), ("model", reg_candidates[best_reg_name])])
    best_reg.fit(x_train, y_train)
    reg_pred = best_reg.predict(x_test)
    reg_metrics = {"MAE": float(mean_absolute_error(y_test, reg_pred)), "MSE": float(mean_squared_error(y_test, reg_pred)),
                   "RMSE": float(np.sqrt(mean_squared_error(y_test, reg_pred))), "R2": float(r2_score(y_test, reg_pred)),
                   "selected_model": best_reg_name, "selection_metric": "lowest five-fold CV MAE"}

    labels = (frame["G3"] < 10).astype(int)
    x_train_c, x_test_c, y_train_c, y_test_c = train_test_split(X, labels, test_size=0.2, random_state=SEED, stratify=labels)
    cls_candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=240, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=SEED),
    }
    cls_cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    cls_scores = {}
    for name, estimator in cls_candidates.items():
        pipe = Pipeline([("preprocessor", make_preprocessor(frame, features)), ("model", estimator)])
        scores = cross_validate(pipe, x_train_c, y_train_c, cv=cls_cv, scoring={"recall": "recall", "f1": "f1", "roc_auc": "roc_auc", "precision": "precision", "accuracy": "accuracy"}, n_jobs=-1)
        cls_scores[name] = (float(scores["test_recall"].mean()), float(scores["test_f1"].mean()), float(scores["test_roc_auc"].mean()))
        comparison.append({"task": "classification", "model": name, "cv_recall": cls_scores[name][0],
                           "cv_f1": cls_scores[name][1], "cv_roc_auc": cls_scores[name][2],
                           "cv_precision": float(scores["test_precision"].mean()), "cv_accuracy": float(scores["test_accuracy"].mean())})
    best_cls_name = max(cls_scores, key=lambda name: (cls_scores[name][0], cls_scores[name][1], cls_scores[name][2]))
    best_cls = Pipeline([("preprocessor", make_preprocessor(frame, features)), ("model", cls_candidates[best_cls_name])])
    best_cls.fit(x_train_c, y_train_c)
    cls_pred = best_cls.predict(x_test_c)
    cls_prob = best_cls.predict_proba(x_test_c)[:, list(best_cls.classes_).index(1)]
    cls_metrics = {"Accuracy": float(accuracy_score(y_test_c, cls_pred)), "Precision": float(precision_score(y_test_c, cls_pred, zero_division=0)),
                   "Recall": float(recall_score(y_test_c, cls_pred, zero_division=0)), "F1": float(f1_score(y_test_c, cls_pred, zero_division=0)),
                   "ROC_AUC": float(roc_auc_score(y_test_c, cls_prob)), "selected_model": best_cls_name,
                   "selection_metric": "highest five-fold CV recall, then F1 and ROC-AUC", "confusion_matrix": confusion_matrix(y_test_c, cls_pred, labels=[0,1]).tolist(),
                   "classification_report": classification_report(y_test_c, cls_pred, labels=[0, 1],
                                                                  target_names=["not_at_risk", "at_risk"],
                                                                  output_dict=True, zero_division=0),
                   "at_risk_test_support": int(y_test_c.sum()), "test_size": int(len(y_test_c))}

    cluster_features = [column for column in CLUSTER_FEATURES if column in frame.columns]
    cluster_x = frame[cluster_features]
    cluster_preprocessor = make_preprocessor(frame, cluster_features)
    transformed = cluster_preprocessor.fit_transform(cluster_x)
    cluster_rows = []
    for k in range(2, 7):
        candidate = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        ids = candidate.fit_predict(transformed)
        cluster_rows.append({"k": k, "silhouette": float(silhouette_score(transformed, ids)), "inertia": float(candidate.inertia_)})
    best_k = max(cluster_rows, key=lambda row: row["silhouette"])["k"]
    cluster_model = KMeans(n_clusters=best_k, random_state=SEED, n_init=20).fit(transformed)
    clusters = cluster_model.labels_
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(transformed)
    pca_data = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": clusters})
    profile = frame[cluster_features].copy()
    profile["cluster"] = clusters
    cluster_profile = profile.groupby("cluster").mean(numeric_only=True).round(3).to_dict(orient="index")
    cluster_summary = {"selected_k": int(best_k), "silhouette": float(next(r["silhouette"] for r in cluster_rows if r["k"] == best_k)),
                       "comparison": cluster_rows, "distribution": pd.Series(clusters).value_counts().sort_index().to_dict(),
                       "profile": cluster_profile, "pca": pca_data.to_dict(orient="records"),
                       "pca_explained_variance": pca.explained_variance_ratio_.tolist(), "features": cluster_features}

    reg_importance = calculate_importance(best_reg, x_test, y_test, "neg_mean_absolute_error")
    cls_importance = calculate_importance(best_cls, x_test_c, y_test_c, "recall")
    reg_importance.to_csv(report_dir / "regression_feature_importance.csv", index=False)
    cls_importance.to_csv(report_dir / "classification_feature_importance.csv", index=False)
    pd.DataFrame(comparison).to_csv(report_dir / "model_comparison.csv", index=False)
    package = {"regression_model": best_reg, "classifier": best_cls, "cluster_preprocessor": cluster_preprocessor,
               "cluster_model": cluster_model, "regression_features": features, "cluster_features": cluster_features,
               "regression_metrics": reg_metrics, "classification_metrics": cls_metrics,
               "regression_importance": reg_importance, "classification_importance": cls_importance,
               "cluster_summary": cluster_summary, "model_metadata": {"trained_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
               "python": platform.python_version(), "scikit_learn": sklearn.__version__,
               "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__, "seed": SEED,
               "rows": len(frame), "risk_threshold": "G3 < 10 (project-defined)", "grade_prediction_features_excluded": ["G1", "G2", "G3"]}}
    joblib.dump(package, model_dir / "studywise_models.joblib", compress=3)
    joblib.dump(best_reg, model_dir / "regression_model.joblib", compress=3)
    joblib.dump(best_cls, model_dir / "classification_model.joblib", compress=3)
    joblib.dump({"preprocessor": cluster_preprocessor, "model": cluster_model, "features": cluster_features},
                model_dir / "clustering_model.joblib", compress=3)
    metrics = {"regression": reg_metrics, "classification": cls_metrics,
               "clustering": {k: v for k, v in cluster_summary.items() if k not in ("pca", "profile")},
               "metadata": package["model_metadata"]}
    (report_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2, default=int), encoding="utf-8")
    cluster_report = {k: v for k, v in cluster_summary.items() if k != "pca"}
    (report_dir / "cluster_analysis.json").write_text(json.dumps(cluster_report, indent=2, default=int), encoding="utf-8")
    data_profile = {"rows": len(frame), "columns": list(frame.columns), "missing_values": frame.isna().sum().to_dict(),
                    "grade_summary": frame[["G1", "G2", "G3"]].describe().round(3).to_dict(),
                    "at_risk_threshold": "G3 < 10 (project-defined)",
                    "observed_at_risk_count": int((frame["G3"] < 10).sum()),
                    "observed_not_at_risk_count": int((frame["G3"] >= 10).sum())}
    (report_dir / "dataset_analysis.json").write_text(json.dumps(data_profile, indent=2, default=int), encoding="utf-8")
    return package

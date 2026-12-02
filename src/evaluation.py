import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
    precision_recall_curve, precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
)

from .config import RISK_THRESHOLD


def grade_estimates(model, features):
    return np.clip(model.predict(features), 0, 20)


def risk_probabilities(model, features):
    positive_index = list(model.classes_).index(1)
    return model.predict_proba(features)[:, positive_index]


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, y_pred, probabilities) -> dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, probabilities)),
        "Average precision": float(average_precision_score(y_true, probabilities)),
        "Brier score": float(brier_score_loss(y_true, probabilities)),
    }


def classification_details(y_true, probabilities, threshold=RISK_THRESHOLD) -> dict:
    predicted = probabilities >= threshold
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    observed, estimated = calibration_curve(y_true, probabilities, n_bins=5, strategy="quantile")
    report = classification_report(
        y_true, predicted, labels=[0, 1], target_names=["Not at risk", "At risk"],
        output_dict=True, zero_division=0,
    )
    return {
        "test_metrics": classification_metrics(y_true, predicted, probabilities),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
        "classification_report": {name: values for name, values in report.items() if isinstance(values, dict)},
        "roc": pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}),
        "precision_recall": pd.DataFrame({"Recall": recall[::-1], "Precision": precision[::-1]}),
        "calibration": pd.DataFrame({"Mean estimated risk": estimated, "Observed risk fraction": observed}),
    }


def risk_subgroups(frame: pd.DataFrame, outcomes, probabilities, threshold=RISK_THRESHOLD) -> pd.DataFrame:
    """Report aggregate audit slices on held-out rows only."""
    audit = frame[["school", "sex"]].assign(
        observed=np.asarray(outcomes), flagged=probabilities >= threshold,
    )
    records = []
    for feature in ("school", "sex"):
        for group, members in audit.groupby(feature, dropna=True):
            positives = int(members["observed"].sum())
            sufficient = len(members) >= 10 and positives >= 5
            records.append({
                "Feature": feature, "Group": group, "Holdout students": len(members),
                "Recall": float(members.loc[members["observed"].eq(1), "flagged"].mean()) if sufficient else None,
                "Flag rate": float(members["flagged"].mean()) if sufficient else None,
            })
    return pd.DataFrame(records)

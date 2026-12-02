import json

import pandas as pd

from .config import GRADE_CUTOFF


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def json_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def model_summary(bundle: dict) -> dict:
    reg, cls, cluster = (bundle[name] for name in ("regression", "classification", "clustering"))
    return {
        "metadata": bundle["meta"],
        "regression": {
            "model": reg["model_name"], "test_metrics": reg["test_metrics"],
            "baseline_metrics": reg["baseline_metrics"],
        },
        "classification": {
            "model": cls["model_name"], "test_metrics": cls["test_metrics"],
            "baseline_metrics": cls["baseline_metrics"], "class_balance": cls["class_balance"],
            "confusion_matrix": cls["confusion_matrix"], "classification_report": cls["classification_report"],
            "threshold_selection": cls["threshold_review"],
        },
        "clustering": {
            "algorithm": "K-Means", "cluster_count": cluster["cluster_count"],
            "silhouette": cluster["silhouette"], "pca_variance": cluster["pca_variance"],
        },
        "thresholds": {"observed_grade_below": GRADE_CUTOFF, "predicted_probability_at_least": cls["threshold"]},
    }


def model_comparison(bundle: dict) -> pd.DataFrame:
    tables = [bundle[key]["comparison"] for key in ("regression", "classification")]
    comparison = pd.concat(tables, ignore_index=True)
    comparison["Hyperparameters"] = comparison["Hyperparameters"].map(json.dumps)
    return comparison


def feature_importance_report(bundle: dict) -> pd.DataFrame:
    return pd.concat([
        bundle[key]["feature_importance"].assign(Module=key.title())
        for key in ("regression", "classification")
    ], ignore_index=True)


def student_report(result: dict) -> pd.DataFrame:
    summary = {
        "Predicted grade": round(result["grade"], 3),
        "Estimated risk probability": round(result["probability"], 6),
        "Risk category": "At risk" if result["risk"] else "Not flagged",
        "Model version": result["version"],
        "Review": "Educator review required",
    }
    return pd.DataFrame([{**summary, **item} for item in result["recommendations"]])

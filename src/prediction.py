from __future__ import annotations

import pandas as pd


def predict_student(package: dict, values: dict) -> dict:
    features = package["regression_features"]
    row = pd.DataFrame([{name: values[name] for name in features}], columns=features)
    grade = float(package["regression_model"].predict(row)[0])
    probabilities = package["classifier"].predict_proba(row)[0]
    risk_probability = float(probabilities[list(package["classifier"].classes_).index(1)])
    risk = int(risk_probability >= 0.5)
    cluster_row = row[package["cluster_features"]]
    transformed = package["cluster_preprocessor"].transform(cluster_row)
    cluster = int(package["cluster_model"].predict(transformed)[0])
    return {"grade": min(20.0, max(0.0, grade)), "risk": risk,
            "risk_probability": risk_probability, "cluster": cluster, "input": row}

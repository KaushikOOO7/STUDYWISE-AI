from pathlib import Path

import joblib
import pytest
import pandas as pd

from src.data_loader import load_dataset, validate_dataset
from src.recommendations import generate_recommendations
from src.train_models import train_all

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_load_and_schema():
    frame = load_dataset(ROOT / "student-mat.csv")
    assert frame.shape == (395, 33)
    assert frame["G3"].between(0, 20).all()


def test_training_artifacts_and_prediction(tmp_path):
    package = train_all(ROOT / "student-mat.csv", tmp_path / "models", tmp_path / "reports")
    loaded = joblib.load(tmp_path / "models" / "studywise_models.joblib")
    values = load_dataset(ROOT / "student-mat.csv").iloc[0].to_dict()
    values.pop("G1"); values.pop("G2"); values.pop("G3")
    row = pd.DataFrame([{key: values[key] for key in loaded["regression_features"]}])
    assert 0 <= loaded["regression_model"].predict(row)[0] <= 20
    assert loaded["classifier"].predict_proba(row).shape == (1, 2)
    assert loaded["cluster_model"].predict(loaded["cluster_preprocessor"].transform(row[loaded["cluster_features"]])).shape == (1,)
    assert "G1" not in loaded["regression_features"] and "G2" not in loaded["regression_features"]
    assert loaded["regression_metrics"]["MAE"] >= 0
    assert loaded["classification_metrics"]["Recall"] >= 0
    assert (tmp_path / "reports" / "model_comparison.csv").exists()
    assert (tmp_path / "models" / "regression_model.joblib").exists()
    assert (tmp_path / "models" / "classification_model.joblib").exists()
    assert (tmp_path / "models" / "clustering_model.joblib").exists()
    assert len(loaded["classification_metrics"]["confusion_matrix"]) == 2
    assert "at_risk" in loaded["classification_metrics"]["classification_report"]


def test_recommendations_explain_triggers():
    items = generate_recommendations({"studytime": 1, "absences": 12, "failures": 1, "internet": "no"}, 0.8, 1)
    assert {item["action"] for item in items} >= {"Advisor check-in", "Provide offline learning resources", "Offer subject-level tutoring"}
    assert all(item["reason"] for item in items)


def test_csv_delimiters_and_schema_errors(tmp_path):
    original = load_dataset(ROOT / "student-mat.csv").head(8)
    comma_path = tmp_path / "student-comma.csv"
    original.to_csv(comma_path, index=False)
    assert load_dataset(comma_path).shape == (8, 33)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(original.drop(columns=["school"]))
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(original.iloc[0:0])

    invalid_csv = tmp_path / "invalid.csv"
    invalid_csv.write_text('"unfinished,header\n1,2\n', encoding="utf-8")
    with pytest.raises(ValueError, match="valid CSV"):
        load_dataset(invalid_csv)

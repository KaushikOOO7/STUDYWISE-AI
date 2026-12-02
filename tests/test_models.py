import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.artifacts import load_bundle
from src.config import BUNDLE_PATH, DATA_PATH, EARLY_WARNING_FEATURES
from src.data_loader import GRADE_COLUMNS, dataset_fingerprint, load_dataset
from src.prediction import assess_student, explain_student


@pytest.fixture(scope="module")
def saved():
    frame = load_dataset(DATA_PATH)
    bundle = load_bundle(BUNDLE_PATH, dataset_fingerprint(frame))
    return frame, bundle


def test_saved_pipelines_use_the_early_warning_schema(saved):
    frame, bundle = saved
    student = frame[EARLY_WARNING_FEATURES].head(1)
    with threadpool_limits(limits=1):
        result = assess_student(bundle, student)
    for module in ("regression", "classification", "clustering"):
        assert not set(GRADE_COLUMNS).intersection(bundle[module]["features"])
    assert 0 <= result["grade"] <= 20
    assert 0 <= result["probability"] <= 1
    assert result["risk"] == int(result["probability"] >= result["threshold"])
    assert 0 <= result["cluster"] < bundle["clustering"]["cluster_count"]
    assert len(bundle["clustering"]["pca"]) == len(frame)
    assert np.asarray(bundle["classification"]["confusion_matrix"]).sum() == 79


@pytest.mark.parametrize("module,attribute", [("regression", "grade"), ("classification", "probability")])
def test_shap_contributions_sum_to_the_live_prediction(saved, module, attribute):
    frame, bundle = saved
    student = frame[EARLY_WARNING_FEATURES].head(1).copy()
    student["internet"] = None
    with threadpool_limits(limits=1):
        result = assess_student(bundle, student)
        explanation = explain_student(bundle, student, module)
    assert explanation["estimate"] == pytest.approx(result[attribute], abs=1e-10)
    assert explanation["baseline"] + explanation["contributions"]["Contribution"].sum() == pytest.approx(result[attribute], abs=1e-10)
    assert set(explanation["contributions"]["Feature"]) == set(EARLY_WARNING_FEATURES)


def test_incompatible_dataset_fingerprint_is_rejected():
    with pytest.raises(ValueError, match="differs"):
        load_bundle(BUNDLE_PATH, "wrong-fingerprint")

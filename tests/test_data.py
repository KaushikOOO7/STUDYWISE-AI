import pytest

from src.config import DATA_PATH, LEGACY_DATA_PATH
from src.data_loader import load_dataset, parse_batch, validate_dataset


def test_dataset_loads_and_has_expected_shape():
    frame = load_dataset(DATA_PATH, LEGACY_DATA_PATH)
    assert frame.shape == (395, 33)
    assert frame["G3"].lt(10).sum() == 130


def test_validation_rejects_missing_g3():
    frame = load_dataset(DATA_PATH, LEGACY_DATA_PATH).head(1).copy()
    frame.loc[0, "G3"] = None
    with pytest.raises(ValueError, match="G3"):
        validate_dataset(frame)


def test_batch_validation_preserves_line_numbers_and_missing_inputs():
    raw = (
        "studytime;failures;absences;schoolsup;famsup;paid;activities;higher;internet;traveltime\n"
        "2;;12;NO;;no;yes;yes;yes;2\n"
        "2;1;90;no;no;no;yes;yes;yes;2\n"
        "2;1;12;no\n"
    )
    batch = parse_batch(raw.encode())
    assert batch.rows_read == 3
    assert list(batch.valid.index) == [2]
    assert batch.valid.loc[2, "schoolsup"] == "no"
    assert batch.valid["failures"].isna().all()
    assert batch.errors["CSV line"].tolist() == [3, 4]

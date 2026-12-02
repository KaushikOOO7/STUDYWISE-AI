from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = {
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
    "G1", "G2", "G3",
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read either CSV delimiter and validate the known UCI mathematics schema."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        sample = file.read(4096)
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=";,\t,").delimiter
    except csv.Error:
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
    try:
        frame = pd.read_csv(path, sep=delimiter, encoding="utf-8-sig")
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError("Could not parse the dataset as a valid CSV. Check its delimiter, encoding, and row structure.") from exc
    frame.columns = frame.columns.astype(str).str.strip()
    validate_dataset(frame)
    return frame


def validate_dataset(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("The dataset is empty.")
    missing = sorted(EXPECTED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset schema is missing required columns: {', '.join(missing)}")
    if not pd.api.types.is_numeric_dtype(frame["G3"]):
        raise ValueError("Target column G3 must contain numeric grades.")
    if frame["G3"].isna().any() or not frame["G3"].between(0, 20).all():
        raise ValueError("G3 must have complete numeric values in the 0–20 range.")

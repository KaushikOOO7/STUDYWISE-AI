import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

import pandas as pd

from .config import EARLY_WARNING_FEATURES, FEATURE_LABELS, MAX_UPLOAD_BYTES, MAX_UPLOAD_ROWS

GRADE_COLUMNS = ("G1", "G2", "G3")
NUMERIC_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4), "failures": (0, 3),
    "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
    "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5), "absences": (0, 75),
    **dict.fromkeys(GRADE_COLUMNS, (0, 20)),
}
JOBS = ("at_home", "health", "other", "services", "teacher")
CATEGORIES = {
    "school": ("GP", "MS"), "sex": ("F", "M"), "address": ("R", "U"),
    "famsize": ("LE3", "GT3"), "Pstatus": ("A", "T"), "Mjob": JOBS, "Fjob": JOBS,
    "reason": ("course", "home", "other", "reputation"),
    "guardian": ("mother", "father", "other"),
    **dict.fromkeys(
        ("schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"),
        ("no", "yes"),
    ),
}
REQUIRED_COLUMNS = (
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
    *GRADE_COLUMNS,
)
ERROR_COLUMNS = ["CSV line", "Column", "Problem"]


@dataclass(frozen=True)
class BatchInput:
    valid: pd.DataFrame
    errors: pd.DataFrame
    rows_read: int


def read_csv(content: bytes, required: tuple | list) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Parse a CSV with physical line numbers and a bounded upload size."""
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("The file exceeds the 5 MB CSV limit.")
    try:
        source = StringIO(content.decode("utf-8-sig"), newline="")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the CSV with UTF-8 encoding and try again.") from exc
    first_line = source.readline()
    source.seek(0)
    try:
        dialect = csv.Sniffer().sniff(first_line, delimiters=",;")
    except csv.Error:
        dialect = csv.excel

    records = []
    lines = []
    errors = []
    count = 0
    reader = csv.reader(source, dialect=dialect, strict=True)
    try:
        headers = [name.strip() for name in next(reader, [])]
        if not headers or any(not name for name in headers):
            raise ValueError("The CSV needs a header with nonempty column names.")
        if len(set(headers)) != len(headers):
            raise ValueError("The CSV header contains duplicate column names.")
        _require_columns(headers, required)
        while True:
            line = reader.line_num + 1
            record = next(reader, None)
            if record is None:
                break
            if not record:
                continue
            count += 1
            if count > MAX_UPLOAD_ROWS:
                raise ValueError(f"The CSV exceeds the {MAX_UPLOAD_ROWS:,}-record limit.")
            if len(record) != len(headers):
                errors.append((line, "Row", f"Expected {len(headers)} fields, found {len(record)}."))
                continue
            records.append(record)
            lines.append(line)
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV syntax near line {reader.line_num}: {exc}") from exc
    if not count:
        raise ValueError("The CSV has a header but no student records.")
    frame = pd.DataFrame(records, index=pd.Index(lines, name="CSV line"), columns=headers)
    return frame, pd.DataFrame(errors, columns=ERROR_COLUMNS), count


def _require_columns(actual, required) -> None:
    missing = [name for name in required if name not in actual]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")


def _validate_values(frame: pd.DataFrame, columns, required_values=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = pd.DataFrame(index=frame.index)
    errors = []
    for name in columns:
        values = frame[name].astype("string").str.strip()
        empty = values.isna() | values.eq("")
        if name in NUMERIC_RANGES:
            low, high = NUMERIC_RANGES[name]
            number = pd.to_numeric(values, errors="coerce").astype(float)
            valid = number.between(low, high) & number.round().eq(number)
            result[name] = number
            expectation = f"Use a whole number from {low} to {high}."
        else:
            options = CATEGORIES[name]
            normalise = {option.casefold(): option for option in options}
            result[name] = values.str.casefold().map(normalise).astype(object)
            valid = result[name].notna()
            expectation = f"Use one of {', '.join(options)}."
        if name not in required_values:
            valid = valid | empty
        errors.extend((line, name, expectation) for line in frame.index[~valid])
    return result, pd.DataFrame(errors, columns=ERROR_COLUMNS)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("The dataset is empty.")
    if not frame.columns.is_unique:
        raise ValueError("The dataset contains duplicate column names.")
    _require_columns(frame.columns, REQUIRED_COLUMNS)
    result, errors = _validate_values(frame, REQUIRED_COLUMNS, ("G3",))
    _raise_first(errors)
    return result


def _raise_first(errors: pd.DataFrame) -> None:
    if not errors.empty:
        line, column, problem = errors.iloc[0]
        raise ValueError(f"Row or CSV line {line}, {column}: {problem} ({len(errors)} issue(s)).")


def parse_dataset(content: bytes) -> pd.DataFrame:
    frame, structural, _ = read_csv(content, REQUIRED_COLUMNS)
    _raise_first(structural)
    return validate_dataset(frame).reset_index(drop=True)


def dataset_path(primary: Path, fallback: Path | None = None) -> Path:
    for path in (primary, fallback):
        if path is not None and path.is_file():
            return path
    raise FileNotFoundError("The student-mat.csv dataset could not be found.")


def load_dataset(primary: Path, fallback: Path | None = None) -> pd.DataFrame:
    return parse_dataset(dataset_path(primary, fallback).read_bytes())


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    return sha256(frame[list(REQUIRED_COLUMNS)].to_csv(index=False).encode()).hexdigest()


def validate_students(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not frame.columns.is_unique or not frame.index.is_unique:
        raise ValueError("Student input requires unique columns and row identifiers.")
    _require_columns(frame.columns, EARLY_WARNING_FEATURES)
    values, errors = _validate_values(frame, EARLY_WARNING_FEATURES)
    empty_rows = values.index[values.isna().all(axis=1) & ~values.index.isin(errors["CSV line"])]
    blanks = pd.DataFrame(
        [(line, "Row", "Provide at least one model input.") for line in empty_rows],
        columns=ERROR_COLUMNS,
    )
    errors = pd.concat([errors, blanks], ignore_index=True)
    return values.loc[~values.index.isin(errors["CSV line"])], errors


def validate_student(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) != 1:
        raise ValueError("Provide exactly one student for an individual prediction.")
    values, errors = validate_students(frame)
    if not errors.empty:
        _, field, problem = errors.iloc[0]
        label = FEATURE_LABELS.get(field)
        raise ValueError(f"{label} · {problem}" if label else problem)
    return values


def parse_batch(content: bytes) -> BatchInput:
    frame, structural, count = read_csv(content, EARLY_WARNING_FEATURES)
    values, errors = validate_students(frame)
    errors = pd.concat([structural, errors], ignore_index=True).sort_values("CSV line", kind="stable")
    return BatchInput(values, errors.reset_index(drop=True), count)

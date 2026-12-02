import json

import pandas as pd

from src.config import GRADE_CUTOFF, STUDY_BANDS
from src.data_loader import CATEGORIES, GRADE_COLUMNS, NUMERIC_RANGES


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", double_precision=15))


def integer(query, name: str, low: int, high: int, default: int) -> int:
    try:
        value = int(query.get(name, default))
        if low <= value <= high:
            return value
    except ValueError:
        pass
    raise ValueError(f"{name} must be a whole number from {low} to {high}.")


def filter_students(frame: pd.DataFrame, query) -> pd.DataFrame:
    low = integer(query, "min_grade", 0, 20, 0)
    high = integer(query, "max_grade", 0, 20, 20)
    if low > high:
        raise ValueError("Minimum grade must be less than or equal to maximum grade.")
    mask = frame["G3"].between(low, high)
    for field in ("school", "schoolsup"):
        value = query.get(field)
        if value:
            if value not in CATEGORIES[field]:
                raise ValueError(f"Unknown value for {field}.")
            mask &= frame[field].eq(value)
    if query.get("studytime"):
        mask &= frame["studytime"].eq(integer(query, "studytime", 1, 4, 1))
    if query.get("max_absences"):
        mask &= frame["absences"].le(integer(query, "max_absences", 0, 75, 75))
    return frame.loc[mask]


def _number(value):
    return float(value) if pd.notna(value) else None


def _histogram(values: pd.Series, bins) -> list[dict]:
    counts = values.value_counts().reindex(bins, fill_value=0)
    return [{"label": value, "count": int(count)} for value, count in counts.items()]


def _group_means(frame: pd.DataFrame, column: str, labels=None) -> list[dict]:
    group = frame.groupby(column)["G3"].agg(["mean", "size"])
    return [
        {"label": labels.get(value, value) if labels else value, "grade": float(row["mean"]), "count": int(row["size"])}
        for value, row in group.iterrows()
    ]


def cohort_summary(frame: pd.DataFrame) -> dict:
    total = len(frame)
    at_risk = int(frame["G3"].lt(GRADE_CUTOFF).sum())
    with_failures = frame["failures"].gt(0)
    without_failures = frame["failures"].eq(0)
    attendance = frame["absences"].ge(10)
    bands = pd.cut(frame["absences"], [-1, 0, 4, 9, 19, 75], labels=["0", "1–4", "5–9", "10–19", "20+"])
    return {
        "total": total, "at_risk": at_risk, "at_or_above": total - at_risk,
        "mean_grade": _number(frame["G3"].mean()), "median_absences": _number(frame["absences"].median()),
        "schools": int(frame["school"].nunique()), "columns": len(frame.columns),
        "distribution": {grade: _histogram(frame[grade], range(21)) for grade in GRADE_COLUMNS},
        "periods": [{"label": grade, "grade": _number(frame[grade].mean())} for grade in GRADE_COLUMNS],
        "study": _group_means(frame, "studytime", STUDY_BANDS),
        "school_support": _group_means(frame, "schoolsup", {"yes": "Reported", "no": "None reported"}),
        "family_support": _group_means(frame, "famsup", {"yes": "Reported", "no": "None reported"}),
        "absences": _histogram(bands, list(bands.cat.categories)),
        "insights": {
            "frequent_absences": int(attendance.sum()),
            "previous_failures": {
                "with": _number(frame.loc[with_failures, "G3"].mean()),
                "without": _number(frame.loc[without_failures, "G3"].mean()),
                "with_count": int(with_failures.sum()),
                "without_count": int(without_failures.sum()),
            },
        },
    }


def describe_dataset(frame: pd.DataFrame, query) -> dict:
    field = query.get("field", "G3")
    if field not in frame:
        raise ValueError("Choose a field from the dataset.")
    page_size = integer(query, "page_size", 1, 100, 15)
    requested_page = integer(query, "page", 1, 10000, 1)
    pages = max(1, (len(frame) + page_size - 1) // page_size)
    page = min(requested_page, pages)
    start = (page - 1) * page_size
    values = frame[field]
    numeric = field in NUMERIC_RANGES
    if numeric:
        low, high = NUMERIC_RANGES[field]
        frequency = _histogram(values, range(low, high + 1))
    else:
        frequency = _histogram(values, CATEGORIES[field])
    stats = values.describe()
    return {
        "total": len(frame), "page": page, "pages": pages, "page_size": page_size,
        "columns": list(frame), "rows": records(frame.iloc[start:start + page_size]),
        "missing": int(frame.isna().to_numpy().sum()), "duplicates": int(frame.duplicated().sum()),
        "quality": [
            {"Field": name, "Type": "Numeric" if name in NUMERIC_RANGES else "Categorical",
             "Missing": int(frame[name].isna().sum()), "Distinct values": int(frame[name].nunique())}
            for name in frame
        ],
        "field": field, "distribution": frequency,
        "statistics": [
            {"Statistic": name, "Value": _number(value) if numeric else (str(value) if pd.notna(value) else None)}
            for name, value in stats.items()
        ],
    }

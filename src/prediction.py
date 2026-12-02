from functools import partial

import pandas as pd

from .config import RISK_THRESHOLD
from .data_loader import validate_student
from .evaluation import grade_estimates, risk_probabilities
from .explainability import local_contributions
from .recommendations import generate_recommendations


def predict_grade(model, student: pd.DataFrame) -> float:
    return float(grade_estimates(model, student)[0])


def predict_risk(model, student: pd.DataFrame, threshold=RISK_THRESHOLD) -> tuple[int, float]:
    probability = float(risk_probabilities(model, student)[0])
    return int(probability >= threshold), probability


def assess_student(bundle: dict, student: pd.DataFrame) -> dict:
    student = validate_student(student)
    grade = predict_grade(bundle["regression"]["pipeline"], student)
    classifier = bundle["classification"]
    flag, probability = predict_risk(classifier["pipeline"], student, classifier["threshold"])
    clusters = bundle["clustering"]
    profile = clusters["preprocessor"].transform(student[clusters["features"]])
    cluster = int(clusters["model"].predict(profile)[0])
    return {
        "grade": grade, "risk": flag, "probability": probability, "cluster": cluster,
        "recommendations": generate_recommendations(student.iloc[0].to_dict(), probability, flag, grade),
        "version": bundle["meta"]["version"], "threshold": classifier["threshold"],
    }


def explain_student(bundle: dict, student: pd.DataFrame, module: str) -> dict:
    student = validate_student(student)
    package = bundle[module]
    predict = grade_estimates if module == "regression" else risk_probabilities
    return local_contributions(partial(predict, package["pipeline"]), student, package["background"])


def predict_batch(bundle: dict, students: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "CSV line", "Predicted grade", "Estimated risk probability", "Risk category",
        "Recommendations", "Model version",
    ]
    if students.empty:
        return pd.DataFrame(columns=columns)
    grades = grade_estimates(bundle["regression"]["pipeline"], students)
    probabilities = risk_probabilities(bundle["classification"]["pipeline"], students)
    records = []
    for (line, student), grade, probability in zip(students.iterrows(), grades, probabilities, strict=True):
        flagged = probability >= bundle["classification"]["threshold"]
        suggestions = generate_recommendations(student.to_dict(), probability, flagged, grade)
        records.append((
            line, round(float(grade), 3), round(float(probability), 6),
            "At risk" if flagged else "Not flagged",
            "\n".join(
                f"{item['title']} [{item['priority']} | {item['monitoring_period']}] — "
                f"{item['suggested_action']} Pattern: {item['pattern']} Reason: {item['reason']}"
                for item in suggestions
            ),
            bundle["meta"]["version"],
        ))
    return pd.DataFrame(records, columns=columns)

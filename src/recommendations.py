import pandas as pd

from .config import GRADE_CUTOFF, STUDY_BANDS


def generate_recommendations(
    student: dict, risk_probability: float, predicted_risk: int, predicted_grade: float | None = None,
) -> list[dict[str, str]]:
    """Apply reviewable rules to model outputs and supplied educational information."""
    items = []

    def add(title, reason, pattern, action, priority, period):
        items.append({
            "title": title, "reason": reason, "pattern": pattern,
            "suggested_action": action, "priority": priority, "monitoring_period": period,
        })

    if predicted_risk:
        add("Academic advisor check-in", "Review the estimate alongside classroom evidence.",
            f"Estimated risk is {risk_probability:.1%}.",
            "Meet with the student and agree on one mathematics goal.", "High", "Within 1 week")
    if predicted_grade is not None and predicted_grade < GRADE_CUTOFF:
        add("Review current mathematics work", "Recent work can help verify the grade estimate and identify a specific topic.",
            f"Estimated final grade is {predicted_grade:.1f}/20.",
            "Review two recent assignments and choose a skill to revisit together.", "High", "1–2 weeks")
    study = student.get("studytime")
    if pd.notna(study) and study <= 2:
        add("Personalised study schedule", "Short, regular sessions can give practice a predictable routine.",
            f"Reported weekly study time is {STUDY_BANDS[int(study)]}.",
            "Agree on three short weekly practice sessions with a mix of worked examples and retrieval.", "Medium", "3 weeks")
    failures = student.get("failures")
    if pd.notna(failures) and failures >= 1:
        add("Subject-level tutoring", "Earlier difficulties can help an educator target a review.",
            f"{int(failures)} previous class failure(s) reported.",
            "Use a short mathematics check to pick topics for a tutoring session.", "Medium", "3–4 weeks")
    absences = student.get("absences")
    if pd.notna(absences) and absences >= 10:
        add("Attendance support", "Missed lessons can leave gaps in access to course material.",
            f"{int(absences)} school absences reported.",
            "Ask about access barriers, share missed material and agree on a catch-up plan.", "High", "2 weeks")
    if student.get("schoolsup") == "no" and predicted_risk:
        add("Explore school academic support", "A school contact can help coordinate additional support.",
            "School support was reported as unavailable and the model flagged risk.",
            "Check availability of an academic mentor or mathematics support session.", "Medium", "2 weeks")
    if student.get("famsup") == "no":
        add("Mentoring or peer learning", "A school-based group can provide a regular opportunity to practise.",
            "Family educational support was reported as unavailable.",
            "Offer an opt-in peer practice group with an educator check-in.", "Medium", "3 weeks")
    if student.get("internet") == "no":
        add("Offline learning resources", "Support materials should be reachable with the student's current resources.",
            "Home internet was reported as unavailable.",
            "Provide printed mathematics exercises and a worked answer sheet.", "Medium", "2 weeks")
    if not items:
        add("Regular academic progress review", "A scheduled review keeps support responsive to new evidence.",
            "The supplied inputs did not trigger a targeted suggestion.",
            "Review the next mathematics assessment with the student.", "Routine", "4 weeks")
    order = {"High": 0, "Medium": 1, "Routine": 2}
    return sorted(items, key=lambda item: order[item["priority"]])

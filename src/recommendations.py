from __future__ import annotations

from typing import Any


def generate_recommendations(student: dict[str, Any], risk_probability: float, predicted_risk: int) -> list[dict[str, str]]:
    """Transparent supportive suggestions; never a diagnosis or consequential decision."""
    items: list[dict[str, str]] = []
    if predicted_risk:
        items.append({"action": "Advisor check-in", "reason": "The model's estimated risk is above the configured decision threshold; review context with the student."})
    if int(student.get("studytime", 3)) <= 2:
        items.append({"action": "Co-create a weekly study plan", "reason": "The reported study-time category is at the lower end of this dataset's scale."})
    if int(student.get("absences", 0)) >= 10:
        items.append({"action": "Explore attendance support", "reason": "The reported absence count is elevated relative to a typical term in this dataset; discuss barriers without assumptions."})
    if int(student.get("failures", 0)) >= 1:
        items.append({"action": "Offer subject-level tutoring", "reason": "Previous course failures are reported; targeted academic support may be useful."})
    if str(student.get("schoolsup", "no")).lower() == "no" and risk_probability >= 0.3:
        items.append({"action": "Discuss school-based academic support", "reason": "The student reports no current school support and the model estimate suggests a supportive conversation may be appropriate."})
    if str(student.get("famsup", "no")).lower() == "no":
        items.append({"action": "Offer mentoring or peer learning", "reason": "Family educational support is not currently reported; offer school-based alternatives without making assumptions."})
    if str(student.get("internet", "yes")).lower() == "no":
        items.append({"action": "Provide offline learning resources", "reason": "The student reports limited internet access, so offline materials could reduce access barriers."})
    if not items:
        items.append({"action": "Continue periodic supportive check-ins", "reason": "No specific rule was triggered; maintain a strengths-based review of progress."})
    return items

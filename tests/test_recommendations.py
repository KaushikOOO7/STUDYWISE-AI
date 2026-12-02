from src.recommendations import generate_recommendations


def test_recommendation_contains_triggered_actions():
    student = {
        "studytime": 1, "failures": 2, "absences": 12,
        "schoolsup": "no", "famsup": "no", "internet": "no",
    }
    items = generate_recommendations(student, 0.78, 1)
    actions = {item["title"] for item in items}
    assert {"Academic advisor check-in", "Personalised study schedule", "Subject-level tutoring", "Attendance support"} <= actions
    assert all(item["suggested_action"] and item["reason"] and item["monitoring_period"] for item in items)


def test_missing_inputs_do_not_trigger_a_targeted_support_rule():
    items = generate_recommendations({}, 0.15, 0, predicted_grade=12)
    assert [item["title"] for item in items] == ["Regular academic progress review"]

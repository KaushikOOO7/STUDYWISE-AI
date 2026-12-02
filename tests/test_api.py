import asyncio
import csv
import json
from io import StringIO
from urllib.parse import urlsplit

import pytest

from backend.app import app
from src.config import MAX_UPLOAD_BYTES


@pytest.fixture(scope="module")
def call():
    async def send_request(url, content):
        messages = []
        target = urlsplit(url)

        async def receive():
            return {"type": "http.request", "body": content or b"", "more_body": False}

        async def send(message):
            messages.append(message)

        await app({
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http",
            "method": "GET" if content is None else "POST", "path": target.path, "root_path": "",
            "query_string": target.query.encode(), "headers": [],
        }, receive, send)
        response = messages[0]
        downloaded = b"".join(message.get("body", b"") for message in messages[1:])
        return response["status"], dict(response["headers"]), downloaded

    with asyncio.Runner() as runner:
        lifespan = app.router.lifespan_context(app)
        runner.run(lifespan.__aenter__())
        try:
            yield lambda url, content=None: runner.run(send_request(url, content))
        finally:
            runner.run(lifespan.__aexit__(None, None, None))


def data(call, path, content=None, expected=200):
    status, _, body = call(path, content)
    assert status == expected, body
    return json.loads(body)


def test_startup_dashboard_and_dataset_exports(call):
    status = data(call, "/api/health")
    assert status["dataset"] and status["models"]
    dashboard = data(call, "/api/dashboard")
    assert dashboard["models"]["metadata"]["version"] == status["version"]
    assert dashboard["cohort"]["total"] == 395
    assert dashboard["cohort"]["at_risk"] == 130
    selection = "school=MS&min_grade=10"
    dataset = data(call, f"/api/dataset?{selection}&page=2&page_size=3&field=schoolsup")
    assert dataset["page"] == 2
    assert len(dataset["rows"]) == 3
    assert dataset["missing"] == 0
    assert all(row["school"] == "MS" and row["G3"] >= 10 for row in dataset["rows"])
    assert data(call, f"/api/analytics?{selection}")["cohort"]["total"] == dataset["total"]
    response, headers, body = call(f"/api/dataset/export?{selection}")
    assert response == 200 and b"attachment" in headers[b"content-disposition"]
    assert len(list(csv.DictReader(StringIO(body.decode())))) == dataset["total"]


def test_real_assessment_and_csv(call):
    schema = data(call, "/api/schema")
    result = data(call, "/api/assessment", json.dumps(schema["sample"]).encode())
    assert 0 <= result["grade"] <= 20
    assert result["risk"] == (result["probability"] >= result["threshold"])
    assert len(result["explanations"]["classification"]["contributions"]) == len(schema["fields"])
    assert "Attendance support" in {item["title"] for item in result["recommendations"]}
    csv_rows = list(csv.DictReader(StringIO(result["csv"])))
    assert len(csv_rows) == len(result["recommendations"])
    assert float(csv_rows[0]["Predicted grade"]) == round(result["grade"], 3)
    assert data(call, "/api/assessment", b"{}", 422)["error"] == "Provide at least one model input."
    assert data(call, "/api/assessment", b'{"G1":19}', 422)["error"]
    assert data(call, "/api/assessment", b'{"absences":NaN,"studytime":2}', 422)["error"]


def test_batch_upload_and_prediction_download(call):
    response, headers, template = call("/api/reports/batch_template")
    assert response == 200 and b"attachment" in headers[b"content-disposition"]
    body = template + b"2,1,12,no,no,no,yes,yes,yes,2\n2,0,90,no,yes,no,yes,yes,yes,2\n4,0,0,no,yes,no,yes,yes,yes,2\n"
    result = data(call, "/api/batch", body)
    assert (result["rows_read"], result["scored"], result["invalid"]) == (3, 2, 1)
    predictions = list(csv.DictReader(StringIO(result["csv"])))
    problems = list(csv.DictReader(StringIO(result["errors_csv"])))
    assert [row["CSV line"] for row in predictions] == ["2", "4"]
    assert problems[0]["CSV line"] == "3"
    assert "Attendance support" in predictions[0]["Recommendations"]
    assert data(call, "/api/batch", b"0" * (MAX_UPLOAD_BYTES + 1), 413)["error"]


def test_clustering_explainability_and_model_lab(call):
    groups = data(call, "/api/clusters")
    assert sum(group["Count"] for group in groups["distribution"]) == len(groups["pca"]) == 395
    assert 0 < groups["silhouette"] < 1
    explanations = data(call, "/api/explainability")
    assert len(explanations["regression"]["importance"]) == 10
    models = data(call, "/api/models")
    assert len(models["grade_holdout"]) == 79
    assert len(models["comparison"]) >= 8
    assert models["roc"][0] == {"False positive rate": 0, "True positive rate": 0}
    exported = data(call, "/api/reports/model_metrics")
    assert exported["classification"]["confusion_matrix"] == models["classification"]["confusion_matrix"]

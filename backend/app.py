from contextlib import asynccontextmanager
import json
import logging
from math import isfinite

import pandas as pd
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from src.artifacts import load_bundle
from src.config import (
    BUNDLE_PATH, DATA_PATH, EARLY_WARNING_FEATURES, FEATURE_LABELS, GRADE_CUTOFF,
    LEGACY_DATA_PATH, MAX_UPLOAD_BYTES, MAX_UPLOAD_ROWS, ROOT, SOURCE_NAME, SOURCE_URL, STUDY_BANDS, TRAVEL_BANDS,
)
from src.data_loader import CATEGORIES, NUMERIC_RANGES, dataset_fingerprint, load_dataset, parse_batch
from src.prediction import assess_student, explain_student, predict_batch
from src.reporting import (
    csv_bytes, feature_importance_report, json_bytes, model_comparison, model_summary, student_report,
)
from src.training import training_status

from .analytics import cohort_summary, describe_dataset, filter_students, records

LOG = logging.getLogger("uvicorn.error")
WEB = ROOT / "frontend" / "dist"
SOURCE = {"name": SOURCE_NAME, "url": SOURCE_URL, "cutoff": GRADE_CUTOFF}


@asynccontextmanager
async def lifespan(app):
    app.state.dataset = None
    app.state.bundle = None
    app.state.dataset_error = None
    app.state.model_error = None
    try:
        app.state.dataset = frame = load_dataset(DATA_PATH, LEGACY_DATA_PATH)
        LOG.info("Loaded %s student records", len(frame))
    except (OSError, ValueError) as exc:
        app.state.dataset_error = str(exc)
        LOG.error("Dataset unavailable: %s", exc)
    if app.state.dataset is not None:
        try:
            app.state.bundle = load_bundle(BUNDLE_PATH, dataset_fingerprint(frame))
            LOG.info("Loaded saved model %s", app.state.bundle["meta"]["version"])
        except (OSError, ValueError) as exc:
            app.state.model_error = "Run ./run.sh or train.py --retrain to prepare compatible models."
            LOG.error("Models unavailable: %s", exc)
    with threadpool_limits(limits=1):
        yield


def _dataset(request):
    state = request.app.state
    if state.dataset is None:
        raise HTTPException(503, state.dataset_error)
    return state.dataset


def _bundle(request):
    _dataset(request)
    state = request.app.state
    if state.bundle is None:
        raise HTTPException(503, state.model_error)
    return state.bundle


def health(request):
    state = request.app.state
    bundle = state.bundle
    return JSONResponse({
        "dataset": state.dataset is not None, "models": bundle is not None,
        "version": bundle["meta"]["version"] if bundle else None,
        "trained_at": bundle["meta"]["trained_at"] if bundle else None,
        "error": state.dataset_error or state.model_error,
    })


def dashboard(request):
    state = request.app.state
    dataset = _dataset(request)
    bundle = state.bundle
    return JSONResponse({
        "cohort": cohort_summary(filter_students(dataset, request.query_params)),
        "source": SOURCE, "models": model_summary(bundle) if bundle else None,
    })


def analytics(request):
    frame = _dataset(request)
    filtered = filter_students(frame, request.query_params)
    return JSONResponse({"cohort": cohort_summary(filtered), "source": SOURCE, "total": len(frame)})


def dataset(request):
    frame = _dataset(request)
    return JSONResponse(describe_dataset(filter_students(frame, request.query_params), request.query_params))


def dataset_export(request):
    return _attachment(csv_bytes(filter_students(_dataset(request), request.query_params)), "studywise_dataset.csv")


def schema(_request):
    bands = {"studytime": STUDY_BANDS, "traveltime": TRAVEL_BANDS}
    sample = dict(
        studytime=2, failures=1, absences=12, schoolsup="no", famsup="no", paid="no",
        activities="yes", higher="yes", internet="yes", traveltime=2,
    )
    fields = []
    for name in EARLY_WARNING_FEATURES:
        options = None
        if name in bands:
            options = [{"value": value, "label": label} for value, label in bands[name].items()]
        elif name in CATEGORIES:
            options = [{"value": value, "label": value.title()} for value in CATEGORIES[name]]
        fields.append({
            "name": name, "label": FEATURE_LABELS[name], "range": NUMERIC_RANGES.get(name), "options": options,
        })
    return JSONResponse({
        "fields": fields, "sample": sample, "labels": FEATURE_LABELS,
        "max_upload_bytes": MAX_UPLOAD_BYTES, "max_upload_rows": MAX_UPLOAD_ROWS,
    })


async def _read_upload(request, limit, detail):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, detail)
        body.extend(chunk)
    return bytes(body)


def _assess(bundle, payload):
    if not isinstance(payload, dict) or set(payload) - set(EARLY_WARNING_FEATURES):
        raise ValueError("Provide an object using the student input fields.")
    if any(value is not None and type(value) not in (int, float, str) for value in payload.values()):
        raise ValueError("Student input values must be numbers, text or null.")
    if any(type(value) is float and not isfinite(value) for value in payload.values()):
        raise ValueError("Use a finite number for each numeric input.")
    student = pd.DataFrame([{name: payload.get(name) for name in EARLY_WARNING_FEATURES}])
    result = assess_student(bundle, student)
    explanations = {}
    for name in ("regression", "classification"):
        explanation = explain_student(bundle, student, name)
        explanations[name] = {**explanation, "contributions": records(explanation["contributions"])}
    group = bundle["clustering"]["distribution"].set_index("Cluster").loc[result["cluster"]]
    return {
        **result, "cluster_profile": group["Profile"], "explanations": explanations,
        "imputed": int((student.isna() | student.astype(str).apply(lambda column: column.str.strip().eq(""))).sum().sum()),
        "grade_mae": bundle["regression"]["test_metrics"]["MAE"],
        "csv": csv_bytes(student_report(result)).decode(),
    }


async def assessment(request):
    bundle = _bundle(request)
    body = await _read_upload(request, 16 * 1024, "Student input exceeds 16 kB.")
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(422, "Provide a valid JSON object.") from exc
    return JSONResponse(await run_in_threadpool(_assess, bundle, payload))


def _score_batch(bundle, body):
    data = parse_batch(body)
    predictions = predict_batch(bundle, data.valid)
    return {
        "rows_read": data.rows_read, "scored": len(predictions),
        "flagged": int(predictions["Risk category"].eq("At risk").sum()),
        "invalid": int(data.errors["CSV line"].nunique()),
        "results": records(predictions.drop(columns=["Recommendations"])),
        "errors": records(data.errors),
        "csv": csv_bytes(predictions).decode(), "errors_csv": csv_bytes(data.errors).decode(),
        "version": bundle["meta"]["version"],
    }


async def batch(request):
    bundle = _bundle(request)
    body = await _read_upload(request, MAX_UPLOAD_BYTES, "The file exceeds the 5 MB CSV limit.")
    return JSONResponse(await run_in_threadpool(_score_batch, bundle, body))


def clusters(request):
    model = _bundle(request)["clustering"]
    return JSONResponse({
        "count": model["cluster_count"], "silhouette": model["silhouette"], "variance": model["pca_variance"],
        **{key: records(model[key]) for key in ["distribution", "profiles", "diagnostics", "pca"]},
    })


def explainability(request):
    bundle = _bundle(request)
    return JSONResponse({
        name: {
            "model": bundle[name]["model_name"],
            "importance": records(bundle[name]["feature_importance"].assign(
                Label=lambda frame: frame["Feature"].map(FEATURE_LABELS),
            )),
            "native": records(bundle[name]["native_importance"]),
        }
        for name in ("regression", "classification")
    })


def laboratory(request):
    bundle = _bundle(request)
    classification = bundle["classification"]
    return JSONResponse({
        **model_summary(bundle), "status": training_status(), "comparison": records(model_comparison(bundle)),
        "grade_holdout": records(bundle["regression"]["predictions"]),
        "history": bundle["history"],
        **{key: records(classification[key]) for key in ("roc", "precision_recall", "calibration", "subgroup_audit", "threshold_curve")},
    })


def _attachment(content, filename):
    mime = "text/csv" if filename.endswith(".csv") else "application/json"
    return Response(content, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def report(request):
    name = request.path_params["name"]
    if name == "batch_template":
        return _attachment(csv_bytes(pd.DataFrame(columns=EARLY_WARNING_FEATURES)), "batch_template.csv")
    bundle = _bundle(request)
    if name == "model_metrics":
        return _attachment(json_bytes(model_summary(bundle)), "model_metrics.json")
    if name == "cluster_profiles":
        return _attachment(csv_bytes(bundle["clustering"]["profiles"]), "cluster_profiles.csv")
    exports = {"model_comparison": model_comparison, "feature_importance": feature_importance_report}
    if name not in exports:
        raise HTTPException(404, "Unknown report.")
    return _attachment(csv_bytes(exports[name](bundle)), f"{name}.csv")


def frontend(_request):
    if not (WEB / "index.html").is_file():
        return HTMLResponse("<h1>STUDYWISE AI</h1><p>Build the dashboard with ./setup.sh or npm --prefix frontend run build.</p>", 503)
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


async def api_error(_request, exc):
    status = exc.status_code if isinstance(exc, HTTPException) else 422
    return JSONResponse({"error": str(exc.detail if isinstance(exc, HTTPException) else exc)}, status_code=status)


api = [
    Route("/health", health), Route("/dashboard", dashboard), Route("/analytics", analytics),
    Route("/dataset", dataset), Route("/dataset/export", dataset_export),
    Route("/schema", schema), Route("/assessment", assessment, methods=["POST"]),
    Route("/batch", batch, methods=["POST"]), Route("/clusters", clusters),
    Route("/explainability", explainability), Route("/models", laboratory), Route("/reports/{name}", report),
]
app = Starlette(
    lifespan=lifespan, exception_handlers={HTTPException: api_error, ValueError: api_error},
    routes=[Mount("/api", routes=api), Mount("/assets", StaticFiles(directory=WEB / "assets", check_dir=False)),
            Route("/{page:path}", frontend)],
)

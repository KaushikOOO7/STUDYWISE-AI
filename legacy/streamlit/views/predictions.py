from hashlib import sha256

import pandas as pd
import streamlit as st

from components.charts import chart, contribution_plot
from components.layout import download, metrics, section
from src.config import EARLY_WARNING_FEATURES, FEATURE_LABELS, GRADE_CUTOFF, STUDY_BANDS, TRAVEL_BANDS
from src.data_loader import CATEGORIES, NUMERIC_RANGES, parse_batch
from src.prediction import assess_student, explain_student, predict_batch
from src.reporting import csv_bytes, student_report

FORM_GROUPS = {
    "Academic information": ["studytime", "failures", "absences", "schoolsup"],
    "Learning environment": ["famsup", "paid", "activities", "higher", "internet", "traveltime"],
}
COHORT_FIELDS = {
    "school": {"GP": "GP · Gabriel Pereira", "MS": "MS · Mousinho da Silveira"},
    "sex": {"F": "Female (F)", "M": "Male (M)"},
    "address": {"R": "Rural (R)", "U": "Urban (U)"},
}
FORM_LABELS = {"Study time": STUDY_BANDS, "Travel time": TRAVEL_BANDS}


def get_assessment(bundle):
    stored = st.session_state.get("student_assessment")
    if stored and stored["result"]["version"] == bundle["meta"]["version"]:
        return stored
    return None


def _control(container, feature, default, key):
    label = FEATURE_LABELS[feature]
    bands = {"studytime": STUDY_BANDS, "traveltime": TRAVEL_BANDS}.get(feature)
    if bands:
        options = [None, *bands]
        return container.selectbox(
            label, options, index=options.index(default), format_func=lambda value: bands.get(value, "Not provided"),
            key=key,
        )
    if feature in NUMERIC_RANGES:
        low, high = NUMERIC_RANGES[feature]
        return container.number_input(
            label, min_value=low, max_value=high, value=default, step=1, placeholder="Not provided", key=key,
        )
    options = [None, *CATEGORIES[feature]]
    return container.selectbox(
        label, options, index=options.index(default), format_func=lambda value: value.title() if value else "Not provided",
        key=key,
    )


def assessment_form(bundle, key, *, expanded):
    earlier = get_assessment(bundle)
    prior = earlier["inputs"] if earlier else {}
    values, context = {}, {}
    with st.expander("Student assessment form", expanded=expanded):
        with st.form(f"{key}_form"):
            st.caption("Enter available information. The model imputes omitted fields and works without earlier period grades.")
            for title, features in FORM_GROUPS.items():
                st.markdown(f"**{title}**")
                columns = st.columns(2)
                for index, feature in enumerate(features):
                    values[feature] = _control(columns[index % 2], feature, prior.get(feature), f"{key}_{feature}")
            with st.expander("Student information for cohort comparison"):
                st.caption("Optional. These fields select an observed comparison group and are excluded from predictions and downloads.")
                columns = st.columns(2)
                old_context = earlier["context"] if earlier else {}
                for index, (feature, mapping) in enumerate(COHORT_FIELDS.items()):
                    options = [None, *mapping]
                    context[feature] = columns[index % 2].selectbox(
                        FEATURE_LABELS[feature], options, index=options.index(old_context.get(feature)),
                        format_func=lambda value, labels=mapping: labels.get(value, "All"), key=f"{key}_cohort_{feature}",
                    )
                age_low, age_high = NUMERIC_RANGES["age"]
                context["age"] = columns[1].number_input(
                    "Age", age_low, age_high, value=old_context.get("age"), step=1,
                    placeholder="All ages", key=f"{key}_cohort_age",
                )
            submitted = st.form_submit_button("Run student assessment", icon=":material/auto_graph:",
                                              type="primary", width="stretch")
        if submitted:
            try:
                result = assess_student(bundle, pd.DataFrame([values], columns=EARLY_WARNING_FEATURES))
            except ValueError as exc:
                st.error(str(exc))
                return earlier
            earlier = {"inputs": values, "context": context, "result": result, "explanations": {}}
            st.session_state["student_assessment"] = earlier
    return earlier


def _cohort_context(frame, context):
    specified = {name: value for name, value in context.items() if value is not None}
    if not specified or frame is None:
        return
    cohort = frame
    for name, value in specified.items():
        cohort = cohort.loc[cohort[name].eq(value)]
    if len(cohort) < 10:
        st.caption(f"The requested comparison matches {len(cohort)} records. Group statistics require at least 10 records.")
    else:
        st.caption(f"Observed comparison group · {len(cohort)} records · mean final grade {cohort['G3'].mean():.2f}/20 · "
                   f"{cohort['G3'].lt(GRADE_CUTOFF).mean():.1%} below {GRADE_CUTOFF}.")


def assessment_summary(bundle, stored, frame):
    result = stored["result"]
    estimate = result["grade"]
    probability = result["probability"]
    flag = result["risk"]
    threshold = result["threshold"]
    metrics([
        ("school", "Predicted final grade", f"{estimate:.2f} / 20", "Mathematics grade estimate"),
        ("query_stats", "Estimated risk probability", f"{probability:.1%}", "Model score for final grade < 10"),
        ("flag", "Risk category", "At risk" if flag else "Not flagged", f"Review threshold · {threshold:.0%}"),
    ])
    if flag:
        st.warning("Flagged for educator review. Confirm the student's current academic circumstances before acting.")
    missing = sum(value is None for value in stored["inputs"].values())
    if missing:
        st.info(f"The pipeline imputed {missing} of {len(EARLY_WARNING_FEATURES)} model inputs.")
    mae = bundle["regression"]["test_metrics"]["MAE"]
    st.caption(f"The selected grade model had a mean absolute error of {mae:.2f} points on held-out records. "
               "Individual errors can be larger. The risk score is uncalibrated, and a low score can miss a student who needs support.")
    _cohort_context(frame, stored["context"])


def display_explanation(bundle, stored, module, key):
    if module not in stored["explanations"]:
        student = pd.DataFrame([stored["inputs"]], columns=EARLY_WARNING_FEATURES)
        with st.spinner("Computing feature contributions…", show_time=True):
            stored["explanations"][module] = explain_student(bundle, student, module)
    result = stored["explanations"][module]
    scale = 1 if module == "regression" else 100
    strongest = result["contributions"].iloc[0]
    feature = FEATURE_LABELS[strongest["Feature"]]
    change = strongest["Contribution"] * scale
    chart(contribution_plot(result, scale), "Inputs that shifted this estimate", key, height=386)
    if scale == 1:
        comparison = f"Reference grade {result['baseline']:.2f}/20 · student estimate {result['estimate']:.2f}/20."
        unit = "grade points"
    else:
        comparison = f"Reference risk {result['baseline']:.1%} · student estimate {result['estimate']:.1%}."
        unit = "percentage points"
    st.caption(f"{comparison} {feature} made the largest estimated model contribution ({change:+.2f} {unit}). "
               "The reference uses a fixed sample of training records. The contributions describe how the model responds to inputs.")


def recommendation_cards(result):
    for item in result["recommendations"]:
        with st.expander(f"{item['title']} · {item['priority']} priority", expanded=item["priority"] == "High"):
            st.markdown(f"**Suggested action**  \n{item['suggested_action']}")
            st.markdown(f"**Reason**  \n{item['reason']}")
            st.caption(f"{item['pattern']} Monitor over {item['monitoring_period'].lower()}.")


def _batch(bundle):
    section("Batch prediction", "Validate a cohort CSV and run both pipelines on every valid row.")
    template = pd.DataFrame(columns=EARLY_WARNING_FEATURES)
    download("Download CSV template", csv_bytes(template), "batch_template.csv")
    st.caption("Comma or semicolon · UTF-8 · 5 MB · 5,000 records. Include the template headers, and leave unavailable values blank.")
    upload = st.file_uploader("Student CSV", type=["csv"], key="batch_upload")
    if not upload:
        return
    content = upload.getvalue()
    try:
        batch = parse_batch(content)
    except ValueError as exc:
        st.error(str(exc))
        return
    if not batch.errors.empty:
        st.warning(f"{batch.errors['CSV line'].nunique()} of {batch.rows_read} rows have validation errors.")
        st.dataframe(batch.errors, hide_index=True, width="stretch")
        download("Download validation errors", csv_bytes(batch.errors), "batch_validation.csv")
    if batch.valid.empty:
        st.info("Correct the listed rows and upload the CSV again.")
        return
    st.success(f"{len(batch.valid):,} of {batch.rows_read:,} rows are ready for prediction.")
    run_key = (sha256(content).hexdigest(), bundle["meta"]["version"])
    if st.button("Run batch prediction", type="primary", icon=":material/play_arrow:", key="score_batch"):
        with st.spinner("Scoring validated records…", show_time=True):
            st.session_state["batch_results"] = (run_key, predict_batch(bundle, batch.valid))
    saved = st.session_state.get("batch_results")
    if saved and saved[0] == run_key:
        result = saved[1]
        preview = result.copy()
        preview["Estimated risk probability"] = preview["Estimated risk probability"].map(lambda score: f"{score:.1%}")
        st.dataframe(preview, hide_index=True, width="stretch")
        download("Download batch prediction report", csv_bytes(result), "batch_predictions.csv")
        st.caption("The report identifies each result by source CSV line and includes support suggestions for educator review.")


def grade_prediction(frame, bundle):
    single, batch = st.tabs(["Individual prediction", "Batch prediction"])
    with single:
        stored = assessment_form(bundle, "grade", expanded=True)
        if stored:
            assessment_summary(bundle, stored, frame)
            section("Why this grade estimate?")
            display_explanation(bundle, stored, "regression", "grade_contribution")
            section("Suggested academic support")
            recommendation_cards(stored["result"])
            download("Download student prediction report", csv_bytes(student_report(stored["result"])), "student_prediction.csv")
    with batch:
        _batch(bundle)


def recommendations(frame, bundle):
    stored = assessment_form(bundle, "recommendation", expanded=get_assessment(bundle) is None)
    if stored:
        assessment_summary(bundle, stored, frame)
        section("Support plan for educator review")
        recommendation_cards(stored["result"])
        download("Download recommendation report", csv_bytes(student_report(stored["result"])), "recommendations.csv")
    with st.expander("How suggestions are chosen", expanded=stored is None):
        st.markdown(
            "- A model risk flag prompts an advisor review. A grade estimate below 10 prompts a review of recent mathematics work.\n"
            "- A study-time band up to five hours, previous failures, or ten or more absences can trigger targeted suggestions.\n"
            "- Reported school, family, and internet access can trigger suggestions for mentoring, peer study, or offline resources.\n"
            "- When the inputs trigger no targeted suggestion, the app proposes a scheduled academic progress review."
        )
        st.caption("Each suggestion includes the triggering pattern, a reviewable action, a priority, and a monitoring period.")

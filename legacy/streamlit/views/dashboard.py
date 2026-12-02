import plotly.express as px
import streamlit as st

from components.charts import (
    COLORS, absences_plot, chart, cluster_counts, grade_histogram, heatmap, performance_bands,
    risk_donut, study_plot,
)
from components.layout import heading, insight, metrics, section
from src.config import GRADE_CUTOFF, SOURCE_NAME, STUDY_BANDS


def render(frame, bundle):
    observed_risk = int(frame["G3"].lt(GRADE_CUTOFF).sum())
    reg = bundle["regression"] if bundle else None
    cls = bundle["classification"] if bundle else None
    metrics([
        ("groups", "Total students", f"{len(frame):,}", "Mathematics cohort"),
        ("bar_chart", "Average final grade", f"{frame['G3'].mean():.2f}", "Out of 20"),
        ("flag", "At-risk students", observed_risk, "Observed grade < 10"),
        ("task_alt", "Students not at risk", len(frame) - observed_risk, "Observed grade ≥ 10"),
        ("hub", "ML candidates", len(reg["comparison"]) + len(cls["comparison"]) + 1 if bundle else "—",
         "Supervised algorithms + K-Means" if bundle else "Awaiting model training"),
        ("query_stats", "Best grade model", f"{reg['test_metrics']['MAE']:.2f}" if reg else "—",
         "Held-out MAE · grade points" if reg else "Awaiting evaluation"),
    ])
    section("Academic performance", "Observed final mathematics grades and the project-defined risk label.")
    left, right = st.columns([1.65, 1])
    with left:
        chart(grade_histogram(frame), "Final grade distribution", "overview_grade")
    with right:
        chart(risk_donut(frame), "Observed risk distribution", "overview_risk")
    section("Data insights", "Descriptive summaries from the published cohort.")
    modal = int(frame["G3"].mode().iloc[0])
    study = frame.groupby("studytime")["G3"].agg(["mean", "size"]).dropna()
    study_band = int(study["mean"].idxmax()) if not study.empty else None
    no_absences = int(frame["absences"].eq(0).sum())
    counts = frame.loc[frame["failures"].notna()].groupby(frame["failures"].ge(1))["G3"].agg(
        lambda values: values.lt(GRADE_CUTOFF).mean()
    )
    insight_columns = st.columns(4)
    with insight_columns[0]:
        insight("Most common grade", f"{modal}/20 was the most common grade, recorded for {frame['G3'].eq(modal).sum()} students.")
    with insight_columns[1]:
        if study_band is not None:
            insight("Study-time patterns", f"The {STUDY_BANDS[study_band]} group averaged {study.loc[study_band, 'mean']:.2f}/20 across {int(study.loc[study_band, 'size'])} students, the highest group mean.")
    with insight_columns[2]:
        insight("Attendance", f"{no_absences} students ({no_absences / len(frame):.1%}) reported zero school absences.")
    with insight_columns[3]:
        if len(counts) == 2:
            insight("Previous failures", f"Observed risk was {counts.loc[True]:.1%} for students with previous failures and {counts.loc[False]:.1%} for students without.")
    with st.expander("Learning patterns and correlations", expanded=True):
        left, right = st.columns(2)
        with left:
            chart(study_plot(frame), "Final grade by weekly study time", "overview_study")
            chart(performance_bands(frame), "Performance bands", "overview_bands")
        with right:
            chart(absences_plot(frame), "Absences by student count", "overview_absences")
            chart(heatmap(frame[["G1", "G2", "G3", "studytime", "absences", "failures", "traveltime"]]),
                  "Selected numeric correlations", "overview_heatmap")
        st.caption("Study-time comparisons and correlations describe this cohort. Earlier grades appear in analytics only.")
    if bundle:
        section("Model intelligence", f"Active evaluation {bundle['meta']['version']}")
        left, right = st.columns(2)
        with left:
            cluster = bundle["clustering"]
            chart(cluster_counts(cluster), "Behaviour cluster distribution", "overview_clusters")
            biggest = cluster["distribution"].nlargest(1, "Count").iloc[0]
            st.caption(f"The largest cluster contains {biggest['Count']} students. Its profile is {biggest['Profile'].lower()}.")
        with right:
            comparison = reg["comparison"].sort_values("CV MAE", ascending=False)
            figure = px.bar(comparison, x="CV MAE", y="Model", orientation="h",
                            labels={"Model": "", "CV MAE": "Mean CV MAE · lower is better"},
                            color_discrete_sequence=[COLORS[0]], error_x="CV MAE std")
            chart(figure, "Grade model comparison", "overview_compare")
            st.caption(f"Selected risk model held-out ROC-AUC {cls['test_metrics']['ROC_AUC']:.3f}.")

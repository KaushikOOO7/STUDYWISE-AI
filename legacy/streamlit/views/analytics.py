import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import COLORS, absences_plot, chart, grade_histogram, heatmap, performance_bands, study_plot
from components.layout import download, metrics, section
from src.config import FEATURE_LABELS, GRADE_CUTOFF, STUDY_BANDS
from src.data_loader import NUMERIC_RANGES, parse_dataset
from src.reporting import csv_bytes

PREVIEW_COLUMNS = [
    "studytime", "failures", "absences", "schoolsup", "famsup", "paid",
    "activities", "higher", "internet", "traveltime", "G1", "G2", "G3",
]


def filter_cohort(frame, key):
    with st.container(border=True):
        school_column, study_column, grade_column = st.columns(3)
        schools = school_column.multiselect("School", sorted(frame["school"].dropna().unique()), key=f"{key}_school")
        bands = study_column.multiselect("Weekly study time", list(STUDY_BANDS), format_func=STUDY_BANDS.get,
                                         key=f"{key}_study")
        grades = grade_column.slider("Final grade range", 0, 20, (0, 20), key=f"{key}_grades")
        with st.expander("More filters"):
            support, absence, sex = st.columns(3)
            school_support = support.selectbox("School support", ["Any", "yes", "no"], key=f"{key}_support")
            max_absences = absence.number_input("Maximum absences", 0, 75, 75, key=f"{key}_abs")
            recorded_sex = sex.multiselect("Reported sex", sorted(frame["sex"].dropna().unique()), key=f"{key}_sex")
    mask = frame["G3"].between(*grades)
    if schools:
        mask &= frame["school"].isin(schools)
    if bands:
        mask &= frame["studytime"].isin(bands)
    if school_support != "Any":
        mask &= frame["schoolsup"].eq(school_support)
    if max_absences < 75:
        mask &= frame["absences"].le(max_absences)
    if recorded_sex:
        mask &= frame["sex"].isin(recorded_sex)
    return frame.loc[mask]


def student_analytics(frame):
    filtered = filter_cohort(frame, "analytics")
    if filtered.empty:
        st.info("No students match these filters. Broaden a filter to view the cohort.")
        return
    metrics([
        ("groups", "Matching students", len(filtered), f"Of {len(frame)} students"),
        ("bar_chart", "Average final grade", f"{filtered['G3'].mean():.2f}", "Out of 20"),
        ("flag", "Observed risk", f"{filtered['G3'].lt(GRADE_CUTOFF).mean():.1%}", "Final grade below 10"),
        ("event_available", "Median absences", f"{filtered['absences'].median():g}", "Recorded school absences"),
    ])
    left, right = st.columns(2)
    with left:
        chart(grade_histogram(filtered), "Final grade distribution", "analytics_grade")
        chart(study_plot(filtered), "Grade by weekly study time", "analytics_study")
        failures = filtered["failures"].value_counts().sort_index()
        chart(px.bar(x=failures.index, y=failures.values, labels={"x": "Previous failures", "y": "Students"},
                     color_discrete_sequence=[COLORS[2]]), "Previous class failures", "analytics_failures")
    with right:
        chart(performance_bands(filtered), "Grade bands", "analytics_bands")
        chart(absences_plot(filtered), "Recorded absences", "analytics_absences")
        means = filtered[["G1", "G2", "G3"]].mean().rename(index=FEATURE_LABELS)
        chart(px.bar(x=means.index, y=means.values, labels={"x": "Assessment period", "y": "Mean grade"},
                     color_discrete_sequence=[COLORS[1]]).update_yaxes(range=[0, 20]),
              "Grades across recorded academic periods", "analytics_periods")
    section("Educational support", "Compare observed grades by reported availability of support.")
    left, right = st.columns(2)
    for container, column, label in [(left, "famsup", "Family education support"), (right, "schoolsup", "School support")]:
        summary = filtered.groupby(column)["G3"].agg(["mean", "size"]).reset_index()
        with container:
            chart(px.bar(summary, x=column, y="mean", text="size",
                         labels={column: "Support reported", "mean": "Mean final grade", "size": "Students"},
                         color_discrete_sequence=[COLORS[0]]).update_yaxes(range=[0, 20]),
                  label, f"analytics_{column}")
    download("Download filtered cohort", csv_bytes(filtered[PREVIEW_COLUMNS]), "filtered_cohort.csv")


def dataset_explorer(frame):
    uploaded = st.file_uploader("Explore a mathematics dataset CSV", type=["csv"], key="explorer_upload",
                               help="Upload a comma- or semicolon-separated file with the 33 UCI columns.")
    if uploaded:
        try:
            frame = parse_dataset(uploaded.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return
        st.success(f"CSV validated · {len(frame):,} records available for exploration.")
    elif frame is None:
        st.info("Upload a valid UCI-format CSV to explore it here.")
        return
    filtered = filter_cohort(frame, "explorer")
    if filtered.empty:
        st.info("No records match the current filters.")
        return
    metrics([
        ("table_rows", "Matching records", len(filtered), f"{len(frame):,} total records"),
        ("view_column", "Schema columns", len(filtered.columns), "Validated source fields"),
        ("ink_eraser", "Missing values", int(filtered.isna().sum().sum()), "In the filtered cohort"),
        ("content_copy", "Duplicate rows", int(filtered.duplicated().sum()), "Exact matches in the filtered cohort"),
    ])
    preview_tab, fields_tab, distribution_tab, correlation_tab = st.tabs(
        ["Data preview", "Fields & quality", "Distributions", "Correlations"]
    )
    audit = pd.DataFrame({
        "Field": filtered.columns,
        "Type": ["Numeric" if name in NUMERIC_RANGES else "Categorical" for name in filtered],
        "Missing": filtered.isna().sum().values,
        "Distinct values": filtered.nunique().values,
    })
    with preview_tab:
        st.dataframe(filtered[PREVIEW_COLUMNS], hide_index=True, width="stretch")
        download("Download dataset view", csv_bytes(filtered[PREVIEW_COLUMNS]), "dataset_view.csv")
        st.caption("The preview and row export include academic and learning-environment fields.")
    with fields_tab:
        st.dataframe(audit, hide_index=True, width="stretch")
        download("Download column quality report", csv_bytes(audit), "column_quality.csv")
        numeric_summary = filtered.describe().T.rename_axis("Feature").reset_index()
        categorical_summary = filtered.select_dtypes(exclude="number").describe().T.rename_axis("Feature").reset_index()
        st.subheader("Numeric summary")
        st.dataframe(numeric_summary, hide_index=True, width="stretch")
        st.subheader("Categorical summary")
        st.dataframe(categorical_summary, hide_index=True, width="stretch")
        download("Download numeric summary", csv_bytes(numeric_summary), "numeric_summary.csv")
        download("Download categorical summary", csv_bytes(categorical_summary), "categorical_summary.csv")
    with distribution_tab:
        feature = st.selectbox("Feature to explore", list(filtered.columns), index=filtered.columns.get_loc("G3"),
                               format_func=lambda name: FEATURE_LABELS.get(name, name))
        display = FEATURE_LABELS.get(feature, feature)
        if feature in NUMERIC_RANGES:
            figure = px.histogram(filtered, x=feature, nbins=21, labels={feature: display}, color_discrete_sequence=[COLORS[0]])
        else:
            counts = filtered[feature].fillna("Missing").value_counts()
            figure = px.bar(x=counts.index, y=counts.values, labels={"x": display, "y": "Records"},
                            color_discrete_sequence=[COLORS[1]])
        chart(figure, display, "dataset_distribution")
    with correlation_tab:
        numerical = [name for name in filtered if name in NUMERIC_RANGES]
        chosen = st.multiselect("Numeric fields", numerical, default=["G1", "G2", "G3", "studytime", "failures", "absences"])
        if len(chosen) >= 2:
            chart(heatmap(filtered[chosen]), "Pearson correlation", "dataset_corr", height=440)
            report = filtered[chosen].corr().rename_axis("Feature").reset_index()
            download("Download correlation matrix", csv_bytes(report), "correlations.csv")
        else:
            st.info("Choose at least two numeric fields.")

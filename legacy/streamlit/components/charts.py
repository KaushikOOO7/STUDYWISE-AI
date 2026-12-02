import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.layout import is_light
from src.config import FEATURE_LABELS, GRADE_CUTOFF, STUDY_BANDS

COLORS = ["#818cf8", "#38bdf8", "#ad8cff", "#34d399", "#fbbf24", "#fb7185", "#93c5fd", "#f0abfc"]


def chart(figure, title, key, height=318):
    light = is_light()
    ink, muted, grid = ("#172344", "#4f6080", "#dce5f3") if light else ("#f0f4ff", "#a6b3ce", "#263550")
    figure.update_layout(
        template="plotly_white" if light else "plotly_dark",
        title=dict(text=title, x=.055, y=.938, font=dict(size=16, color=ink)),
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=muted, size=11),
        margin=dict(l=52, r=24, t=57, b=44),
        legend=dict(orientation="h", y=-.19, x=0, title_text="", font=dict(color=muted)),
        hoverlabel=dict(namelength=-1),
    )
    figure.update_xaxes(gridcolor=grid, zerolinecolor=grid, automargin=True)
    figure.update_yaxes(gridcolor=grid, zerolinecolor=grid, automargin=True)
    st.plotly_chart(figure, key=key, theme=None, config={"displaylogo": False, "responsive": True}, alt=title)


def grade_histogram(frame):
    frequency = frame["G3"].value_counts().reindex(range(21), fill_value=0)
    figure = go.Figure(go.Bar(
        x=frequency.index, y=frequency.values,
        marker_color=[COLORS[2] if grade < GRADE_CUTOFF else COLORS[0] for grade in frequency.index],
        hovertemplate="Grade %{x}/20<br>%{y} students<extra></extra>",
    ))
    return figure.update_xaxes(title="Final grade / 20", dtick=2, range=[-.6, 20.6]).update_yaxes(title="Students")


def risk_donut(frame):
    count = int(frame["G3"].lt(GRADE_CUTOFF).sum())
    figure = go.Figure(go.Pie(
        labels=["At risk", "Not at risk"], values=[count, len(frame) - count],
        hole=.75, sort=False, marker_colors=[COLORS[2], COLORS[1]], textinfo="none",
        hovertemplate="%{label}<br>%{value} students · %{percent}<extra></extra>",
    ))
    figure.add_annotation(text=f"<b>{count / len(frame):.1%}</b><br>Observed risk", showarrow=False, font_size=18)
    return figure


def performance_bands(frame):
    labels = ["0–9", "10–13", "14–16", "17–20"]
    bands = pd.cut(frame["G3"], [-1, 9, 13, 16, 20], labels=labels)
    totals = bands.value_counts().reindex(labels, fill_value=0)
    return px.bar(x=totals.index, y=totals.values, labels={"x": "Final grade band", "y": "Students"},
                  color_discrete_sequence=[COLORS[0]])


def study_plot(frame):
    plotted = frame.assign(Band=frame["studytime"].map(STUDY_BANDS))
    return px.box(
        plotted, x="Band", y="G3", labels={"Band": "Weekly study time", "G3": "Final grade"},
        category_orders={"Band": list(STUDY_BANDS.values())}, color_discrete_sequence=[COLORS[0]],
        points=False,
    )


def absences_plot(frame):
    bands = pd.cut(frame["absences"], [-1, 0, 4, 9, 19, 75], labels=["0", "1–4", "5–9", "10–19", "20+"])
    counts = bands.value_counts(sort=False, dropna=True)
    return px.bar(x=counts.index, y=counts.values, labels={"x": "Absences", "y": "Students"},
                  color_discrete_sequence=[COLORS[1]])


def heatmap(frame, height=None):
    correlation = frame.corr(numeric_only=True).round(3)
    figure = go.Figure(go.Heatmap(
        x=correlation.columns, y=correlation.columns, z=correlation.values,
        zmin=-1, zmax=1, colorscale=[[0, "#5b61d1"], [.5, "#273248"], [1, "#3dc9ec"]],
        hovertemplate="%{y} / %{x}<br>Pearson r = %{z:.3f}<extra></extra>",
        colorbar=dict(title="r", thickness=9, len=.78),
    ))
    return figure.update_yaxes(autorange="reversed").update_xaxes(tickangle=-35)


def importance_plot(importance):
    data = importance.assign(Input=importance["Feature"].map(FEATURE_LABELS).fillna(importance["Feature"]))
    return px.bar(
        data.sort_values("Importance"), x="Importance", y="Input", orientation="h", error_x="Std",
        labels={"Importance": "Change in score when shuffled", "Input": ""}, color_discrete_sequence=[COLORS[0]],
    )


def contribution_plot(payload, scale):
    data = payload["contributions"].sort_values("Contribution", key=abs).copy()
    data["Contribution"] *= scale
    values = data["Contribution"]
    figure = go.Figure(go.Bar(
        x=values, y=data["Feature"].map(FEATURE_LABELS), orientation="h",
        marker_color=[COLORS[1] if value >= 0 else COLORS[2] for value in values],
        hovertemplate="%{y}<br>%{x:+.2f}<extra></extra>",
    ))
    return figure.update_xaxes(title="Grade points" if scale == 1 else "Probability points (percentage points)")


def cluster_counts(cluster):
    counts = cluster["distribution"].assign(Group=lambda data: "Cluster " + (data["Cluster"] + 1).astype(str))
    return px.bar(counts, x="Group", y="Count", color="Group", hover_data=["Profile"],
                  labels={"Group": "", "Count": "Students"}, color_discrete_sequence=COLORS).update_layout(showlegend=False)

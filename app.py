from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_dataset
from src.prediction import predict_student
from src.recommendations import generate_recommendations

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "student-mat.csv"
MODEL_PATH = ROOT / "models" / "studywise_models.joblib"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("studywise")

st.set_page_config(page_title="STUDYWISE AI | Student Success Intelligence", page_icon="S", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172b34; --muted:#647780; --teal:#168c83; --line:#e5ecee; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; color:var(--ink); }
[data-testid="stAppViewContainer"] { background:#f5f7f8; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
.block-container { padding-top:2rem; max-width:1440px; }
[data-testid="stMetric"] { background:#fff; padding:1.05rem 1.2rem; border:1px solid var(--line); border-radius:16px; box-shadow:0 5px 18px #172b3408; }
[data-testid="stMetricLabel"] { color:#647780; }
div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); padding:1.15rem; border-radius:18px; }
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"] button { border-radius:10px; font-weight:700; }
[data-testid="stAlert"] { border-radius:14px; }
div[data-testid="stVerticalBlock"] div:has(> div[data-testid="stMetric"]) { gap:.8rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading validated student dataset…")
def get_data():
    return load_dataset(DATA_PATH)

@st.cache_resource(show_spinner="Loading trained model artifacts…")
def get_models():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model artifacts are missing. Run `python train.py` from the project folder first.")
    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        logger.exception("Model artifact failed to load")
        raise RuntimeError("The saved models are incompatible or damaged. Retrain them with `python train.py`.") from exc

try:
    data = get_data()
    models = get_models()
except Exception as exc:
    logger.exception("Application startup failed")
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.markdown("# STUDYWISE **AI**")
    st.caption("Student success intelligence")
    st.divider()
    page = st.radio("WORKSPACE", ["Overview", "Grade prediction", "Risk detection", "Student clusters", "Model explainability", "Support recommendations", "Data & methodology"], label_visibility="visible")
    st.divider()
    st.markdown("**Model status**")
    st.success("Trained artifacts loaded")
    st.caption(f"UCI mathematics cohort · {len(data)} records")
    st.caption("Research prototype · educator review required")

metadata = models.get("model_metadata", {})
reg = models["regression_metrics"]
clf = models["classification_metrics"]
cluster = models["cluster_summary"]


def heading(eyebrow: str, title: str, subtitle: str):
    st.caption(eyebrow.upper())
    st.title(title)
    st.write(subtitle)


def make_student_form(form_key: str):
    values = {}
    with st.form(form_key):
        st.markdown("#### Student learning context")
        st.caption("Only information available before final grades. G1 and G2 are intentionally excluded.")
        cols = st.columns(3)
        for index, feature in enumerate(models["regression_features"]):
            series = data[feature]
            with cols[index % 3]:
                if pd.api.types.is_numeric_dtype(series):
                    minimum, maximum = float(series.min()), float(series.max())
                    default = float(series.median())
                    if pd.api.types.is_integer_dtype(series):
                        values[feature] = st.number_input(feature.replace("_", " ").title(), int(minimum), int(maximum), int(round(default)), key=f"{form_key}_{feature}")
                    else:
                        values[feature] = st.number_input(feature.replace("_", " ").title(), minimum, maximum, default, key=f"{form_key}_{feature}")
                else:
                    choices = sorted(series.dropna().astype(str).unique().tolist())
                    values[feature] = st.selectbox(feature.replace("_", " ").title(), choices, key=f"{form_key}_{feature}")
        submitted = st.form_submit_button("Generate student assessment", type="primary", use_container_width=True)
    return submitted, values


def show_student_results(values: dict, assessment: dict, report_kind: str):
    items = generate_recommendations(values, assessment["risk_probability"], assessment["risk"])
    st.divider()
    st.subheader("Assessment snapshot")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated final grade", f"{assessment['grade']:.1f} / 20")
    c2.metric("Estimated risk probability", f"{assessment['risk_probability']:.0%}")
    c3.metric("Behaviour pattern", f"Pattern {assessment['cluster']}")
    st.progress(float(assessment["risk_probability"]), text="Model-estimated risk probability; not verified real-world risk")
    grade_signal = assessment["grade"] < 10
    if assessment["risk"] != grade_signal:
        st.warning("The grade estimate and risk classifier disagree around G3 < 10. Review the full context; do not treat either estimate as a routine decision.")
    elif assessment["risk"]:
        st.warning("The risk classifier crosses its probability threshold. This is not confirmation of a student's circumstances.")
    else:
        st.success("The risk classifier is below its probability threshold. Review this alongside the grade estimate and student context.")
    st.caption("Risk status uses a 0.50 model probability threshold; at-risk training labels use G3 < 10 (project-defined). Probabilities are not verified real-world risk.")
    st.subheader("Support actions to consider")
    for item in items:
        st.markdown(f"**{item['action']}** — {item['reason']}")
    report_id = uuid.uuid4().hex[:10]
    payload = {"report_id": report_id, "assessment": {key: value for key, value in assessment.items() if key != "input"}, "recommendations": items}
    st.download_button(f"Download {report_kind} CSV", pd.DataFrame([{"report_id": report_id, **payload["assessment"], "action": item["action"], "reason": item["reason"]} for item in items]).to_csv(index=False), f"studywise-{report_kind}-{report_id}.csv", "text/csv", on_click="ignore")
    st.download_button("Download assessment JSON", json.dumps(payload, indent=2), f"studywise-assessment-{report_id}.json", "application/json", on_click="ignore")
    st.caption("Recommendations are transparent suggestions for educator review, never diagnoses or disciplinary decisions.")

if page == "Overview":
    heading("Student success intelligence", "A clearer view of student support", "Explore early-warning estimates, learning patterns, and model evidence from the original Portuguese mathematics cohort.")
    st.caption(f"MODEL BUILD · {metadata.get('trained_at_utc', 'metadata unavailable')[:10]} · Python {metadata.get('python', '—')} · scikit-learn {metadata.get('scikit_learn', '—')}")
    a,b,c,d = st.columns(4)
    a.metric("Students in source data", f"{len(data):,}")
    b.metric("Early-warning features", len(models["regression_features"]))
    c.metric("Regression · test MAE", f"{reg['MAE']:.2f}")
    d.metric("At-risk recall · test", f"{clf['Recall']:.0%}")
    left,right = st.columns([1.15, .85])
    with left:
        st.subheader("Final grade distribution")
        chart = data["G3"].value_counts().sort_index().rename_axis("Final grade").reset_index(name="Students")
        st.plotly_chart(px.bar(chart, x="Final grade", y="Students", color_discrete_sequence=["#168c83"], template="plotly_white"), use_container_width=True)
    with right:
        st.subheader("Observed at-risk labels")
        risk_counts = data["G3"].lt(10).map({True:"Below 10", False:"10 and above"}).value_counts().rename_axis("Label").reset_index(name="Students")
        st.plotly_chart(px.pie(risk_counts, names="Label", values="Students", hole=.68, color_discrete_sequence=["#e6a34a", "#168c83"], template="plotly_white"), use_container_width=True)
    st.subheader("Behaviour pattern distribution")
    cluster_counts = pd.DataFrame({"Pattern": [str(key) for key in cluster["distribution"]], "Students": list(cluster["distribution"].values())})
    st.plotly_chart(px.bar(cluster_counts, x="Pattern", y="Students", color_discrete_sequence=["#168c83"], template="plotly_white"), use_container_width=True)
    st.subheader("Model performance on held-out test data")
    l,r = st.columns(2)
    with l:
        st.markdown(f"**Regression · {reg['selected_model']}**")
        st.dataframe(pd.DataFrame({"Metric":["MAE", "MSE", "RMSE", "R²"], "Test result":[f"{reg['MAE']:.3f}",f"{reg['MSE']:.3f}",f"{reg['RMSE']:.3f}",f"{reg['R2']:.3f}"]}), hide_index=True, use_container_width=True)
    with r:
        st.markdown(f"**Risk classification · {clf['selected_model']}**")
        st.dataframe(pd.DataFrame({"Metric":["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], "Test result":[f"{clf['Accuracy']:.3f}",f"{clf['Precision']:.3f}",f"{clf['Recall']:.3f}",f"{clf['F1']:.3f}",f"{clf['ROC_AUC']:.3f}"]}), hide_index=True, use_container_width=True)
    st.info("Research prototype only. This data comes from two schools in Portugal and is not validated for Indian students or other education systems.")
elif page == "Grade prediction":
    heading("Individual assessment", "Grade prediction", "Estimate a final grade from available student circumstances, without prior or final grades as inputs.")
    submitted, values = make_student_form("grade_form")
    if submitted:
        try:
            result = predict_student(models, values)
            show_student_results(values, result, "prediction")
            st.caption("The predicted grade is an estimate on a 0–20 scale, not an outcome guarantee.")
        except Exception as exc:
            logger.exception("Grade prediction failed")
            st.error("We could not produce this estimate. Check the entered values and try again.")
elif page == "Risk detection":
    heading("Early support", "At-risk detection", "Estimate the probability that the student's outcome falls below the project's G3 < 10 threshold.")
    submitted, values = make_student_form("risk_form")
    if submitted:
        try:
            result = predict_student(models, values)
            show_student_results(values, result, "risk-assessment")
        except Exception:
            logger.exception("Risk assessment failed")
            st.error("We could not calculate this estimate. Check the entered values and try again.")
elif page == "Student clusters":
    heading("Exploratory patterns", "Student behaviour clusters", "Compare patterns in reported learning circumstances. Cluster identifiers are not student rankings, diagnoses, or causal explanations.")
    x,y = st.columns(2)
    x.metric("Patterns selected", cluster["selected_k"])
    y.metric("Silhouette score", f"{cluster['silhouette']:.3f}")
    pca = pd.DataFrame(cluster["pca"])
    pca["cluster"] = pca["cluster"].astype(str)
    st.plotly_chart(px.scatter(pca, x="PC1", y="PC2", color="cluster", opacity=.75, color_discrete_sequence=px.colors.qualitative.Safe, template="plotly_white", labels={"cluster":"Pattern ID"}, title="PCA projection of reported circumstances"), use_container_width=True)
    st.caption("PCA compresses transformed features to two dimensions; overlap and separation are only visual summaries.")
    distribution = pd.DataFrame({"Pattern": [str(key) for key in cluster["distribution"]], "Students": list(cluster["distribution"].values())})
    col1,col2 = st.columns([.8,1.2])
    col1.plotly_chart(px.bar(distribution, x="Pattern", y="Students", color_discrete_sequence=["#168c83"], template="plotly_white", title="Pattern distribution"), use_container_width=True)
    profiles = pd.DataFrame.from_dict(cluster["profile"], orient="index").rename_axis("Pattern ID").reset_index()
    col2.markdown("**Observed feature averages by pattern**")
    col2.dataframe(profiles, hide_index=True, use_container_width=True)
    score_rows = pd.DataFrame(cluster["comparison"])
    st.markdown("**Cluster count comparison**")
    st.dataframe(score_rows, hide_index=True, use_container_width=True)
elif page == "Model explainability":
    heading("Model transparency", "What influences model estimates", "Permutation importance measures how held-out model performance changes when one input feature is shuffled.")
    for title, key in [("Grade prediction", "regression_importance"),("At-risk classification", "classification_importance")]:
        st.subheader(title)
        importance = models[key].copy().head(15).sort_values("Importance")
        st.plotly_chart(px.bar(importance, x="Importance", y="Feature", orientation="h", error_x="Std", color="Importance", color_continuous_scale=["#cb6f55", "#e8eef0", "#168c83"], template="plotly_white"), use_container_width=True)
        st.dataframe(models[key].head(15), hide_index=True, use_container_width=True)
    st.info("Positive, near-zero and negative importance are retained as calculated. Small or negative values can reflect sampling variation or correlated features. Importance does not establish causation.")
elif page == "Support recommendations":
    heading("Human-reviewed support", "Support recommendation workspace", "Generate transparent, rule-based suggestions alongside model estimates. Review context with the student before acting.")
    submitted, values = make_student_form("recommendation_form")
    if submitted:
        try:
            result = predict_student(models, values)
            show_student_results(values, result, "recommendations")
        except Exception:
            logger.exception("Recommendation assessment failed")
            st.error("We could not generate recommendations. Check the entered values and try again.")
elif page == "Data & methodology":
    heading("Technical notes", "Data, models & limitations", "Transparent context for interpreting the cohort, training process, and evaluation results.")
    st.subheader("Dataset")
    st.markdown("The UCI Student Performance dataset describes 395 students from two Portuguese schools. This app uses the mathematics file (`student-mat.csv`), containing 33 columns; the source CSV is preserved unchanged. Data are historical and limited in scope.")
    st.markdown("**Source:** P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008. UCI Machine Learning Repository, Student Performance Data Set. https://archive.ics.uci.edu/dataset/320/student+performance")
    st.subheader("Training protocol")
    st.markdown("A fixed 80/20 train/test split (seed 42) is used. Candidate regression models are selected by lowest five-fold CV MAE; classification candidates are selected by highest five-fold CV recall, with F1 and ROC-AUC as tie-breakers. Preprocessing is fit within each sklearn pipeline/fold; reported test metrics are computed on held-out data. All early-warning estimators exclude G1, G2 and G3.")
    st.markdown("Regression: linear, ridge, random forest, and gradient boosting. Classification: logistic regression, random forest, and gradient boosting. Clustering: K-means on selected learning/context features; k=2–6 compared by silhouette score; PCA used for display.")
    st.subheader("Held-out classification detail")
    confusion, summary = st.columns((1, 1.35))
    with confusion:
        st.plotly_chart(
            px.imshow(
                clf["confusion_matrix"],
                x=["Predicted not at risk", "Predicted at risk"],
                y=["Actual not at risk", "Actual at risk"],
                text_auto=True,
                labels={"x": "Predicted label", "y": "Actual label", "color": "Students"},
                color_continuous_scale=["#eff5f3", "#168c83"],
                aspect="auto",
            ),
            use_container_width=True,
        )
    with summary:
        report = pd.DataFrame(clf["classification_report"]).T
        report = report.rename(index={"not_at_risk": "Not at risk", "at_risk": "At risk"}).round(3)
        st.dataframe(report, use_container_width=True)
    st.subheader("Responsible use")
    for statement in ["G3 < 10 is a project-defined risk label, not a universal academic standard.", "The dataset is from two schools in Portugal; model quality may not generalise to Indian students or other systems.", "Predictions are estimates, and probability is not verified real-world risk.", "Correlations, feature importance, and clusters do not prove causes or diagnoses.", "Sensitive or proxy variables require additional review before any deployment.", "Educators must review context; never use this prototype as the sole basis for consequential academic decisions."]:
        st.markdown(f"- {statement}")
    st.subheader("Reproducibility metadata")
    st.json(metadata)
    st.download_button("Download model metrics JSON", (ROOT / "reports" / "model_metrics.json").read_text() if (ROOT / "reports" / "model_metrics.json").exists() else json.dumps({"regression":reg,"classification":clf}, indent=2), "model_metrics.json", "application/json")
    comparison_path = ROOT / "reports" / "model_comparison.csv"
    if comparison_path.exists():
        st.download_button("Download model comparison CSV", comparison_path.read_bytes(), "model_comparison.csv", "text/csv")
    analysis_path = ROOT / "reports" / "dataset_analysis.json"
    if analysis_path.exists():
        st.download_button("Download dataset analysis JSON", analysis_path.read_bytes(), "dataset_analysis.json", "application/json")
    cluster_path = ROOT / "reports" / "cluster_analysis.json"
    if cluster_path.exists():
        st.download_button("Download clustering analysis JSON", cluster_path.read_bytes(), "cluster_analysis.json", "application/json")
    for label, filename in [
        ("Download regression feature importance CSV", "regression_feature_importance.csv"),
        ("Download classification feature importance CSV", "classification_feature_importance.csv"),
    ]:
        report_path = ROOT / "reports" / filename
        if report_path.exists():
            st.download_button(label, report_path.read_bytes(), filename, "text/csv")

st.divider()
st.caption("STUDYWISE AI · Educational research prototype · Predictions require educator review and must not be used alone for consequential decisions.")

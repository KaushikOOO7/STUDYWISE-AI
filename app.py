
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy.sparse import issparse


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="STUDYWISE AI",
    page_icon="🎓",
    layout="wide"
)

MODEL_PATH = "studywise_models.joblib"
DATA_PATH = "student-mat.csv"


# ============================================================
# 2. LOAD MODELS AND DATA
# ============================================================

@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


if not Path(MODEL_PATH).exists() or not Path(DATA_PATH).exists():
    st.error(
        "Required files are missing. Please keep "
        "studywise_models.joblib and student-mat.csv "
        "in the same folder as app.py."
    )
    st.stop()


package = load_models()
df = load_dataset()

regression_model = package["regression_model"]
classifier = package["classifier"]
cluster_preprocessor = package["cluster_preprocessor"]
cluster_model = package["cluster_model"]

feature_columns = package["regression_features"]
cluster_features = package["cluster_features"]


# ============================================================
# 3. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🎓 STUDYWISE AI")

st.sidebar.caption("Student Success & Early-Warning Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Student Prediction",
        "Model Explainability"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "An educational machine learning prototype "
    "for exploring student performance and support."
)


# ============================================================
# 4. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.title("🎓 STUDYWISE AI Dashboard")

    st.write(
        "An explainable AI system for student grade prediction, "
        "academic risk estimation and learning-pattern analysis."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Dataset Records",
            len(df)
        )

    with col2:
        st.metric(
            "Dataset Features",
            len(df.columns)
        )

    with col3:
        st.metric(
            "ML Modules",
            3
        )

    st.subheader("Regression Model Performance")

    reg_metrics = package["regression_metrics"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Test MAE",
        round(reg_metrics["MAE"], 3)
    )

    col2.metric(
        "Test R²",
        round(reg_metrics["R2"], 3)
    )

    st.subheader("Classification Model Performance")

    cls_metrics = package["classification_metrics"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Test Accuracy",
        round(cls_metrics["Accuracy"], 3)
    )

    col2.metric(
        "Test F1 Score",
        round(cls_metrics["F1"], 3)
    )

    st.subheader("Student Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Final Grade Distribution")

    st.bar_chart(
        df["G3"].value_counts().sort_index()
    )


# ============================================================
# 5. STUDENT PREDICTION PAGE
# ============================================================

elif page == "Student Prediction":

    st.title("🔍 Student Performance Prediction")

    st.write(
        "Enter the student's available information to generate "
        "a grade estimate, risk prediction and behaviour cluster."
    )

    st.info(
        "This early-warning version does not use G1, G2 or G3 "
        "as input features."
    )

    student_values = {}

    with st.form("student_prediction_form"):

        st.subheader("Student Information")

        input_columns = st.columns(2)

        for index, column in enumerate(feature_columns):

            with input_columns[index % 2]:

                if pd.api.types.is_numeric_dtype(df[column]):

                    min_value = float(df[column].min())
                    max_value = float(df[column].max())
                    default_value = float(df[column].median())

                    if pd.api.types.is_integer_dtype(df[column]):

                        value = st.number_input(
                            column,
                            min_value=int(min_value),
                            max_value=int(max_value),
                            value=int(round(default_value)),
                            step=1
                        )

                        student_values[column] = value

                    else:

                        value = st.number_input(
                            column,
                            min_value=min_value,
                            max_value=max_value,
                            value=default_value
                        )

                        student_values[column] = value

                else:

                    options = (
                        df[column]
                        .dropna()
                        .unique()
                        .tolist()
                    )

                    value = st.selectbox(
                        column,
                        options=options
                    )

                    student_values[column] = value

        submitted = st.form_submit_button(
            "Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        student_input = pd.DataFrame(
            [student_values],
            columns=feature_columns
        )

        # Grade prediction
        predicted_grade = float(
            regression_model.predict(student_input)[0]
        )

        # Risk prediction
        predicted_risk = int(
            classifier.predict(student_input)[0]
        )

        risk_probability = float(
            classifier.predict_proba(student_input)[0, 1]
        )

        # Behaviour clustering
        cluster_input = student_input[cluster_features]

        transformed_cluster = cluster_preprocessor.transform(
            cluster_input
        )

        if issparse(transformed_cluster):
            transformed_cluster = transformed_cluster.toarray()

        student_cluster = int(
            cluster_model.predict(transformed_cluster)[0]
        )

        st.divider()

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Final Grade",
            f"{predicted_grade:.2f} / 20"
        )

        col2.metric(
            "At-Risk Probability",
            f"{risk_probability * 100:.1f}%"
        )

        col3.metric(
            "Behaviour Cluster",
            f"Cluster {student_cluster}"
        )

        if predicted_risk == 1:

            st.warning(
                "The model identifies this student as potentially at risk. "
                "Consider a supportive review by an academic advisor."
            )

        else:

            st.success(
                "The model does not currently flag this student "
                "as at risk."
            )

        # Recommendation engine
        st.subheader("Suggested Student Support")

        recommendations = []

        if predicted_risk == 1:
            recommendations.append(
                "Arrange a supportive teacher or academic advisor check-in."
            )

        if student_values.get("studytime", 99) <= 2:
            recommendations.append(
                "Discuss a consistent weekly study timetable."
            )

        if student_values.get("failures", 0) >= 1:
            recommendations.append(
                "Offer subject-level assessment and additional tutoring."
            )

        if student_values.get("absences", 0) >= 10:
            recommendations.append(
                "Review attendance patterns and possible barriers."
            )

        if str(student_values.get("schoolsup", "")).lower() == "no":
            if predicted_risk == 1:
                recommendations.append(
                    "Discuss whether school-based academic support would help."
                )

        if str(student_values.get("famsup", "")).lower() == "no":
            recommendations.append(
                "Explore mentoring, teacher check-ins or peer learning."
            )

        if str(student_values.get("internet", "")).lower() == "no":
            recommendations.append(
                "Offer suitable offline learning resources."
            )

        if not recommendations:
            recommendations.append(
                "Continue the current learning routine and review "
                "academic progress periodically."
            )

        for recommendation in recommendations:
            st.markdown(f"- {recommendation}")

        st.caption(
            "Cluster numbers are identifiers, not performance rankings. "
            "Recommendations are rule-based suggestions requiring human review."
        )


# ============================================================
# 6. MODEL EXPLAINABILITY PAGE
# ============================================================

elif page == "Model Explainability":

    st.title("🧠 Model Explainability")

    st.write(
        "Explore which input features are most influential "
        "for the predictions made by our trained models."
    )

    regression_importance = package["regression_importance"]

    classification_importance = package["classification_importance"]

    st.subheader("Grade Prediction - Feature Importance")

    if regression_importance is not None:

        st.dataframe(
            regression_importance.head(15),
            use_container_width=True
        )

        chart_data = (
            regression_importance
            .head(10)
            .sort_values("Importance")
            .set_index("Feature")["Importance"]
        )

        st.bar_chart(chart_data)

    else:

        st.info("Regression feature importance is unavailable.")

    st.divider()

    st.subheader("At-Risk Detection - Feature Importance")

    if classification_importance is not None:

        st.dataframe(
            classification_importance.head(15),
            use_container_width=True
        )

        chart_data = (
            classification_importance
            .head(10)
            .sort_values("Importance")
            .set_index("Feature")["Importance"]
        )

        st.bar_chart(chart_data)

    else:

        st.info("Classification feature importance is unavailable.")

    st.caption(
        "Permutation importance measures how model performance changes "
        "when a feature is shuffled. It does not establish causation."
    )


# ============================================================
# 7. FOOTER AND RESPONSIBLE USE
# ============================================================

st.divider()

st.caption(
    "STUDYWISE AI | Educational Research Prototype | "
    "Predictions are estimates, not definitive academic judgements."
)

st.caption(
    "The underlying dataset comes from two schools in Portugal. "
    "The models have not been validated for other student populations. "
    "Do not use these predictions alone for consequential decisions."
)

# STUDYWISE AI

A local Streamlit research dashboard for transparent student outcome estimation, early-warning exploration, behaviour clustering, and educator-reviewed support suggestions. The project retains the original notebook (`STUDYWISE_AI.ipynb`), UCI mathematics CSV (`student-mat.csv`), and legacy root-level model bundle. The current app uses freshly trained artifacts under `models/` and never loads or overwrites the legacy bundle.

## Problem statement and objectives

Educators need useful signals about academic patterns without treating a model output as a confirmed fact or an automated decision. STUDYWISE AI explores early grade estimation, a transparent project-defined at-risk label, unsupervised learning-pattern clusters, held-out model explanations, and rules-based suggestions that require educator review.

Objectives:
- Compare multiple regression and classification approaches using cross-validation rather than selecting from test-set scores.
- Surface cohort-level patterns and model limitations in an interactive dashboard.
- Keep early-warning inputs free of prior and final grades and make support suggestions auditable.

## System architecture and technology stack

`student-mat.csv` → schema validation → leakage-safe preprocessing pipelines → seeded train/test evaluation and five-fold model selection → joblib model package and JSON/CSV reports → Streamlit pages for overview, prediction, risk, clustering, explainability, recommendations, and methodology.

The application uses Python, pandas, NumPy, scikit-learn, joblib, Streamlit, Plotly, and pytest. ML logic lives under `src/`; `train.py` is the explicit training entry point, while `app.py` loads existing artifacts and never trains during a Streamlit rerun. Generated model files, evaluation reports, and the README dashboard screenshot are stored separately from the preserved legacy bundle and research notebook.

## Requirements

- Python 3.11 or newer
- Internet access for the first dependency installation
- About 420 KB for the included dataset, plus dependencies and generated model artifacts

## Setup

From the repository directory:

```bash
chmod +x setup.sh run.sh
./setup.sh
```

Or manually:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

If the checkout does not already include `student-mat.csv`, download the Mathematics dataset from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance), then place its CSV beside `app.py` as `student-mat.csv`.

## Train and run

```bash
.venv/bin/python train.py
.venv/bin/python -m streamlit run app.py
```

Or run `./run.sh`; it trains the local dataset on first launch if the current `models/studywise_models.joblib` artifact does not exist. Open the local URL printed by Streamlit. Use `./run.sh` on Windows via Git Bash or run the commands above in a Python environment.

Training writes the model package to `models/studywise_models.joblib` and model comparison, feature importance, and metrics reports to `reports/`. Training is deterministic for a fixed dependency environment and uses seed 42. Re-run `python train.py` after updating the CSV or changing model code. `joblib` artifacts should only be loaded from trusted sources.

## Checks

```bash
.venv/bin/python -m pytest -q
```

Tests verify dataset schema and coverage, fresh training and serialization, prediction input safety (prior grades excluded), probability and cluster inference, and recommendation triggers.

## Method summary

- Validates either comma- or semicolon-delimited UCI data.
- Excludes G1, G2, and G3 from early-warning predictors to avoid prior/final-grade leakage.
- Compares linear, ridge, random forest, and gradient boosting regression with five-fold cross-validation; selects the lowest CV MAE model.
- Compares logistic regression, random forest, and gradient boosting classification with stratified five-fold cross-validation; selects highest CV recall (F1 and ROC-AUC break ties).
- Reports test MAE, MSE, RMSE, R²; classification accuracy, precision, recall, F1, ROC-AUC, and confusion matrix.

### Measured hold-out results

Using the reproducible seed-42 80/20 split on the included mathematics cohort, the selected random forest regressor achieved MAE **3.035**, MSE **14.433**, RMSE **3.799**, and R² **0.296**. The selected logistic regression classifier achieved accuracy **0.696**, precision **0.529**, recall **0.692**, F1 **0.600**, and ROC-AUC **0.727** on 79 held-out students (26 at-risk labels). K-means selected **2** clusters with a silhouette score of **0.133**. These are measurements on this small historical dataset—not evidence of performance in other schools or populations.
- Fits K-means on non-grade learning/context features, compares k=2–6 by silhouette score, and creates a PCA view for exploration.
- Reports permutation feature importance for each selected predictive model.
- Produces supportive, rules-based suggestions alongside model estimates; the rules are not diagnoses or automated interventions.

## Dashboard screenshot

![StudyWise AI dashboard showing measured cohort and model metrics](assets/dashboard.png)

## Data provenance, licensing, and limitations

The original mathematics CSV is from P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, 2008, available through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance) (DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)). It contains 395 students from two Portuguese schools. The UCI dataset page currently provides citation details but does not display explicit redistribution license text. The CSV was already present in the connected repository and was left unchanged; verify redistribution permission with UCI before publishing copies of the dataset.

This small historical cohort is not representative of Indian students or other education systems. The app is a research prototype, not a validated educational or clinical decision system. G3 < 10 is a project-defined label, not a universal standard. The grade estimator and risk classifier are separate models and may disagree near the threshold; the interface flags this instead of presenting a routine/low-risk conclusion. Predictions, clusters, feature importance, and support suggestions must be reviewed by educators and must never be the sole basis for consequential student decisions.

## Future work

- Validate on independent, appropriately governed cohorts before considering any real-world use.
- Audit subgroup performance and the potential impact of proxy features.
- Evaluate probability calibration and threshold choices with educators.
- Improve accessible reporting and local language support without weakening privacy.

## Source layout

- `app.py` — Streamlit dashboard
- `src/` — dataset validation, preprocessing, prediction, support rules, explainability, training
- `train.py` — reproducible local training entry point
- `tests/` — integration and schema checks
- `student-mat.csv` — original mathematics data
- `STUDYWISE_AI.ipynb` — preserved original research notebook
- `studywise_models.joblib` — preserved original legacy model bundle

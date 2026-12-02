# STUDYWISE AI

STUDYWISE AI is a local educational intelligence workspace built on the original UCI Student Performance Mathematics dataset and Google Colab research. It combines cohort analytics, early grade and risk estimates, behaviour clustering, and reviewable academic support suggestions.

## Run on Ubuntu

Install Python 3.11 or newer with `venv`, and Node.js 22.12 or newer with npm. Use a current Node.js LTS release if your Ubuntu package offers an older version. [Node.js downloads](https://nodejs.org/en/download)

```bash
sudo apt update
sudo apt install python3 python3-venv
./setup.sh
./run.sh
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). To use another port, run `./run.sh --port 8502`. Setup installs dependencies and builds the local frontend. The running application uses no external API, paid service, key, or CDN. Keep it bound to localhost for local use.

The launcher validates the saved bundle against the model schema, scikit-learn version, and dataset fingerprint. It trains once if the bundle is missing or incompatible. The API loads the dataset and model bundle at startup and reuses them across requests and page refreshes. A full training run took about 35 seconds in the tested Ubuntu environment.

## Workspace

| Page | What you can do |
| --- | --- |
| Overview | View observed risk, grades by assessment period, cohort patterns, and held-out model performance. |
| Student analytics | Filter by school, study time and final grade. Compare attendance, support and outcomes. Export the matching cohort. |
| Grade prediction | Enter the ten model inputs or load an example, estimate the final grade out of 20, inspect individual SHAP values and export the assessment. |
| Risk intelligence | Use the same student profile to see the estimated probability of a grade below 10, the review threshold, and suggested supports. |
| Behaviour intelligence | Explore the K-Means groups in PCA space, filter the scatter plot by cluster and export profiles. |
| Explainable AI | Compare held-out permutation rankings, estimator-specific scores and individual SHAP contributions. |
| Smart recommendations | Review a personalised support plan, its triggering rules, suggested actions, priority and review periods. |
| Batch prediction | Upload a UTF-8 CSV, score valid rows, and export assessments and line-level validation errors. |
| Model laboratory | Compare grid-search results, holdout metrics, baseline scores, confusion matrix, ROC, precision–recall and probability reliability. |
| Dataset explorer | Page through the filtered dataset, explore every field’s distribution, inspect missing values and duplicates, and export rows. |

For batch prediction, download the header template in the workspace. Use commas or semicolons and keep all ten headers. Individual cells may be blank, with at least one provided value per row. Uploads are limited to 5 MB and 5,000 records. The exported prediction CSV contains physical source line numbers, grades, risk scores, flags, support suggestions, and the active model version. Batch files and individual profiles are processed in memory. Individual inputs are shared across assessment pages until the tab is refreshed.

## Dataset and training

The supplied dataset has 395 mathematics records and 33 fields from two Portuguese schools. The runtime reads `data/raw/student-mat.csv` with `student-mat.csv` as a fallback. The active training code is `train.py`. The original Colab notebook and older Joblib files preserve the initial experiments. [Colab notebook](STUDYWISE_AI.ipynb)

- **Shared setup.** Seed 42 and an 80/20 split stratified by the observed risk label. All model tuning uses the 316 training rows. The 79 holdout rows supply the reported regression and risk evaluation. Numeric fields use median imputation, categorical fields use most-frequent imputation and one-hot encoding, and applicable estimators scale inputs inside each fold.
- **Grade.** Seven regressors and hyperparameter grids are compared with shuffled five-fold cross-validation. The lowest mean validation MAE determines selection. Predictions are bounded to 0–20. The baseline is the training median grade.
- **Risk.** The positive label is `G3 < 10` and the negative label is `G3 >= 10`. Four classifier families are compared by mean average precision in stratified five-fold cross-validation. The selected classifier’s threshold is tuned for F1 on out-of-fold training scores. The prevalence baseline uses a 50% threshold. Both supervised models exclude `G1`, `G2`, and `G3` from their inputs.
- **Behaviour.** K-Means tests cluster counts from 2 through 8 on nine standardised and encoded behavioural inputs. Silhouette selects the fit, and a two-component PCA projects its inputs for inspection. All three grades are excluded.
- **Explanation.** Global permutation importance measures held-out grade MAE or risk average precision over ten shuffles. Local interventional SHAP evaluates all subsets of the ten inputs against 12 fixed training profiles. The signed feature contributions sum to the difference between the reference estimate and the actual model output.
- **Recommendations.** Rules combine the flag, estimated grade and supplied study, attendance, failure, and support fields. Missing student responses stay unknown to the rules. An educator can trace every suggestion to its trigger.

| Held-out measure | Trained model |
| --- | --- |
| Grade MAE / RMSE | 3.036 / 3.965 points |
| Grade R² | 0.257 |
| Risk accuracy | 67.1% |
| Risk precision / recall | 50.0% / 61.5% |
| Risk F1 / ROC-AUC | 0.552 / 0.753 |

The run selected a Random Forest Regressor and Random Forest Classifier. At the 29% review threshold, the classifier flagged 16 of 26 observed at-risk students and flagged 16 of 53 students with final grades at or above 10. K-Means found two clusters with a silhouette of 0.292. [Metrics](reports/model_metrics.json) · [Model comparison](reports/model_comparison.csv) · [Feature importance](reports/feature_importance.csv)

The data represents a small historical cohort. The risk score is uncalibrated, cluster membership is exploratory, and the evaluation does not establish generalisation to new schools or a specific early point in a term. In particular, the dataset gives recorded absences without a prospective measurement date. Use the estimates to guide an educator’s review of current academic evidence. Source credit belongs to Paulo Cortez and Alice Silva, [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance).

## Develop and test

```bash
.venv/bin/python train.py --retrain
.venv/bin/python -m pytest -q
npm --prefix frontend run build
./run.sh
```

Restart the API after training to load the newly published bundle. For frontend development, keep the API on port 8501 and run `npm --prefix frontend run dev` in another terminal. Vite proxies `/api` requests to the backend. `GET /api/health` reports dataset and model availability. `GET /api/schema` provides the input contract. `POST /api/assessment` accepts a JSON profile. `POST /api/batch` accepts the CSV as the request body. Structured validation errors use HTTP 422, and oversized uploads use HTTP 413.

## Project structure

```text
STUDYWISE_AI_Stage8/
├── app.py                       Local Uvicorn entry point
├── backend/
│   ├── app.py                   Starlette routes, startup and report downloads
│   └── analytics.py             Cohort filters, aggregate statistics and dataset pagination
├── frontend/
│   ├── src/                     React pages, charts, controls and design styles
│   ├── package-lock.json        Reproducible frontend dependencies
│   └── vite.config.js           Frontend build and development proxy
├── src/
│   ├── data_loader.py           Dataset and student input validation
│   ├── preprocessing.py        Shared scikit-learn transformers
│   ├── train_models.py          Grid search and model selection
│   ├── clustering.py            K-Means profiling and PCA
│   ├── evaluation.py            Holdout metrics and classifier diagnostics
│   ├── explainability.py        Permutation importance and interventional SHAP
│   ├── prediction.py            Individual and batch scoring
│   ├── recommendations.py      Academic support rules
│   ├── reporting.py             CSV and JSON exports
│   └── artifacts.py             Version checks and atomic bundle persistence
├── data/raw/student-mat.csv     Bundled source records
├── legacy/streamlit/            Preserved earlier Streamlit styles and views
├── models/studywise_v3.joblib    Active saved model bundle
├── reports/                    Training metrics and CSV reports
├── tests/                      Pytest coverage for data, models, recommendations and API
├── train.py                    Reproducible model training entry point
├── setup.sh and run.sh          Ubuntu setup and startup
└── STUDYWISE_AI.ipynb           Original Google Colab research
```

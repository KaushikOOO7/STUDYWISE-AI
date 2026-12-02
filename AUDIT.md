# Project health and responsible-use audit

## Scope
Reviewed the Python/Streamlit application, original notebook, checked-in dataset and model artifact; rebuilt the local model pipeline and dashboard. This is a research prototype, not a production student-information system.

## Integrity and reproducibility
- Dataset parser auto-detects comma/semicolon delimiters, validates the expected 33-column UCI mathematics schema, checks non-empty input and enforces complete numeric G3 values in the 0–20 range.
- New model outputs go to `models/` and reports to `reports/`; existing source CSV, notebook and legacy root-level joblib bundle remain intact.
- A fixed seed and held-out test set are used. Cross-validation and transformations are scoped within sklearn pipelines to avoid fold-level preprocessing leakage.
- G1, G2 and G3 are excluded from prediction features to avoid prior-grade leakage in an early-warning setting.
- `joblib` can execute code while loading. Load only model bundles generated from this trusted project, not uploads or untrusted files.

## Predictive limitations
- The source dataset has 395 records from only two Portuguese schools; no claim of performance transfer to India or any other population is made.
- A single held-out split on a small dataset produces uncertain metrics. CV and held-out performance are reported, but do not establish external validity, calibration, fairness or causal relationships.
- G3 < 10 is a project-defined threshold; this is not a universal definition of academic risk.
- Recall-based model selection can increase false positives. Any real-world deployment requires prospective, subgroup, privacy, fairness, calibration and educator review, with appropriate consent and governance.

## Human impact
- Predictions and clusters are explicitly exploratory; they must not be sole grounds for grading, placement, discipline, access to resources, or other consequential decisions.
- Support suggestions are rule-based, traceable prompts. They are not diagnoses, and staff should discuss a student's individual context before acting.
- Variables may encode sensitive circumstances or proxies; review these carefully before operational use.

## Privacy and deployment
- The included implementation processes assessment inputs in the Streamlit session and does not add a database, analytics, or student-record persistence.
- Do not collect identifiable student information or expose this prototype publicly without an approved privacy/security review, access controls, retention policy, and appropriate legal/ethical approval.
- No authentication or multi-user authorization is included. Use only in a controlled local research setting until a secured deployment is designed.

## Verification state
This audit describes design intent. Final verification results should be recorded after dependency installation, fresh training, tests, and live UI review complete.

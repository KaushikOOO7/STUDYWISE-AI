from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
LEGACY_DATA_PATH = ROOT / "student-mat.csv"
MODELS_DIR = ROOT / "models"
BUNDLE_PATH = MODELS_DIR / "studywise_v3.joblib"
TRAINING_STATE_PATH = MODELS_DIR / "training-state.json"
TRAINING_LOCK_PATH = MODELS_DIR / "training.lock"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
CV_FOLDS = 5
TARGET = "G3"
GRADE_CUTOFF = 10
RISK_THRESHOLD = 0.5
ARTIFACT_SCHEMA = 3
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_ROWS = 5_000

# Use direct educational patterns and resource access. Demographics and sensitive
# fields remain separate from model inputs; these predictors may still be proxies.
EARLY_WARNING_FEATURES = [
    "studytime", "failures", "absences", "schoolsup", "famsup", "paid",
    "activities", "higher", "internet", "traveltime",
]
CLUSTER_FEATURES = [
    "studytime", "failures", "absences", "schoolsup", "famsup",
    "activities", "higher", "internet", "traveltime",
]
FEATURE_LABELS = {
    "studytime": "Weekly study time", "failures": "Previous class failures",
    "absences": "School absences", "schoolsup": "School support",
    "famsup": "Family education support", "paid": "Extra paid classes",
    "activities": "Extracurricular activities", "higher": "Plans higher education",
    "internet": "Home internet", "traveltime": "Travel time to school",
    "school": "School", "sex": "Reported sex", "age": "Age", "address": "Home area",
    "G1": "First-period grade", "G2": "Second-period grade", "G3": "Final grade",
}
STUDY_BANDS = {1: "<2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: ">10 hours"}
TRAVEL_BANDS = {1: "<15 minutes", 2: "15–30 minutes", 3: "30–60 minutes", 4: ">60 minutes"}

SOURCE_NAME = "UCI Student Performance · Mathematics"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/320/student+performance"

"""Paths and constants for the Anatomy Mirror, inside the combined project."""
from ..core.config import DATA_DIR as _DATA, ROOT, WEIGHTS

MODEL_DIR = WEIGHTS / "mirror"
DATA_DIR = _DATA / "mirror"                  # samples taught by the user
REPORT_DIR = ROOT / "reports" / "mirror"
RAW_DIR = ROOT / "data" / "mirror_raw"       # public datasets, downloaded by ml/mirror scripts

LANDMARK_CSV = MODEL_DIR / "pose_landmarks.csv"
USER_CSV = DATA_DIR / "user_samples.csv"
CLASSIFIER_PATH = MODEL_DIR / "pose_classifier.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"

# public training data (only the ml/mirror scripts use these)
YOGA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/pose_classification/yoga_poses.zip"
SQUAT_URL = "https://raw.githubusercontent.com/nihar787airobotics/squat_dataset_publication/main/data/raw/{view}/{name}.mp4"
SQUAT_PEOPLE = 20
SQUAT_TEST_PEOPLE = (17, 18, 19, 20)
YOGA_DIR = RAW_DIR / "yoga_poses"
SQUAT_DIR = RAW_DIR / "squat_videos"
TASK_DIR = ROOT / "frontend" / "public" / "mirror" / "models"

MIN_VISIBILITY = 0.5
UNKNOWN = "unknown"

DATA_DIR.mkdir(parents=True, exist_ok=True)

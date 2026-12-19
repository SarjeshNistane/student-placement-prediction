"""Central configuration for paths, constants, and reproducibility."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "college_student_placement_dataset.csv"
CLEANED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_placement_data.csv"

FIGURES_DIR = BASE_DIR / "outputs" / "figures"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_PATH = MODELS_DIR / "best_placement_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

TARGET_COL = "Placement"
ID_COL = "College_ID"
RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC_COLS = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed",
]

CATEGORICAL_COLS = ["Internship_Experience"]


def ensure_directories() -> None:
    """Create output directories if they do not already exist."""
    for directory in (CLEANED_DATA_PATH.parent, FIGURES_DIR, METRICS_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

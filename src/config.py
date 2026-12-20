"""Central configuration for paths, constants, model registry, and reproducibility."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "college_student_placement_dataset.csv"
CLEANED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_placement_data.csv"

FIGURES_DIR = BASE_DIR / "outputs" / "figures"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_DIR = BASE_DIR / "docs"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

MODEL_PATH = MODELS_DIR / "best_placement_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODELS_REGISTRY_PATH = MODELS_DIR / "models_registry.json"
BROWSER_MODELS_PATH = DOCS_DIR / "models_browser.json"
BROWSER_TREE_PATH = DOCS_DIR / "model_tree.json"

MODEL_VERSION = "2.0.0"

# Explicit allowlist mapping API model identifiers -> display names & filenames.
MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "artifact": "logistic_regression.joblib",
        "short_label": "LogReg",
    },
    "decision_tree": {
        "display_name": "Decision Tree",
        "artifact": "decision_tree.joblib",
        "short_label": "Tree",
    },
    "random_forest": {
        "display_name": "Random Forest",
        "artifact": "random_forest.joblib",
        "short_label": "RF",
    },
}

ALLOWED_MODEL_IDS: tuple[str, ...] = tuple(MODEL_REGISTRY.keys())

TARGET_COL = "Placement"
ID_COL = "College_ID"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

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

REQUIRED_INPUT_COLS = NUMERIC_COLS + CATEGORICAL_COLS

DOMAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "IQ": (40, 160),
    "Prev_Sem_Result": (0.0, 10.0),
    "CGPA": (0.0, 10.0),
    "Academic_Performance": (0, 10),
    "Extra_Curricular_Score": (0, 10),
    "Communication_Skills": (0, 10),
    "Projects_Completed": (0, 20),
}

VALID_BINARY_LABELS: set[str] = {"Yes", "No"}

MISSING_PLACEHOLDERS: set[str] = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "missing",
    "unknown",
    "?",
    "-",
}


def ensure_directories() -> None:
    """Create output directories if they do not already exist."""
    for directory in (
        CLEANED_DATA_PATH.parent,
        FIGURES_DIR,
        METRICS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        DOCS_DIR,
        DOCS_DIR / "metrics",
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

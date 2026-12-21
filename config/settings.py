# from pathlib import Path


# # Root directory of the project
# PROJECT_ROOT = Path(__file__).resolve().parents[1]


# # Processed dataset
# BATTERY_FEATURES_PATH = (
#     PROJECT_ROOT /
#     "data" /
#     "processed" /
#     "battery_ml_features.csv"
# )


# # Directory for generated reports
# REPORTS_DIR = PROJECT_ROOT / "reports"

from pathlib import Path


# Root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parents[1]   #parents[1] is the project root folder, the one that contains config/
# in out case get project_root till: C:\Users\Monika Dogra\Desktop\2026_road_map\Git_pushes\POC_Battery_work\battery_industrial_ai


# Processed dataset
BATTERY_FEATURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "battery_ml_features.csv"
)


# SOH model artifacts
SOH_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "soh"
    / "soh_ridge_pipeline.joblib"
)

SOH_METADATA_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "soh"
    / "soh_ridge_metadata.json"
)


# RUL model artifacts
RUL_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "rul"
    / "rul_ridge_pipeline.joblib"
)

RUL_METADATA_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "rul"
    / "rul_ridge_metadata.json"
)


# Directory for generated reports
REPORTS_DIR = PROJECT_ROOT / "reports"
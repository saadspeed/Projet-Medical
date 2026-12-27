import os
from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parents[3]

# Data paths
DATA_DIR = ROOT_DIR / "data" / "processed"
TRAIN_PATH = DATA_DIR / "cleveland_train.csv"
TEST_PATH = DATA_DIR / "cleveland_test.csv"

# Preprocessing
MODELS_DIR = ROOT_DIR / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor_template.joblib"

# Training configuration
TARGET_COLUMN = "target"
RANDOM_STATE = 42
CV_FOLDS = 5

# Evaluation
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

PRIMARY_METRIC = "roc_auc"

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "databricks")
MLFLOW_EXPERIMENT_ID = os.getenv("MLFLOW_EXPERIMENT_ID", "1491106976292750")

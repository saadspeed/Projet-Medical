import os
import mlflow

from backend.app.ml.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_ID,
)


def setup_mlflow():
    # Check authentication
    for variable in ("DATABRICKS_HOST", "DATABRICKS_TOKEN"):
        if not os.getenv(variable):
            raise RuntimeError(
                f"Missing environment variable: {variable}"
            )

    # Configure MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    experiment = mlflow.set_experiment(
        experiment_id=MLFLOW_EXPERIMENT_ID
    )

    return experiment
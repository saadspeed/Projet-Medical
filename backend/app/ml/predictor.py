from functools import lru_cache

import joblib
import pandas as pd

from backend.app.ml.config import MODELS_DIR
from backend.app.schemas.ml import (
    PredictionRequest,
    PredictionResponse,
)


MODEL_PATH = MODELS_DIR / "cardio_model_final.joblib"
MODEL_NAME = "Logistic Regression"


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_patient(
    patient: PredictionRequest
) -> PredictionResponse:

    model = load_model()

    # Convert validated data into a DataFrame
    X = pd.DataFrame([patient.model_dump()])

    # Predict using the complete pipeline
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0, 1])

    threshold = float(
        model.named_steps["model"].threshold
    )

    return PredictionResponse(
        prediction=prediction,
        probability=probability,
        threshold=threshold,
        model_name=MODEL_NAME,
        disclaimer=(
            "Prototype academique. "
            "Ce resultat ne constitue pas "
            "un diagnostic medical."
        ),
    )
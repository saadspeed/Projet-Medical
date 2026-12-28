import logging

from fastapi import APIRouter, HTTPException, Depends
from backend.app.api.security import verify_api_key

from backend.app.schemas.ml import (
    PredictionRequest,
    PredictionResponse,
)
from backend.app.ml.predictor import predict_patient


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ml",
    tags=["Machine Learning"],
    dependencies=[Depends(verify_api_key)]
)


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):

    try:
        return predict_patient(payload)

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Modele ML indisponible."
        )

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne de prediction."
        )


@router.get("/metrics")
def metrics():

    return {
        "model": "Logistic Regression",
        "dataset": "UCI Heart Disease - Cleveland",
        "evaluation": "Independent test",
        "train_size": 242,
        "test_size": 61,
        "threshold": 0.45,
        "accuracy": 0.8525,
        "precision": 0.8065,
        "recall": 0.8929,
        "f1": 0.8475,
        "roc_auc": 0.9589,
        "specificity": 0.8182,
        "confusion_matrix": {
            "tn": 27,
            "fp": 6,
            "fn": 3,
            "tp": 25
        },
        "disclaimer": "Prototype academique non valide cliniquement."
    }
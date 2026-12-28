from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    age: float = Field(gt=0)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: float = Field(gt=0)
    chol: float = Field(gt=0)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: float = Field(gt=0)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0)
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3]
    thal: Literal[3, 6, 7]


class PredictionResponse(BaseModel):

    prediction: Literal[0, 1]
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    model_name: str
    disclaimer: str
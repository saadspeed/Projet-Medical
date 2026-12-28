from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.app.api.ml_routes import router as ml_router


app = FastAPI(
    title="CardioAI API",
    version="0.2.0",
    description="Prototype académique — pas un dispositif médical"
)


app.include_router(ml_router)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health", tags=["System"])
def health():
    return {
        "status": "ok",
        "project": "CardioAI"
    }


@app.post("/chat/ask", tags=["RAG"])
def ask(payload: Question):
    raise HTTPException(
        status_code=501,
        detail="Pipeline RAG non encore implémenté"
    )
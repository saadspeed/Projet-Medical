from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

from backend.app.api.ml_routes import (
    router as ml_router
)

from backend.app.api.rag_routes import (
    router as rag_router
)


app = FastAPI(
    title="CardioAI API",
    version="0.3.0",
    description=(
        "Prototype academique cardiovasculaire "
        "combinant Machine Learning et RAG. "
        "Ce systeme n'est pas un dispositif medical."
    )
)


app.include_router(ml_router)
app.include_router(rag_router)


@app.get("/health", tags=["Health"])
def health():

    return {
        "status": "ok",
        "project": "CardioAI"
    }

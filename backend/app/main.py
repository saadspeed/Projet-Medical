from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="CardioAI API", version="0.1.0", description="Prototype académique — pas un dispositif médical")

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)

@app.get("/health")
def health():
    return {"status": "ok", "project": "CardioAI"}

@app.post("/chat/ask")
def ask(payload: Question):
    raise HTTPException(status_code=501, detail="Pipeline RAG non encore implémenté")

@app.get("/ml/metrics")
def metrics():
    raise HTTPException(status_code=501, detail="Modèle ML non encore entraîné")

import pytest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api import rag_routes
from backend.app.rag.llm import LLMUnavailableError
from backend.app.schemas.rag import RAGResponse


client = TestClient(app)

API_KEY = "cardio-test-key"

HEADERS = {
    "X-API-Key": API_KEY
}


@pytest.fixture(autouse=True)
def configure_api_key(monkeypatch):

    monkeypatch.setenv("CARDIO_API_KEY", API_KEY)


def fake_answer(question):

    return RAGResponse(
        question=question,
        answer="L'activite physique est benefique [1].",
        supported=True,
        sources=[
            {
                "reference": 1,
                "source": "test.pdf",
                "page": 5,
                "excerpt": "Physical activity supports heart health.",
                "distance": 0.25,
                "rerank_score": 0.85
            }
        ],
        model_name="qwen2.5:7b",
        response_time=0.1,
        disclaimer="Prototype academique."
    )


def test_rag_success(monkeypatch):

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fake_answer
    )

    response = client.post(
        "/chat/ask",
        headers=HEADERS,
        json={"question": "Comment proteger son coeur ?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["supported"] is True
    assert len(data["sources"]) == 1
    assert data["model_name"] == "qwen2.5:7b"
    assert data["disclaimer"]


def test_missing_api_key():

    response = client.post(
        "/chat/ask",
        json={"question": "Question medicale"}
    )

    assert response.status_code == 401


def test_invalid_api_key():

    response = client.post(
        "/chat/ask",
        headers={"X-API-Key": "invalid-key"},
        json={"question": "Question medicale"}
    )

    assert response.status_code == 401


def test_api_key_not_configured(monkeypatch):

    monkeypatch.delenv(
        "CARDIO_API_KEY",
        raising=False
    )

    response = client.post(
        "/chat/ask",
        headers=HEADERS,
        json={"question": "Question medicale"}
    )

    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "  "},
        {"question": "ab"},
        {"question": "a" * 1001},
        {},
        {"question": 123},
        {"question": "Question valide", "unknown": True}
    ]
)
def test_invalid_request(payload):

    response = client.post(
        "/chat/ask",
        headers=HEADERS,
        json=payload
    )

    assert response.status_code == 422


def test_llm_unavailable(monkeypatch):

    def fail(question):
        raise LLMUnavailableError("Ollama unavailable")

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fail
    )

    response = client.post(
        "/chat/ask",
        headers=HEADERS,
        json={"question": "Question medicale"}
    )

    assert response.status_code == 503


def test_vector_database_unavailable(monkeypatch):

    def fail(question):
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fail
    )

    response = client.post(
        "/chat/ask",
        headers=HEADERS,
        json={"question": "Question medicale"}
    )

    assert response.status_code == 503


def test_internal_error(monkeypatch):

    def fail(question):
        raise Exception("Unexpected error")

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fail
    )

    response = client.post(
        "/chat/ask",
        headers=HEADERS,
        json={"question": "Question medicale"}
    )

    assert response.status_code == 500
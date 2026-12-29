import json

import pytest
import requests

from backend.app.rag import pipeline, llm
from backend.app.rag.llm import LLMUnavailableError


SAMPLE_PASSAGE = {
    "id": "chunk-test-1",
    "text": "Regular physical activity supports heart health.",
    "source": "test_document.pdf",
    "page": 10,
    "chunk_index": 0,
    "distance": 0.25,
    "rerank_score": 0.85
}


def mock_generation(monkeypatch, answer, supported=True):

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda question: [SAMPLE_PASSAGE]
    )

    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        lambda question, passages: {
            "answer": answer,
            "supported": supported
        }
    )


def mock_llm_response(monkeypatch, content):

    class FakeResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": content
                }
            }

    monkeypatch.setattr(
        llm.requests,
        "post",
        lambda *args, **kwargs: FakeResponse()
    )


def test_empty_question():

    with pytest.raises(ValueError):
        pipeline.ask_question("   ")


def test_no_relevant_passages(monkeypatch):

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda question: []
    )

    def forbidden(*args):
        pytest.fail("LLM must not be called.")

    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        forbidden
    )

    result = pipeline.ask_question("Question hors sujet")

    assert result.supported is False
    assert result.sources == []


def test_supported_answer(monkeypatch):

    mock_generation(
        monkeypatch,
        "L'activite physique est benefique [1]."
    )

    result = pipeline.ask_question("Comment proteger son coeur ?")

    assert result.supported is True
    assert len(result.sources) == 1
    assert result.sources[0].reference == 1
    assert result.sources[0].page == 10
    assert result.sources[0].source == "test_document.pdf"
    assert result.disclaimer
    assert result.response_time >= 0


def test_unsupported_answer(monkeypatch):

    mock_generation(
        monkeypatch,
        "Information insuffisante.",
        supported=False
    )

    result = pipeline.ask_question("Question medicale")

    assert result.supported is False
    assert result.sources == []


@pytest.mark.parametrize(
    "answer",
    [
        "Une reponse sans citation.",
        "Une reference inexistante [99].",
        "Une reference invalide [0].",
        "Une reference correcte [1] et fausse [9]."
    ]
)
def test_invalid_citations(monkeypatch, answer):

    mock_generation(monkeypatch, answer)

    result = pipeline.ask_question("Question medicale")

    assert result.supported is False
    assert result.sources == []


def test_duplicate_citations(monkeypatch):

    mock_generation(
        monkeypatch,
        "Information [1]. Autre information [1]."
    )

    result = pipeline.ask_question("Question medicale")

    assert result.supported is True
    assert len(result.sources) == 1


def test_llm_connection_error(monkeypatch):

    def fake_post(*args, **kwargs):
        raise requests.ConnectionError("Ollama unavailable")

    monkeypatch.setattr(llm.requests, "post", fake_post)

    with pytest.raises(LLMUnavailableError):
        llm.generate_answer("Question", [SAMPLE_PASSAGE])


def test_llm_valid_json(monkeypatch):

    mock_llm_response(
        monkeypatch,
        json.dumps({
            "supported": True,
            "claims": [
                {
                    "text": "Information.",
                    "references": [1]
                }
            ]
        })
    )

    result = llm.generate_answer(
        "Question",
        [SAMPLE_PASSAGE]
    )

    assert result["supported"] is True
    assert result["answer"] == "Information [1]."


def test_llm_invalid_json(monkeypatch):

    mock_llm_response(monkeypatch, "Invalid JSON")

    with pytest.raises(LLMUnavailableError):
        llm.generate_answer("Question", [SAMPLE_PASSAGE])


@pytest.mark.parametrize(
    "references",
    [[99], [0], [1, 99], [True], ["1"]]
)
def test_llm_invalid_references(monkeypatch, references):

    mock_llm_response(
        monkeypatch,
        json.dumps({
            "supported": True,
            "claims": [
                {
                    "text": "Information.",
                    "references": references
                }
            ]
        })
    )

    result = llm.generate_answer(
        "Question",
        [SAMPLE_PASSAGE]
    )

    assert result["supported"] is False


def test_llm_grouped_references(monkeypatch):

    mock_llm_response(
        monkeypatch,
        json.dumps({
            "supported": True,
            "claims": [
                {
                    "text": "Information.",
                    "references": [1, 2, 1]
                }
            ]
        })
    )

    result = llm.generate_answer(
        "Question",
        [SAMPLE_PASSAGE, SAMPLE_PASSAGE]
    )

    assert result["answer"] == "Information [1, 2]."


def test_llm_empty_claims(monkeypatch):

    mock_llm_response(
        monkeypatch,
        json.dumps({
            "supported": True,
            "claims": []
        })
    )

    result = llm.generate_answer(
        "Question",
        [SAMPLE_PASSAGE]
    )

    assert result["supported"] is False


def test_llm_missing_references(monkeypatch):

    mock_llm_response(
        monkeypatch,
        json.dumps({
            "supported": True,
            "claims": [
                {
                    "text": "Information.",
                    "references": []
                }
            ]
        })
    )

    with pytest.raises(LLMUnavailableError):
        llm.generate_answer(
            "Question",
            [SAMPLE_PASSAGE]
        )

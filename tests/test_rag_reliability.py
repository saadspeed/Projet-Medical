import pytest

from backend.app.rag import pipeline


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Information [1].", [1]),
        ("Information [1, 4].", [1, 4]),
        ("Information [1, 2, 3].", [1, 2, 3]),
        ("Information [1, 2] et [2, 3].", [1, 2, 3]),
        ("Information [ 1 , 2 ].", [1, 2]),
        ("Information sans citation.", [])
    ]
)
def test_extract_citations(answer, expected):

    assert pipeline.extract_citations(answer) == expected


def test_grouped_citations_pipeline(monkeypatch):

    passages = [
        {
            "text": f"Medical information {index}",
            "source": "test.pdf",
            "page": index,
            "distance": 0.2,
            "rerank_score": 0.9
        }
        for index in range(1, 4)
    ]

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda question: passages
    )

    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        lambda question, passages: {
            "answer": "Information medicale [1, 2, 3].",
            "supported": True
        }
    )

    result = pipeline.ask_question("Question medicale")

    assert result.supported is True

    assert [
        source.reference
        for source in result.sources
    ] == [1, 2, 3]


def test_invalid_grouped_citations(monkeypatch):

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda question: [{"text": "Medical information"}]
    )

    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        lambda question, passages: {
            "answer": "Information [1, 99].",
            "supported": True
        }
    )

    result = pipeline.ask_question("Question medicale")

    assert result.supported is False
    assert result.sources == []


def test_bibliographic_filter():

    text = (
        "Sports Med. 2001;31(2):101-114. "
        "Am J Prev Med. 2004;26(5):407-418."
    )

    assert pipeline.is_bibliographic(text) is True


def test_normal_medical_passage():

    assert pipeline.is_bibliographic(
        "Regular physical activity supports heart health."
    ) is False


@pytest.mark.parametrize(
    "question",
    [
        "J'ai une douleur thoracique.",
        "Je ressens une oppression thoracique.",
        "I have chest pain."
    ]
)
def test_emergency_response(monkeypatch, question):

    def forbidden(*args, **kwargs):
        pytest.fail("Emergency must bypass retrieval and LLM.")

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        forbidden
    )

    monkeypatch.setattr(
        pipeline,
        "generate_answer",
        forbidden
    )

    result = pipeline.ask_question(question)

    assert result.supported is False
    assert "urgence" in result.answer.lower()
    assert result.sources == []


def test_general_question_is_not_emergency():

    assert pipeline.is_possible_emergency(
        "Quels sont les symptomes d'une crise cardiaque ?"
    ) is False

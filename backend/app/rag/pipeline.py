import re
import unicodedata

from time import perf_counter

from backend.app.rag.config import LLM_MODEL, DISCLAIMER
from backend.app.rag.retriever import retrieve
from backend.app.rag.llm import generate_answer
from backend.app.schemas.rag import RAGResponse, SourceReference


FALLBACK_ANSWER = (
    "Les documents disponibles ne contiennent pas "
    "suffisamment d'informations pertinentes pour "
    "repondre de maniere fiable a cette question."
)

EMERGENCY_ANSWER = (
    "Si vous presentez actuellement une douleur thoracique "
    "ou des symptomes pouvant correspondre a une urgence "
    "cardiaque, contactez immediatement les services "
    "d'urgence. N'attendez pas une reponse de CardioAI."
)


def normalize_text(text: str) -> str:

    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(char)
    ).replace("’", "'")


def is_possible_emergency(question: str) -> bool:

    text = normalize_text(question)

    personal_markers = (
        "j'ai",
        "je ressens",
        "je souffre",
        "j'eprouve",
        "mon pere",
        "ma mere",
        "mon mari",
        "ma femme",
        "i have",
        "i feel",
        "my chest"
    )

    urgent_markers = (
        "douleur thoracique",
        "douleur a la poitrine",
        "mal a la poitrine",
        "mal au coeur",
        "oppression thoracique",
        "crise cardiaque",
        "douleur dans la poitrine",
        "difficulte a respirer",
        "chest pain",
        "heart attack",
        "chest pressure",
        "difficulty breathing",
        "shortness of breath"
    )

    return (
        any(marker in text for marker in personal_markers)
        and any(marker in text for marker in urgent_markers)
    )


def is_bibliographic(text: str) -> bool:

    journal_references = re.findall(
        r"\b(?:19|20)\d{2}\s*;\s*\d+",
        text
    )

    return len(journal_references) >= 2


def extract_citations(answer: str) -> list[int]:

    groups = re.findall(
        r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]",
        answer
    )

    citations = []

    for group in groups:

        for number in group.split(","):

            reference = int(number.strip())

            if reference not in citations:
                citations.append(reference)

    return citations


def ask_question(question: str) -> RAGResponse:

    start = perf_counter()

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    def build_response(
        answer,
        supported=False,
        sources=None
    ):

        return RAGResponse(
            question=question,
            answer=answer,
            supported=supported,
            sources=sources or [],
            model_name=LLM_MODEL,
            response_time=round(
                perf_counter() - start,
                3
            ),
            disclaimer=DISCLAIMER
        )

    if is_possible_emergency(question):

        return build_response(EMERGENCY_ANSWER)

    passages = retrieve(question)

    passages = [
        passage
        for passage in passages
        if not is_bibliographic(passage["text"])
    ]

    if not passages:

        return build_response(FALLBACK_ANSWER)

    result = generate_answer(
        question,
        passages
    )

    if not result["supported"]:

        return build_response(FALLBACK_ANSWER)

    answer = result["answer"].strip()

    citations = extract_citations(answer)

    if not citations:

        return build_response(FALLBACK_ANSWER)

    if any(
        number < 1 or number > len(passages)
        for number in citations
    ):

        return build_response(FALLBACK_ANSWER)

    sources = []

    for number in citations:

        passage = passages[number - 1]

        sources.append(
            SourceReference(
                reference=number,
                source=passage["source"],
                page=passage["page"],
                excerpt=passage["text"],
                distance=passage["distance"],
                rerank_score=round(
                    passage["rerank_score"],
                    4
                )
            )
        )

    return build_response(
        answer=answer,
        supported=True,
        sources=sources
    )

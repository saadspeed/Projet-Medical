from functools import lru_cache

from sentence_transformers import CrossEncoder

from backend.app.rag.config import (
    RERANKER_MODEL,
    RERANKER_DEVICE,
    RERANKER_MAX_LENGTH,
    RERANKER_BATCH_SIZE
)


@lru_cache(maxsize=1)
def get_reranker():

    return CrossEncoder(
        RERANKER_MODEL,
        device=RERANKER_DEVICE,
        max_length=RERANKER_MAX_LENGTH,
        local_files_only=True
    )


def rerank(
    question: str,
    passages: list[dict]
) -> list[dict]:

    if not passages:
        return []

    model = get_reranker()

    pairs = [
        [question, passage["text"]]
        for passage in passages
    ]

    scores = model.predict(
        pairs,
        batch_size=RERANKER_BATCH_SIZE,
        show_progress_bar=False
    )

    ranked = []

    for passage, score in zip(passages, scores):

        item = passage.copy()
        item["rerank_score"] = float(score)

        ranked.append(item)

    ranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked
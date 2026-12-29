from backend.app.rag.config import (
    TOP_K,
    MAX_DISTANCE,
    RETRIEVAL_CANDIDATES
)

from backend.app.rag.embeddings import embed_texts
from backend.app.rag.vector_store import get_collection
from backend.app.rag.reranker import rerank


def retrieve(
    question: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE
) -> list[dict]:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    if not 0 <= max_distance <= 2:
        raise ValueError("Invalid cosine distance.")

    collection = get_collection()
    count = collection.count()

    if count == 0:
        raise RuntimeError("Knowledge base is empty.")

    query_vector = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(
            max(top_k, RETRIEVAL_CANDIDATES),
            count
        ),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    passages = []

    for chunk_id, text, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        if distance <= max_distance:

            passages.append({
                "id": chunk_id,
                "text": text,
                "source": metadata["source"],
                "page": metadata["page"],
                "chunk_index": metadata["chunk_index"],
                "distance": round(float(distance), 4)
            })

    if not passages:
        return []

    ranked = rerank(question, passages)

    selected = []
    seen_texts = set()
    page_counts = {}

    for passage in ranked:

        normalized = " ".join(
            passage["text"].lower().split()
        )

        page_key = (
            passage["source"],
            passage["page"]
        )

        if normalized in seen_texts:
            continue

        if page_counts.get(page_key, 0) >= 2:
            continue

        seen_texts.add(normalized)

        page_counts[page_key] = (
            page_counts.get(page_key, 0) + 1
        )

        selected.append(passage)

        if len(selected) == top_k:
            break

    return selected
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from backend.app.rag.config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    EMBEDDING_DIMENSION
)


@lru_cache(maxsize=1)
def get_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE,
        local_files_only=True
    )

    if model.get_embedding_dimension() != EMBEDDING_DIMENSION:
        raise RuntimeError(
            "Dimension des embeddings incorrecte."
        )

    return model


def embed_texts(texts: list[str]) -> list[list[float]]:

    if not texts:
        return []

    model = get_embedding_model()

    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return vectors.tolist()
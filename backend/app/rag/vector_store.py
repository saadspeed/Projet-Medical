from functools import lru_cache

import chromadb

from backend.app.rag.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)


@lru_cache(maxsize=1)
def get_client():
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    return chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )


def get_collection():
    collection = get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": EMBEDDING_MODEL
        }
    )

    if collection.metadata.get("embedding_model") != EMBEDDING_MODEL:
        raise RuntimeError("Incompatible embedding model.")

    return collection


def store_chunks(chunks, vectors):

    if len(chunks) != len(vectors):
        raise ValueError("Chunks and vectors count mismatch.")

    collection = get_collection()
    batch_size = 100

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]
        embeddings = vectors[start:start + batch_size]

        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": c["source"],
                    "page": c["page"],
                    "chunk_index": c["chunk_index"]
                }
                for c in batch
            ]
        )

    return collection.count()
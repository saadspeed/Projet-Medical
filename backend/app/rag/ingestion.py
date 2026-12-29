from collections import Counter

from backend.app.rag.loader import load_documents
from backend.app.rag.chunker import chunk_documents
from backend.app.rag.embeddings import (
    get_embedding_model,
    embed_texts
)
from backend.app.rag.vector_store import (
    get_collection,
    store_chunks
)


def ingest_documents():

    print("Loading PDF documents...")
    pages = load_documents()

    print("Loading embedding model...")
    model = get_embedding_model()

    print("Creating chunks...")
    chunks = chunk_documents(
        pages,
        model.tokenizer
    )

    if not chunks:
        raise RuntimeError("No chunks generated.")

    for chunk in chunks:
        tokens = model.tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            verbose=False
        )

        if len(tokens) > model.max_seq_length:
            raise ValueError("Chunk exceeds model limit.")

    print("Generating embeddings...")
    vectors = embed_texts(
        [chunk["text"] for chunk in chunks]
    )

    print("Indexing documents in ChromaDB...")
    store_chunks(chunks, vectors)

    collection = get_collection()

    # Remove outdated chunks after successful indexing.
    current_ids = {chunk["id"] for chunk in chunks}
    existing_ids = set(collection.get(include=[])["ids"])

    outdated_ids = list(existing_ids - current_ids)

    for start in range(0, len(outdated_ids), 100):
        collection.delete(
            ids=outdated_ids[start:start + 100]
        )

    indexed_count = collection.count()

    if indexed_count != len(chunks):
        raise RuntimeError("Index count mismatch.")

    print("\n=== INDEXATION SUMMARY ===")

    for source, count in Counter(
        p["source"] for p in pages
    ).items():
        print(f"{source}: {count} pages")

    print("Documents:", len(set(p["source"] for p in pages)))
    print("Pages:", len(pages))
    print("Chunks:", len(chunks))
    print("Indexed vectors:", indexed_count)
    print("INDEXATION SUCCESSFUL")

    return indexed_count


if __name__ == "__main__":
    ingest_documents()
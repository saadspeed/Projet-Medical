import hashlib
import re

from backend.app.rag.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def is_informative(text: str) -> bool:

    words = re.findall(r"\b\w+\b", text)

    if len(words) < 15:
        return False

    if len(set(w.lower() for w in words)) < 10:
        return False

    return True


def chunk_documents(
    pages: list[dict],
    tokenizer,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[dict]:

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunking configuration.")

    chunks = []
    seen = set()
    step = chunk_size - overlap

    for page in pages:

        tokens = tokenizer.encode(
            page["text"],
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        for start in range(0, len(tokens), step):

            end = start + chunk_size

            text = tokenizer.decode(
                tokens[start:end],
                skip_special_tokens=True
            ).strip()

            if is_informative(text):

                normalized = " ".join(
                    text.lower().split()
                )

                if normalized not in seen:

                    seen.add(normalized)

                    identity = (
                        f"{page['source']}|"
                        f"{page['page']}|{start}|{text}"
                    )

                    chunk_id = hashlib.sha256(
                        identity.encode("utf-8")
                    ).hexdigest()

                    chunks.append({
                        "id": chunk_id,
                        "text": text,
                        "source": page["source"],
                        "page": page["page"],
                        "chunk_index": start // step
                    })

            if end >= len(tokens):
                break

    return chunks
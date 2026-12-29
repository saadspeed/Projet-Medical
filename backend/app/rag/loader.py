import re
from pathlib import Path

import pymupdf

from backend.app.rag.config import DOCUMENTS_DIR


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdf(path: Path) -> list[dict]:
    pages = []

    with pymupdf.open(path) as document:
        for index, page in enumerate(document):

            blocks = page.get_text(
                "blocks",
                sort=False
            )

            text = clean_text(
                "\n".join(
                    block[4]
                    for block in blocks
                    if block[6] == 0
                )
            )

            if text:
                pages.append({
                    "text": text,
                    "source": path.name,
                    "page": index + 1
                })

    if not pages:
        raise ValueError(
            f"Aucun texte extractible : {path.name}"
        )

    return pages

def load_documents(
    directory: Path = DOCUMENTS_DIR
) -> list[dict]:

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    files = sorted(directory.glob("*.pdf"))

    if not files:
        raise FileNotFoundError(
            "Aucun document PDF trouve."
        )

    pages = []

    for path in files:
        pages.extend(load_pdf(path))

    return pages
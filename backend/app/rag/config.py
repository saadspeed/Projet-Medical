import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]

DOCUMENTS_DIR = ROOT_DIR / "data" / "documents"

CHROMA_PATH = Path(
    os.getenv("CHROMA_PATH", str(ROOT_DIR / "chroma_db"))
)

COLLECTION_NAME = "cardio_medical_v1"

# Embeddings
EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EMBEDDING_DEVICE = "cpu"
EMBEDDING_DIMENSION = 384

# Chunking
CHUNK_SIZE = 100
CHUNK_OVERLAP = 20

# Retrieval
TOP_K = 5
RETRIEVAL_CANDIDATES = 50
MAX_DISTANCE = 0.65

# Reranking
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_DEVICE = "cpu"
RERANKER_MAX_LENGTH = 512
RERANKER_BATCH_SIZE = 8

# LLM
OLLAMA_URL = os.getenv(
    "OLLAMA_URL", "http://127.0.0.1:11434"
)

LLM_MODEL = "qwen2.5:7b"
LLM_TEMPERATURE = 0.1
LLM_TIMEOUT = 120
LLM_CONTEXT_SIZE = 4096

DISCLAIMER = (
    "Prototype academique. Les informations fournies "
    "ne remplacent pas un avis medical professionnel."
)
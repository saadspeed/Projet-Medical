import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from backend.app.api.security import verify_api_key

from backend.app.schemas.rag import (
    QuestionRequest,
    RAGResponse
)

from backend.app.rag.pipeline import ask_question
from backend.app.rag.llm import LLMUnavailableError


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/chat",
    tags=["RAG"],
    dependencies=[Depends(verify_api_key)]
)


@router.post(
    "/ask",
    response_model=RAGResponse
)
def ask(request: QuestionRequest):

    try:

        return ask_question(request.question)

    except LLMUnavailableError:

        raise HTTPException(
            status_code=503,
            detail="Local language model unavailable."
        )

    except (FileNotFoundError, RuntimeError):

        raise HTTPException(
            status_code=503,
            detail="RAG service unavailable."
        )

    except Exception:

        logger.error("Unexpected RAG processing error.")

        raise HTTPException(
            status_code=500,
            detail="Internal RAG processing error."
        )
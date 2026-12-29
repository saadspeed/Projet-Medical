from pydantic import BaseModel, ConfigDict, Field


class QuestionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    question: str = Field(
        min_length=3,
        max_length=1000
    )


class SourceReference(BaseModel):

    reference: int
    source: str
    page: int
    excerpt: str
    distance: float
    rerank_score: float


class RAGResponse(BaseModel):

    question: str
    answer: str
    supported: bool
    sources: list[SourceReference]
    model_name: str
    response_time: float
    disclaimer: str
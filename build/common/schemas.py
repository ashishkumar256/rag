from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)

class Source(BaseModel):
    file: str
    page_index: int
    chunk_index: int
    corpus_index: int
    text: str
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None

class AskResponse(BaseModel):
    answer: str
    sources: list[Source]

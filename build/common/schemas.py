from pydantic import BaseModel, Field, model_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    include_chunks: bool = False
    generate_answer: bool = True

    @model_validator(mode="after")
    def require_response_content(self):
        if not self.generate_answer and not self.include_chunks:
            raise ValueError("include_chunks must be true when generate_answer is false")
        return self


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
    answer: str | None = None
    sources: list[Source] | None = None

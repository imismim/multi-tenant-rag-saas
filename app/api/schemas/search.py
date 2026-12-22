import uuid

from pydantic import BaseModel

from app.services.search import RankedChunk, SearchResult


class SearchRequest(BaseModel):
    """Limits (query length, `top_k` range) come from config and are checked by the service."""

    query: str
    top_k: int | None = None  # the configured default when omitted


class SearchResultResponse(BaseModel):
    """A ranked chunk and its source. `score` is `rerank_score` when the results were
    reranked, else `rrf_score`."""

    rank: int
    score: float
    rrf_score: float
    rerank_score: float | None
    document_id: uuid.UUID
    filename: str
    page: int | None  # 1-based PDF page; None for text and Markdown
    chunk_id: uuid.UUID
    ordinal: int  # the chunk's position in its document, from 0
    text: str

    @classmethod
    def of(cls, ranked: RankedChunk) -> "SearchResultResponse":
        chunk = ranked.chunk
        return cls(
            rank=ranked.rank,
            score=ranked.score,
            rrf_score=ranked.rrf_score,
            rerank_score=ranked.rerank_score,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            ordinal=chunk.ordinal,
            text=chunk.text,
        )


class SearchResponse(BaseModel):
    query: str  # as searched: stripped
    reranked: bool
    results: list[SearchResultResponse]

    @classmethod
    def of(cls, result: SearchResult) -> "SearchResponse":
        return cls(
            query=result.query,
            reranked=result.reranked,
            results=[SearchResultResponse.of(ranked) for ranked in result.results],
        )

import uuid

from pydantic import BaseModel

from app.services.answers import AnswerDone, AnswerSources, Source


class ChatRequest(BaseModel):
    """The length limit comes from config and is checked by the service."""

    question: str


class CitationResponse(BaseModel):
    number: int  # what `[number]` in the answer refers to
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int | None  # 1-based PDF page; None for text and Markdown
    ordinal: int  # the chunk's position in its document, from 0

    @classmethod
    def of(cls, source: Source) -> "CitationResponse":
        chunk = source.chunk
        return cls(
            number=source.number,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            ordinal=chunk.ordinal,
        )


class SourceResponse(CitationResponse):
    text: str

    @classmethod
    def of(cls, source: Source) -> "SourceResponse":
        return cls(**CitationResponse.of(source).model_dump(), text=source.chunk.text)


class SourcesEvent(BaseModel):
    sources: list[SourceResponse]

    @classmethod
    def of(cls, event: AnswerSources) -> "SourcesEvent":
        return cls(sources=[SourceResponse.of(source) for source in event.sources])


class DeltaEvent(BaseModel):
    text: str


class DoneEvent(BaseModel):
    answer: str
    citations: list[CitationResponse]
    insufficient_context: bool
    truncated: bool
    reranked: bool

    @classmethod
    def of(cls, event: AnswerDone) -> "DoneEvent":
        return cls(
            answer=event.answer,
            citations=[CitationResponse.of(source) for source in event.citations],
            insufficient_context=event.insufficient_context,
            truncated=event.truncated,
            reranked=event.reranked,
        )


class ErrorEvent(BaseModel):
    code: str
    message: str

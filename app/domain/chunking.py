"""Recursive character chunking of extracted text.

A text is cut at the coarsest separator it contains: paragraphs (`"\\n\\n"`), then lines,
then sentence ends (`. `, `! `, `? `), then spaces; a piece still longer than the chunk size
is cut again at the next separator, and hard-split as a last resort. The pieces are then
merged greedily into chunks of at most `size` characters. Each chunk after the first starts
with whole trailing pieces of the previous chunk, at most `overlap` characters of them.

Lengths are counted in characters (code points), not bytes. Chunks never span two pages.
"""

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from app.domain.errors import PermanentFailureError
from app.domain.parsing import PageText

# Zero-width split points right after each separator, so every piece keeps its separator
# and joining the pieces gives back the text.
_SEPARATORS = (
    re.compile(r"(?<=\n\n)"),
    re.compile(r"(?<=\n)"),
    re.compile(r"(?<=[.!?] )"),
    re.compile(r"(?<= )"),
)


@dataclass(frozen=True, slots=True)
class TextChunk:
    ordinal: int  # position in the document, from 0, consecutive across pages
    page: int | None  # 1-based PDF page; None for text and Markdown
    text: str


def chunk_pages(
    pages: Sequence[PageText], *, size: int, overlap: int, max_chunks: int
) -> list[TextChunk]:
    """Chunk each page on its own and number the chunks over the whole document.

    Raises `PermanentFailureError` if there are more than `max_chunks` chunks.
    """
    chunks = [
        (page.page, text)
        for page in pages
        for text in split_text(page.text, size=size, overlap=overlap)
    ]
    if len(chunks) > max_chunks:
        raise PermanentFailureError(
            f"The document is too large to index: {len(chunks)} chunks, the limit is {max_chunks}."
        )
    return [
        TextChunk(ordinal=ordinal, page=page, text=text)
        for ordinal, (page, text) in enumerate(chunks)
    ]


def split_text(text: str, *, size: int, overlap: int) -> list[str]:
    """Chunks of at most `size` characters, stripped; whitespace-only chunks are dropped."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("The chunk size must be positive and the overlap in [0, size).")
    merged = _merge(_pieces(text, size, _SEPARATORS), size, overlap)
    return [stripped for chunk in merged if (stripped := chunk.strip())]


def _pieces(text: str, size: int, separators: Sequence[re.Pattern[str]]) -> list[str]:
    """Split `text` into pieces of at most `size` characters, coarsest separators first."""
    if len(text) <= size:
        return [text]
    for index, separator in enumerate(separators):
        parts = [part for part in separator.split(text) if part]
        if len(parts) > 1:
            finer = separators[index + 1 :]
            return [piece for part in parts for piece in _pieces(part, size, finer)]
    return [text[start : start + size] for start in range(0, len(text), size)]


def _merge(pieces: Sequence[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    window: deque[str] = deque()
    length = 0
    for piece in pieces:
        if window and length + len(piece) > size:
            chunks.append("".join(window))
            # Keep a tail of at most `overlap` characters that leaves room for `piece`.
            while window and (length > overlap or length + len(piece) > size):
                length -= len(window.popleft())
        window.append(piece)
        length += len(piece)
    if window:
        chunks.append("".join(window))
    return chunks

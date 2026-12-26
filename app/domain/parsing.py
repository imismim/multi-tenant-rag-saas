"""Text extraction for indexing: a stored file's bytes become normalized text per page.

- `.pdf`: the text layer of each page, read with `pypdf`; no OCR. Pages are numbered from 1;
  pages with no text are skipped. A PDF without any text fails as a probable scan.
- `.txt` / `.md`: UTF-8 (checked at upload), one "page" with no number.

Failures are `PermanentFailureError`s whose messages never quote the document.
"""

import re
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader

from app.domain.errors import PermanentFailureError
from app.domain.uploads import CONTENT_TYPES

PDF_CONTENT_TYPE = CONTENT_TYPES[".pdf"]
TEXT_CONTENT_TYPES = frozenset({CONTENT_TYPES[".txt"], CONTENT_TYPES[".md"]})

_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXTRA_NEWLINES = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class PageText:
    page: int | None  # 1-based PDF page; None for text and Markdown
    text: str  # normalized, never empty


def normalize_text(text: str) -> str:
    """Remove NUL bytes, unify line ends, drop trailing spaces, collapse blank-line runs."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_SPACE.sub("", text)
    return _EXTRA_NEWLINES.sub("\n\n", text).strip()


def extract_pages(content: bytes, content_type: str) -> list[PageText]:
    """The document's non-empty pages, in order. Raises `PermanentFailureError`."""
    if content_type == PDF_CONTENT_TYPE:
        return _pdf_pages(content)
    if content_type in TEXT_CONTENT_TYPES:
        return _text_pages(content)
    raise PermanentFailureError("Documents of this type cannot be indexed.")


def _text_pages(content: bytes) -> list[PageText]:
    try:
        text = normalize_text(content.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise PermanentFailureError("The document is not valid UTF-8 text.") from None
    if not text:
        raise PermanentFailureError("The document contains no text.")
    return [PageText(page=None, text=text)]


def _pdf_pages(content: bytes) -> list[PageText]:
    try:
        raw_pages = _read_pdf(content)
    # The file is untrusted input and pypdf raises many exception types for malformed
    # files (its own errors, but also ValueError, KeyError, struct.error, ...).
    except Exception:
        raise PermanentFailureError("The file could not be read as a PDF.") from None
    pages = [
        PageText(page=number, text=text)
        for number, raw in enumerate(raw_pages, start=1)
        if (text := normalize_text(raw))
    ]
    if not pages:
        raise PermanentFailureError("The PDF has no extractable text (it may be a scanned image).")
    return pages


def _read_pdf(content: bytes) -> list[str]:
    # pypdf opens a PDF restricted only by an owner password, as any viewer does;
    # reading a page of one that needs a user password raises.
    reader = PdfReader(BytesIO(content), strict=False)
    return [page.extract_text() for page in reader.pages]

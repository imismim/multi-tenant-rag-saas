"""What an uploaded file must look like. Pure functions and a streaming inspector.

- The filename is reduced to its basename (1-255 characters, no control characters).
- Its extension decides the type: `.pdf`, `.txt` or `.md` (case-insensitive). The client's
  `Content-Type` is never trusted.
- The content must match the extension: PDFs start with `%PDF-`; text and Markdown are UTF-8
  without NUL bytes.
- A file is 1 to `max_bytes` bytes long.
"""

import codecs
import hashlib
import re
import unicodedata
from dataclasses import dataclass

from app.domain.errors import InvalidInputError, PayloadTooLargeError, UnsupportedMediaTypeError

CONTENT_TYPES = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"}
MAX_FILENAME_LENGTH = 255
PDF_SIGNATURE = b"%PDF-"

_PATH_SEPARATORS = re.compile(r"[/\\]")


@dataclass(frozen=True, slots=True)
class UploadName:
    filename: str  # basename only
    extension: str  # lowercase, with the dot: ".pdf"
    content_type: str


_UNSUPPORTED_MESSAGE = (
    "Only PDF (.pdf), plain text (.txt) and Markdown (.md) files are accepted, "
    "and the content must match the extension."
)


def _unsupported() -> UnsupportedMediaTypeError:
    return UnsupportedMediaTypeError(_UNSUPPORTED_MESSAGE)


def check_filename(raw: str) -> UploadName:
    """Validate the client's filename; any directory part (`/` or `\\`) is dropped."""
    filename = _PATH_SEPARATORS.split(raw)[-1]
    if not 1 <= len(filename) <= MAX_FILENAME_LENGTH:
        raise InvalidInputError(f"The filename must have 1 to {MAX_FILENAME_LENGTH} characters.")
    if any(unicodedata.category(char) == "Cc" for char in filename):
        raise InvalidInputError("The filename must not contain control characters.")
    _, dot, suffix = filename.rpartition(".")
    extension = f".{suffix.lower()}" if dot else ""
    if extension not in CONTENT_TYPES:
        raise _unsupported()
    return UploadName(filename, extension, CONTENT_TYPES[extension])


class UploadInspector:
    """Checks a file chunk by chunk while it streams, and computes its size and SHA-256.

    `feed` raises as soon as a chunk breaks a rule, so a bad upload stops early;
    `finish` applies the rules that need the whole file.
    """

    def __init__(self, extension: str, *, max_bytes: int) -> None:
        self._extension = extension
        self._max_bytes = max_bytes
        self._size = 0
        self._digest = hashlib.sha256()
        self._head = b""  # the first bytes, up to the PDF signature's length
        self._utf8 = codecs.getincrementaldecoder("utf-8")()

    @property
    def size_bytes(self) -> int:
        return self._size

    @property
    def sha256(self) -> str:
        return self._digest.hexdigest()

    def feed(self, chunk: bytes) -> None:
        self._size += len(chunk)
        if self._size > self._max_bytes:
            raise PayloadTooLargeError(f"The file is larger than {self._max_bytes} bytes.")
        self._digest.update(chunk)
        if self._extension == ".pdf":
            self._check_pdf_head(chunk)
        else:
            self._check_text(chunk, final=False)

    def finish(self) -> None:
        if self._size == 0:
            raise InvalidInputError("The file is empty.", code="empty_file")
        if self._extension == ".pdf":
            if self._head != PDF_SIGNATURE:
                raise _unsupported()
        else:
            self._check_text(b"", final=True)

    def _check_pdf_head(self, chunk: bytes) -> None:
        if len(self._head) < len(PDF_SIGNATURE):
            self._head = (self._head + chunk)[: len(PDF_SIGNATURE)]
            if self._head != PDF_SIGNATURE[: len(self._head)]:
                raise _unsupported()

    def _check_text(self, chunk: bytes, *, final: bool) -> None:
        if b"\x00" in chunk:
            raise _unsupported()
        try:
            self._utf8.decode(chunk, final=final)
        except UnicodeDecodeError as exc:
            raise _unsupported() from exc

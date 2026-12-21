import hashlib

import pytest

from app.domain.errors import (
    InvalidInputError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.domain.uploads import UploadInspector, check_filename

MAX = 100


def inspect(extension: str, *chunks: bytes, max_bytes: int = MAX) -> UploadInspector:
    inspector = UploadInspector(extension, max_bytes=max_bytes)
    for chunk in chunks:
        inspector.feed(chunk)
    inspector.finish()
    return inspector


def assert_unsupported(extension: str, *chunks: bytes) -> None:
    with pytest.raises(UnsupportedMediaTypeError) as exc_info:
        inspect(extension, *chunks)
    assert exc_info.value.code == "unsupported_file_type"


# --- Filename ---


@pytest.mark.parametrize(
    ("raw", "extension", "content_type"),
    [
        ("report.pdf", ".pdf", "application/pdf"),
        ("notes.txt", ".txt", "text/plain"),
        ("README.md", ".md", "text/markdown"),
        ("SCAN.PDF", ".pdf", "application/pdf"),
        ("Notes.Md", ".md", "text/markdown"),
        ("archive.tar.txt", ".txt", "text/plain"),
    ],
)
def test_allowed_extensions_are_case_insensitive(
    raw: str, extension: str, content_type: str
) -> None:
    name = check_filename(raw)

    assert (name.filename, name.extension, name.content_type) == (raw, extension, content_type)


@pytest.mark.parametrize(
    "raw", ["report.docx", "report", "report.pdf.exe", "pdf", "report.", "report.html"]
)
def test_other_extensions_are_unsupported(raw: str) -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        check_filename(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/notes.md", "notes.md"),
        ("/abs/path/report.pdf", "report.pdf"),
        ("C:\\Users\\ada\\report.pdf", "report.pdf"),
        ("mixed/dirs\\notes.txt", "notes.txt"),
    ],
)
def test_any_path_is_stripped(raw: str, expected: str) -> None:
    assert check_filename(raw).filename == expected


def test_filename_of_255_characters_is_accepted() -> None:
    raw = "a" * 251 + ".pdf"

    assert check_filename(raw).filename == raw


@pytest.mark.parametrize("raw", ["a" * 252 + ".pdf", "", "some/dir/"])
def test_filename_must_have_1_to_255_characters(raw: str) -> None:
    with pytest.raises(InvalidInputError) as exc_info:
        check_filename(raw)
    assert exc_info.value.code == "validation_error"


@pytest.mark.parametrize("raw", ["bad\x00name.txt", "line\nbreak.md", "tab\there.pdf"])
def test_control_characters_in_filename_are_rejected(raw: str) -> None:
    with pytest.raises(InvalidInputError):
        check_filename(raw)


# --- Size and digest ---


def test_size_and_sha256_are_computed_over_all_chunks() -> None:
    inspector = inspect(".txt", b"hello ", b"world")

    assert inspector.size_bytes == 11
    assert inspector.sha256 == hashlib.sha256(b"hello world").hexdigest()


def test_exactly_max_bytes_is_accepted() -> None:
    assert inspect(".txt", b"a" * 60, b"b" * 40).size_bytes == MAX


def test_one_byte_over_max_is_too_large_as_soon_as_it_arrives() -> None:
    inspector = UploadInspector(".txt", max_bytes=MAX)
    inspector.feed(b"a" * MAX)

    with pytest.raises(PayloadTooLargeError) as exc_info:
        inspector.feed(b"b")
    assert exc_info.value.code == "file_too_large"


@pytest.mark.parametrize("extension", [".pdf", ".txt", ".md"])
def test_empty_file_is_rejected(extension: str) -> None:
    with pytest.raises(InvalidInputError) as exc_info:
        inspect(extension)
    assert exc_info.value.code == "empty_file"


def test_empty_chunks_do_not_count_as_content() -> None:
    with pytest.raises(InvalidInputError, match="empty"):
        inspect(".txt", b"", b"")


# --- PDF ---


def test_pdf_with_signature_is_accepted() -> None:
    inspect(".pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n binary \x00 body")


def test_pdf_signature_split_across_chunks_is_accepted() -> None:
    inspect(".pdf", b"%P", b"D", b"F-1.4 rest")


@pytest.mark.parametrize(
    "chunks",
    [(b"<html>not a pdf</html>",), (b"%PD",), (b"%P", b"DX-1.4"), (b" %PDF-1.7",)],
)
def test_pdf_without_signature_is_unsupported(chunks: tuple[bytes, ...]) -> None:
    assert_unsupported(".pdf", *chunks)


def test_pdf_mismatch_is_reported_before_the_rest_is_read() -> None:
    inspector = UploadInspector(".pdf", max_bytes=MAX)

    with pytest.raises(UnsupportedMediaTypeError):
        inspector.feed(b"PK\x03\x04")


# --- Text ---


@pytest.mark.parametrize("extension", [".txt", ".md"])
def test_utf8_text_is_accepted(extension: str) -> None:
    inspect(extension, "# Привіт, світ 👋\n".encode())


def test_multibyte_character_split_across_chunks_is_accepted() -> None:
    encoded = "é".encode()
    inspect(".txt", b"caf", encoded[:1], encoded[1:])


@pytest.mark.parametrize("extension", [".txt", ".md"])
@pytest.mark.parametrize(
    "chunks",
    [
        (b"latin-1 caf\xe9 text",),
        (b"text with a NUL\x00byte",),
        (b"ends mid-character \xc3",),
        (b"%PDF-1.7 \xff\xfe",),
    ],
)
def test_non_utf8_or_nul_text_is_unsupported(extension: str, chunks: tuple[bytes, ...]) -> None:
    assert_unsupported(extension, *chunks)

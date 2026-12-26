import pytest

from app.domain.errors import PermanentFailureError
from app.domain.parsing import PageText, extract_pages, normalize_text
from tests.pdf_builder import encrypt_pdf, make_pdf

PDF, TEXT, MARKDOWN = "application/pdf", "text/plain", "text/markdown"
UNREADABLE_PDF = "The file could not be read as a PDF."
SCANNED_PDF = "The PDF has no extractable text (it may be a scanned image)."
NO_TEXT = "The document contains no text."


def failure(content: bytes, content_type: str) -> str:
    with pytest.raises(PermanentFailureError) as exc_info:
        extract_pages(content, content_type)
    return exc_info.value.message


# --- Normalization ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a\r\nb", "a\nb"),
        ("a\rb", "a\nb"),
        ("a\n\n\n\n\nb", "a\n\nb"),
        ("a\n\nb", "a\n\nb"),
        # Lines holding only spaces count as empty, so they collapse too.
        ("a\n  \n\t\n \nb", "a\n\nb"),
        ("a   \nb\t", "a\nb"),
        ("  \n\n a b \n\n", "a b"),
        ("nul\x00 bytes\x00", "nul bytes"),
        ("Київ, \u0434\u043e\u0431\u0440\u0438\u0439 день", "Київ, добрий день"),
        (" \n\x00\r\n\t", ""),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


# --- Plain text and Markdown ---


@pytest.mark.parametrize("content_type", [TEXT, MARKDOWN])
def test_text_is_one_page_without_a_page_number(content_type: str) -> None:
    hello = "Привіт, світе."
    content = f"# Title\r\n\r\n\r\n\r\n{hello}\n".encode()

    assert extract_pages(content, content_type) == [PageText(page=None, text=f"# Title\n\n{hello}")]


def test_a_utf8_byte_order_mark_is_dropped() -> None:
    assert extract_pages(b"\xef\xbb\xbfhello", TEXT) == [PageText(page=None, text="hello")]


@pytest.mark.parametrize("content", [b" \n\t\r\n ", b"\n\n"])
def test_text_without_any_content_fails(content: bytes) -> None:
    assert failure(content, TEXT) == NO_TEXT


def test_text_that_is_not_utf8_fails() -> None:
    assert failure(b"caf\xe9", TEXT) == "The document is not valid UTF-8 text."


def test_an_unsupported_content_type_fails() -> None:
    assert failure(b"data", "application/msword") == "Documents of this type cannot be indexed."


# --- PDF ---


def test_pdf_text_is_extracted_per_page_with_1_based_numbers() -> None:
    pdf = make_pdf(["First page\nsecond line", "Page two (with parens)"])

    assert extract_pages(pdf, PDF) == [
        PageText(page=1, text="First page\nsecond line"),
        PageText(page=2, text="Page two (with parens)"),
    ]


def test_empty_pdf_pages_are_skipped_but_keep_their_numbering() -> None:
    pdf = make_pdf(["", "Only the second page has text", "   "])

    assert extract_pages(pdf, PDF) == [PageText(page=2, text="Only the second page has text")]


def test_pdf_without_extractable_text_fails_as_scanned() -> None:
    assert failure(make_pdf(["", ""]), PDF) == SCANNED_PDF


def test_pdf_without_pages_fails_as_scanned() -> None:
    assert failure(make_pdf([]), PDF) == SCANNED_PDF


@pytest.mark.parametrize(
    "content",
    [
        b"%PDF-1.7\nthis is not really a pdf",
        b"%PDF-",
        make_pdf(["Cut in half"])[:150],
    ],
)
def test_broken_pdf_fails(content: bytes) -> None:
    assert failure(content, PDF) == UNREADABLE_PDF


def test_password_protected_pdf_fails() -> None:
    pdf = encrypt_pdf(make_pdf(["Secret"]), user_password="secret")

    assert failure(pdf, PDF) == UNREADABLE_PDF


def test_pdf_restricted_only_by_an_owner_password_is_read() -> None:
    """Any viewer opens it without a password, so it is indexed like any other PDF."""
    pdf = encrypt_pdf(make_pdf(["Open to read"]), user_password="")

    assert extract_pages(pdf, PDF) == [PageText(page=1, text="Open to read")]


def test_failure_messages_never_contain_document_text() -> None:
    message = failure(b"%PDF-1.7\nCONFIDENTIAL figures", PDF)

    assert "CONFIDENTIAL" not in message

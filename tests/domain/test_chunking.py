from itertools import pairwise

import pytest

from app.domain.chunking import TextChunk, chunk_pages, split_text
from app.domain.errors import PermanentFailureError
from app.domain.parsing import PageText

WORDS = " ".join(f"word{i:03d}" for i in range(200))  # 1599 characters, 8 per word


def shared_prefix(previous: str, current: str) -> int:
    """Length of the longest start of `current` that `previous` ends with."""
    return max((k for k in range(1, len(current) + 1) if previous.endswith(current[:k])), default=0)


# --- split_text ---


def test_text_within_the_size_is_one_chunk() -> None:
    assert split_text("A short paragraph.", size=100, overlap=20) == ["A short paragraph."]


@pytest.mark.parametrize(
    "text",
    [
        WORDS,
        "\n\n".join(WORDS[i : i + 300] for i in range(0, len(WORDS), 300)),
        "x" * 1000,
        ("Sentence one is here. " * 40).strip(),
        "ї" * 333 + " " + "🙂" * 250,
    ],
)
@pytest.mark.parametrize(("size", "overlap"), [(100, 0), (100, 30), (120, 99), (50, 10)])
def test_every_chunk_fits_the_size(text: str, size: int, overlap: int) -> None:
    chunks = split_text(text, size=size, overlap=overlap)

    assert chunks
    assert all(0 < len(chunk) <= size for chunk in chunks)


def test_paragraphs_are_the_preferred_split() -> None:
    words = " ".join(["b"] * 30)  # 59 characters with spaces: a word split would fit
    text = "a" * 60 + "\n\n" + words + "\n\n" + "c" * 10

    assert split_text(text, size=80, overlap=0) == ["a" * 60, words + "\n\n" + "c" * 10]


def test_lines_come_before_sentences() -> None:
    text = "Line one. Still line one.\nLine two. Still line two."

    assert split_text(text, size=30, overlap=0) == [
        "Line one. Still line one.",
        "Line two. Still line two.",
    ]


def test_sentences_come_before_words() -> None:
    text = "First sentence here! Second one here? Third one here."

    assert split_text(text, size=40, overlap=0) == [
        "First sentence here! Second one here?",
        "Third one here.",
    ]


def test_words_come_before_hard_splits() -> None:
    assert split_text("alpha beta gamma delta", size=12, overlap=0) == [
        "alpha beta",
        "gamma delta",
    ]


def test_text_without_separators_is_hard_split() -> None:
    assert split_text("x" * 250, size=100, overlap=0) == ["x" * 100, "x" * 100, "x" * 50]


def test_multibyte_text_is_measured_in_characters() -> None:
    chunks = split_text("ї" * 250, size=100, overlap=0)

    assert chunks == ["ї" * 100, "ї" * 100, "ї" * 50]


def test_consecutive_chunks_overlap_by_at_most_the_overlap() -> None:
    chunks = split_text(WORDS, size=100, overlap=30)

    overlaps = [shared_prefix(a, b) for a, b in pairwise(chunks)]
    assert all(0 < shared <= 30 for shared in overlaps)


def test_without_overlap_the_chunks_are_the_text_split_once() -> None:
    chunks = split_text(WORDS, size=100, overlap=0)

    assert " ".join(chunks) == WORDS


def test_with_overlap_no_word_is_lost_and_the_order_is_kept() -> None:
    chunks = split_text(WORDS, size=100, overlap=30)

    seen: list[str] = []
    for chunk in chunks:
        seen.extend(word for word in chunk.split() if not seen or word > seen[-1])
    assert seen == WORDS.split()


def test_chunks_are_stripped_and_whitespace_only_chunks_are_dropped() -> None:
    text = "a" * 50 + " \n\n" + " " * 60 + "\n\n" + "b" * 50

    assert split_text(text, size=55, overlap=0) == ["a" * 50, "b" * 50]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="size"):
        split_text("text", size=size, overlap=overlap)


# --- chunk_pages ---


def test_chunks_never_cross_a_page_and_ordinals_run_over_the_document() -> None:
    pages = [
        PageText(page=1, text="Short first page."),
        PageText(page=3, text="x" * 150),
        PageText(page=4, text="Short last page."),
    ]

    chunks = chunk_pages(pages, size=100, overlap=0, max_chunks=10)

    assert chunks == [
        TextChunk(ordinal=0, page=1, text="Short first page."),
        TextChunk(ordinal=1, page=3, text="x" * 100),
        TextChunk(ordinal=2, page=3, text="x" * 50),
        TextChunk(ordinal=3, page=4, text="Short last page."),
    ]


def test_text_documents_have_no_page_numbers() -> None:
    chunks = chunk_pages([PageText(page=None, text=WORDS)], size=200, overlap=50, max_chunks=100)

    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert {c.page for c in chunks} == {None}


def test_exactly_the_maximum_number_of_chunks_is_allowed() -> None:
    chunks = chunk_pages([PageText(page=None, text="x" * 300)], size=100, overlap=0, max_chunks=3)

    assert len(chunks) == 3


def test_more_chunks_than_the_maximum_fails_naming_both_counts() -> None:
    with pytest.raises(PermanentFailureError) as exc_info:
        chunk_pages([PageText(page=None, text="x" * 301)], size=100, overlap=0, max_chunks=3)

    assert exc_info.value.message == "The document is too large to index: 4 chunks, the limit is 3."

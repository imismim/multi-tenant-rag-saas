"""The committed corpus and questions are consistent. `load_dataset` checks each quote."""

from collections import Counter
from pathlib import Path

import evals
from app.core.config import Settings
from app.domain.chunking import chunk_pages
from app.domain.parsing import extract_pages
from evals.dataset import first_relevant_rank, load_dataset

DATASET = load_dataset(Path(evals.__file__).parent)


def test_questions_cover_every_document_and_group() -> None:
    answerable = [question for question in DATASET.questions if question.answerable]

    assert Counter(question.tags[0] for question in answerable) == {"en": 26, "uk": 8, "cross": 6}
    assert len(DATASET.questions) - len(answerable) == 8
    assert {question.document for question in answerable} == set(DATASET.documents)


def test_every_quote_is_whole_in_a_chunk_at_the_default_settings() -> None:
    defaults = Settings.model_fields
    chunks = [
        (name, chunk.text)
        for name, content in DATASET.documents.items()
        for chunk in chunk_pages(
            extract_pages(content, "text/markdown"),
            size=defaults["chunk_size_chars"].default,
            overlap=defaults["chunk_overlap_chars"].default,
            max_chunks=defaults["max_chunks_per_document"].default,
        )
    ]

    lost = [
        question.id
        for question in DATASET.questions
        if question.answerable and first_relevant_rank(question, chunks) is None
    ]
    assert lost == []

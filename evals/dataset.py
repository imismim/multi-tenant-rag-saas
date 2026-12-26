"""The eval dataset: a corpus of Markdown documents and questions about them.

Relevance is labelled by an exact quote (`evidence`), not by chunk id, so labels survive a
change of chunking settings.
"""

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# Shorter than the default chunk overlap, so a quote is not lost at a chunk boundary.
MAX_EVIDENCE_CHARS = 150

_KEYS = {"id", "text", "document", "evidence", "facts", "tags"}


class DatasetError(ValueError):
    """The dataset files contain a mistake."""


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    text: str
    document: str | None  # None, like `evidence`, when the corpus does not hold the answer
    evidence: str | None
    facts: tuple[tuple[str, ...], ...]  # an answer needs one alternative of every group
    tags: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return self.document is not None


@dataclass(frozen=True, slots=True)
class Dataset:
    documents: dict[str, bytes]  # file content by filename
    questions: list[Question]


def load_dataset(root: Path) -> Dataset:
    """Read `corpus/*.md` and `questions.toml` under `root`. Raises `DatasetError`."""
    documents = {path.name: path.read_bytes() for path in sorted((root / "corpus").glob("*.md"))}
    with (root / "questions.toml").open("rb") as file:
        entries = tomllib.load(file).get("question", [])
    if not entries:
        raise DatasetError("The dataset has no questions.")
    questions: list[Question] = []
    seen: set[str] = set()
    for entry in entries:
        question = _question(entry, documents)
        if question.id in seen:
            raise DatasetError(f"{question.id}: duplicate id")
        seen.add(question.id)
        questions.append(question)
    return Dataset(documents=documents, questions=questions)


def contains_evidence(question: Question, document: str, text: str) -> bool:
    """Whether this chunk of `document` holds the question's evidence."""
    return (
        question.evidence is not None
        and document == question.document
        and _normalized(question.evidence) in _normalized(text)
    )


def first_relevant_rank(question: Question, ranked: Sequence[tuple[str, str]]) -> int | None:
    """The rank, from 1, of the first relevant (filename, chunk text) in `ranked`."""
    for rank, (document, text) in enumerate(ranked, start=1):
        if contains_evidence(question, document, text):
            return rank
    return None


def _question(entry: dict[str, object], documents: dict[str, bytes]) -> Question:
    name = entry.get("id")
    if not isinstance(name, str) or not name:
        raise DatasetError("A question has no id.")
    if unknown := sorted(entry.keys() - _KEYS):
        raise DatasetError(f"{name}: unknown keys {', '.join(unknown)}")
    text = entry.get("text")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"{name}: text is missing")
    document, evidence = entry.get("document"), entry.get("evidence")
    facts = _facts(name, entry.get("facts", []))
    if document is None and evidence is None:
        if facts:
            raise DatasetError(f"{name}: an unanswerable question has no facts")
    elif isinstance(document, str) and isinstance(evidence, str) and evidence.strip():
        if not facts:
            raise DatasetError(f"{name}: an answerable question needs facts")
        _check_evidence(name, document, evidence, documents)
    else:
        raise DatasetError(f"{name}: document and evidence go together")
    return Question(
        id=name,
        text=text,
        document=document if isinstance(document, str) else None,
        evidence=evidence if isinstance(evidence, str) else None,
        facts=facts,
        tags=_strings(name, entry.get("tags", [])),
    )


def _check_evidence(name: str, document: str, evidence: str, documents: dict[str, bytes]) -> None:
    if document not in documents:
        raise DatasetError(f"{name}: unknown document {document}")
    if len(evidence) > MAX_EVIDENCE_CHARS:
        raise DatasetError(f"{name}: the evidence is longer than {MAX_EVIDENCE_CHARS} characters")
    if _normalized(evidence) not in _normalized(documents[document].decode("utf-8")):
        raise DatasetError(f"{name}: the evidence is not in {document}")


def _facts(name: str, value: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, list):
        raise DatasetError(f"{name}: facts must be a list of lists of strings")
    groups = tuple(_strings(name, group) for group in value)
    if not all(groups):
        raise DatasetError(f"{name}: a group of facts is empty")
    return groups


def _strings(name: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise DatasetError(f"{name}: expected a list of strings")
    return tuple(value)


def _normalized(text: str) -> str:
    return " ".join(text.split())

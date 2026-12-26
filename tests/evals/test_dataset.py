from pathlib import Path

import pytest

from evals.dataset import DatasetError, Question, first_relevant_rank, load_dataset

ANSWERABLE = """
[[question]]
id = "returns"
text = "How long do I have?"
document = "returns.md"
evidence = "within 23 days"
facts = [["23", "twenty-three"]]
tags = ["en"]
"""
UNANSWERABLE = """
[[question]]
id = "cup"
text = "Who won the cup?"
tags = ["en", "off-topic"]
"""


def write(root: Path, questions: str) -> Path:
    (root / "corpus").mkdir(exist_ok=True)
    (root / "corpus" / "returns.md").write_text("Return it within\n23 days.\n", encoding="utf-8")
    (root / "questions.toml").write_text(questions, encoding="utf-8")
    return root


def test_documents_and_questions_are_loaded(tmp_path: Path) -> None:
    dataset = load_dataset(write(tmp_path, ANSWERABLE + UNANSWERABLE))

    assert dataset.documents == {"returns.md": b"Return it within\n23 days.\n"}
    answerable, unanswerable = dataset.questions
    assert answerable == Question(
        id="returns",
        text="How long do I have?",
        document="returns.md",
        evidence="within 23 days",
        facts=(("23", "twenty-three"),),
        tags=("en",),
    )
    assert answerable.answerable
    assert not unanswerable.answerable


@pytest.mark.parametrize(
    ("questions", "message"),
    [
        ("", "no questions"),
        (ANSWERABLE * 2, "returns: duplicate id"),
        (ANSWERABLE.replace("returns.md", "other.md"), "returns: unknown document other.md"),
        (ANSWERABLE.replace("23 days", "99 days"), "returns: the evidence is not in"),
        (ANSWERABLE.replace("within 23 days", "x" * 151), "returns: the evidence is longer"),
        (ANSWERABLE.replace('evidence = "within 23 days"', ""), "returns: document and evidence"),
        (ANSWERABLE.replace('[["23", "twenty-three"]]', "[]"), "returns: an answerable question"),
        (UNANSWERABLE + 'facts = [["x"]]', "cup: an unanswerable question"),
        (UNANSWERABLE + 'typo = "x"', "cup: unknown keys typo"),
        (UNANSWERABLE.replace('text = "Who won the cup?"', ""), "cup: text"),
    ],
)
def test_mistakes_in_the_dataset_are_reported(tmp_path: Path, questions: str, message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        load_dataset(write(tmp_path, questions))


def test_the_first_chunk_of_the_right_document_with_the_evidence_is_relevant(
    tmp_path: Path,
) -> None:
    [question] = load_dataset(write(tmp_path, ANSWERABLE)).questions
    ranked = [
        ("other.md", "within 23 days"),  # right words, wrong document
        ("returns.md", "Something else."),
        ("returns.md", "Return it within\n  23 days."),  # whitespace does not matter
        ("returns.md", "within 23 days"),
    ]

    assert first_relevant_rank(question, ranked) == 3
    assert first_relevant_rank(question, ranked[:2]) is None

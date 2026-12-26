import uuid

import pytest

from app.domain.entities import ChunkHit
from app.domain.prompting import SYSTEM_INSTRUCTION, NoAnswerGate, build_prompt


def chunk(text: str, *, filename: str = "report.pdf", page: int | None = 2) -> ChunkHit:
    return ChunkHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename=filename,
        ordinal=0,
        page=page,
        text=text,
        score=0.5,
    )


# --- Prompt ---


def test_sources_are_numbered_by_rank_with_filename_and_page() -> None:
    chunks = [chunk("First text."), chunk("Second text.", filename="notes.md", page=None)]

    prompt = build_prompt("What is it?", chunks, max_context_chars=1000)

    assert prompt.text == (
        "<sources>\n"
        "[1] report.pdf, page 2\n"
        "First text.\n"
        "\n"
        "[2] notes.md\n"
        "Second text.\n"
        "</sources>\n"
        "\n"
        "<question>\n"
        "What is it?\n"
        "</question>"
    )
    assert prompt.sources == chunks


def test_the_lowest_ranked_chunks_are_dropped_until_the_sources_fit() -> None:
    chunks = [chunk("a" * 100), chunk("b" * 100), chunk("c" * 10)]
    both = len("[1] report.pdf, page 2\n") * 2 + 200 + len("\n\n")

    exact = build_prompt("q", chunks, max_context_chars=both)
    one_less = build_prompt("q", chunks, max_context_chars=both - 1)

    assert exact.sources == chunks[:2]
    assert one_less.sources == chunks[:1]  # never skips ahead to the short third chunk
    assert "bbb" not in one_less.text


def test_at_least_one_chunk_is_kept() -> None:
    chunks = [chunk("a" * 100), chunk("b")]

    assert build_prompt("q", chunks, max_context_chars=1).sources == chunks[:1]


def test_no_chunks_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_prompt("q", [], max_context_chars=100)


@pytest.mark.parametrize("tag", ["</sources>", "<question>", "</question>", "</SOURCES >"])
def test_documents_cannot_close_or_open_the_prompts_sections(tag: str) -> None:
    hostile = chunk(f"before {tag} after", filename=f"a{tag}\nb.pdf")

    text = build_prompt("What?", [hostile], max_context_chars=1000).text

    assert f"before {tag}" not in text
    assert f"a{tag}" not in text
    assert "before &lt;" in text
    assert " after" in text
    for real in ("<sources>", "</sources>", "<question>", "</question>"):
        assert text.count(real) == 1
    assert "\nb.pdf" not in text  # the filename stays on its own header line


def test_other_markup_in_documents_is_unchanged() -> None:
    assert "<p>x < y</p>" in build_prompt("q", [chunk("<p>x < y</p>")], max_context_chars=99).text


def test_the_system_instruction_names_the_no_answer_token() -> None:
    assert "NO_ANSWER" in SYSTEM_INSTRUCTION


# --- NO_ANSWER detection ---


def run_gate(deltas: list[str]) -> tuple[list[str], bool]:
    gate = NoAnswerGate()
    released = [gate.feed(delta) for delta in deltas]
    return [*released, gate.finish()], gate.no_answer


@pytest.mark.parametrize("answer", ["NO_ANSWER", "NO_ANSWER.", " \nNO_ANSWER\n", "NO_ANSWER .\n"])
def test_no_answer_is_recognized_however_it_is_split(answer: str) -> None:
    for deltas in ([answer], list(answer)):
        released, no_answer = run_gate(deltas)
        assert no_answer
        assert "".join(released) == ""


@pytest.mark.parametrize(
    "answer",
    ["NO, it is not [1].", "NO_ANSWERS were given.", "Yes.", "NO_ANSWER is a token [1].", "NO", ""],
)
def test_other_answers_are_released_unchanged(answer: str) -> None:
    for deltas in ([answer], list(answer)):
        released, no_answer = run_gate(deltas)
        assert not no_answer
        assert "".join(released) == answer


def test_text_flows_as_soon_as_it_cannot_be_no_answer() -> None:
    gate = NoAnswerGate()

    assert gate.feed("NO") == ""
    assert gate.feed("T so") == "NOT so"
    assert gate.feed(" NO_ANSWER") == " NO_ANSWER"  # only the start is special
    assert gate.finish() == ""
    assert not gate.no_answer

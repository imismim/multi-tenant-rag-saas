import pytest

from app.domain.citations import CitationParser


def parse(deltas: list[str], source_count: int = 8) -> tuple[str, list[int]]:
    parser = CitationParser(source_count)
    text = "".join(parser.feed(delta) for delta in deltas) + parser.finish()
    return text, parser.cited


@pytest.mark.parametrize(
    ("answer", "text", "cited"),
    [
        ("Plain text.", "Plain text.", []),
        ("Fact [2].", "Fact [2].", [2]),
        ("Fact [1, 3].", "Fact [1, 3].", [1, 3]),
        ("Fact [1,3].", "Fact [1,3].", [1, 3]),
        ("Fact [3][1].", "Fact [3][1].", [3, 1]),
        ("A [2]. B [1]. C [2].", "A [2]. B [1]. C [2].", [2, 1]),
        # Numbers that are not sources are removed.
        ("Fact [9].", "Fact .", []),
        ("Fact [0][8].", "Fact [8].", [8]),
        ("Fact [1, 9].", "Fact [1].", [1]),
        ("Fact [9, 2, 0, 3].", "Fact [2, 3].", [2, 3]),
        # Not markers.
        ("See [see this] and [] or [1a] [1; 2] [a, 1].",) * 2 + ([],),
        ("In [2024] and arr[", "In [2024] and arr[", []),
        ("Nested [[1]].", "Nested [[1]].", [1]),
        ("[\u0661]", "[\u0661]", []),  # an Arabic digit: only ASCII ones count
    ],
)
def test_markers_are_kept_cleaned_and_reported_at_every_split(
    answer: str, text: str, cited: list[int]
) -> None:
    assert parse([answer]) == (text, cited)
    assert parse(list(answer)) == (text, cited)
    for position in range(len(answer) + 1):
        assert parse([answer[:position], answer[position:]]) == (text, cited)


def test_only_a_possible_marker_is_held_back() -> None:
    parser = CitationParser(20)

    assert parser.feed("Fact [1") == "Fact "
    assert parser.feed("2") == ""
    assert parser.feed("] and [") == "[12] and "
    assert parser.feed("see") == "[see"
    assert parser.finish() == ""
    assert parser.cited == [12]


def test_an_unfinished_marker_is_released_at_the_end() -> None:
    assert parse(["cut off [1"]) == ("cut off [1", [])

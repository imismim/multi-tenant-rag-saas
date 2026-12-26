"""Citation markers (`[2]`, `[1, 3]`, `[1][3]`) in a streamed answer.

Numbers of one to three digits count as markers, so a bracketed year such as `[2024]` is
ordinary text. Known limit: text such as `x[1]` is read as a marker.
"""

import re

_NUMBERS = r"[0-9]{1,3}(?:, ?[0-9]{1,3})*"
_MARKER = re.compile(rf"\[({_NUMBERS})\]")
# The end of the text so far, if it may be the start of a marker.
_UNFINISHED = re.compile(rf"\[(?:{_NUMBERS}(?:, ?)?)?\Z")


class CitationParser:
    """Feed every text delta, then call `finish`. Markers for sources 1 to `source_count`
    stay in the text; other numbers are removed from it. A marker split across deltas is
    held back until it is complete."""

    def __init__(self, source_count: int) -> None:
        self._source_count = source_count
        self._held = ""
        self._cited: dict[int, None] = {}  # insertion-ordered set

    @property
    def cited(self) -> list[int]:
        """The source numbers cited so far, in order of first use."""
        return list(self._cited)

    def feed(self, text: str) -> str:
        """The text that may be shown now, with markers cleaned."""
        text = self._held + text
        unfinished = _UNFINISHED.search(text)
        end = unfinished.start() if unfinished else len(text)
        self._held = text[end:]
        return _MARKER.sub(self._clean, text[:end])

    def finish(self) -> str:
        """The text still held back: it never became a marker."""
        released, self._held = self._held, ""
        return released

    def _clean(self, marker: re.Match[str]) -> str:
        numbers = [int(number) for number in marker[1].split(",")]
        valid = [number for number in numbers if 1 <= number <= self._source_count]
        self._cited.update(dict.fromkeys(valid))
        if len(valid) == len(numbers):
            return marker[0]
        return f"[{', '.join(map(str, valid))}]" if valid else ""

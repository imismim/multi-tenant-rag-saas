"""What an `LLMClient` streams."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class Completed:
    """The last event of a stream."""

    truncated: bool  # the output limit cut the answer off
    input_tokens: int | None
    output_tokens: int | None  # the visible text only, without the model's thinking


type LLMEvent = TextDelta | Completed

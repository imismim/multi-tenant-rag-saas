from typing import Annotated

from pydantic import BeforeValidator, EmailStr, StringConstraints


def _strip(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


Email = Annotated[EmailStr, BeforeValidator(_strip)]
# User names and workspace names share the database CHECK of 1-100 characters.
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]

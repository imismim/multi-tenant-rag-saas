"""Domain entities: plain, immutable data. Repositories map ORM rows to these."""

import uuid
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RefreshTokenRecord:
    """What the server remembers about an active refresh token (stored under its hash)."""

    user_id: uuid.UUID
    family_id: uuid.UUID

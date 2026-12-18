"""Domain entities: plain, immutable data. Repositories map ORM rows to these."""

import uuid
from dataclasses import dataclass
from datetime import datetime


def normalize_email(email: str) -> str:
    """Emails are stored and compared stripped and lowercased."""
    return email.strip().lower()


@dataclass(frozen=True, slots=True)
class User:
    """A registered user. Global, not tenant data: users join workspaces via memberships."""

    id: uuid.UUID
    email: str
    name: str
    password_hash: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class RefreshTokenRecord:
    """What the server remembers about an active refresh token (stored under its hash)."""

    user_id: uuid.UUID
    family_id: uuid.UUID

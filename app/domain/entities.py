"""Domain entities: plain, immutable data. Repositories map ORM rows to these."""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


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


class WorkspaceRole(StrEnum):
    """Values match the Postgres enum `workspace_role`. Listed from most to least powerful."""

    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"

    def at_least(self, minimum: "WorkspaceRole") -> bool:
        return _ROLE_RANK[self] >= _ROLE_RANK[minimum]


_ROLE_RANK = {WorkspaceRole.MEMBER: 0, WorkspaceRole.ADMIN: 1, WorkspaceRole.OWNER: 2}


@dataclass(frozen=True, slots=True)
class Workspace:
    id: uuid.UUID
    name: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Membership:
    """A user's role in a workspace. Tenant data: always scoped by `workspace_id`."""

    workspace_id: uuid.UUID
    user_id: uuid.UUID
    role: WorkspaceRole
    created_at: datetime


@dataclass(frozen=True, slots=True)
class UserWorkspace:
    """A workspace as seen by one member: the workspace and that member's role."""

    workspace: Workspace
    role: WorkspaceRole


@dataclass(frozen=True, slots=True)
class Member:
    """A membership joined with the member's public user fields."""

    user_id: uuid.UUID
    email: str
    name: str
    role: WorkspaceRole
    created_at: datetime  # when they joined the workspace


@dataclass(frozen=True, slots=True)
class RefreshTokenRecord:
    """What the server remembers about an active refresh token (stored under its hash)."""

    user_id: uuid.UUID
    family_id: uuid.UUID

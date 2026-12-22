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


class DocumentStatus(StrEnum):
    """Values match the Postgres enum `document_status`. Uploads start as `pending`."""

    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Document:
    """An uploaded file and its indexing state. Tenant data: always scoped by `workspace_id`."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    filename: str  # original basename as given by the client; never used in storage paths
    content_type: str  # set by the server from the extension
    size_bytes: int
    sha256: str  # hex digest of the content; unique per workspace
    status: DocumentStatus
    error_message: str | None
    uploaded_by: uuid.UUID | None  # None once the uploader's account is deleted
    created_at: datetime
    updated_at: datetime
    # Results of the last successful indexing run; set while `ready`, None otherwise.
    chunk_count: int | None
    indexed_at: datetime | None


@dataclass(frozen=True, slots=True)
class DocumentPage:
    """One page of a workspace's documents and the number of matches across all pages."""

    items: list[Document]
    total: int


@dataclass(frozen=True, slots=True)
class NewChunk:
    """A chunk to store: a piece of a document's text and its embedding."""

    ordinal: int  # position in the document, from 0
    page: int | None  # 1-based PDF page; None for text and Markdown
    text: str
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A stored piece of a document's text. Tenant data: always scoped by `workspace_id`.

    The embedding is not loaded with it; it is only used inside search queries.
    """

    id: uuid.UUID
    workspace_id: uuid.UUID
    document_id: uuid.UUID
    ordinal: int
    page: int | None
    text: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ChunkHit:
    """A chunk found by one retriever, with its source and the retriever's raw score.

    `score` is cosine similarity for vector search and `ts_rank_cd` for full-text search;
    the two scales are not comparable, which is why results are fused by rank.
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    ordinal: int
    page: int | None
    text: str
    score: float

"""SQLAlchemy ORM models. Import this module so Alembic sees every table."""

import uuid
from datetime import datetime

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.domain.entities import DocumentStatus, WorkspaceRole

USERS_EMAIL_UNIQUE_INDEX = "uq_users_email_lower"
DOCUMENTS_CONTENT_UNIQUE = "uq_documents_workspace_id_sha256"
# The one definition of the vector size. `Settings.embedding_dimension` must match it
# (tested); changing it needs a migration of `chunks.embedding`.
EMBEDDING_DIMENSION = 1024


class UserModel(Base):
    __tablename__ = "users"
    __table_args__ = (
        Index(USERS_EMAIL_UNIQUE_INDEX, func.lower("email"), unique=True),
        CheckConstraint("char_length(name) BETWEEN 1 AND 100", name="ck_users_name_length"),
        CheckConstraint("email = lower(btrim(email))", name="ck_users_email_normalized"),
    )
    # Fetch server-generated `created_at` with INSERT ... RETURNING.
    __mapper_args__ = {"eager_defaults": True}  # noqa: RUF012  (SQLAlchemy reads a plain dict)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    password_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


workspace_role = Enum(
    WorkspaceRole,
    name="workspace_role",
    # Store the lowercase values ("owner"), not the member names ("OWNER").
    values_callable=lambda roles: [role.value for role in roles],
)


class WorkspaceModel(Base):
    __tablename__ = "workspaces"
    __table_args__ = (
        CheckConstraint("char_length(name) BETWEEN 1 AND 100", name="ck_workspaces_name_length"),
    )
    __mapper_args__ = {"eager_defaults": True}  # noqa: RUF012  (SQLAlchemy reads a plain dict)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class MembershipModel(Base):
    """Tenant data. The primary key (workspace_id, user_id) also indexes `workspace_id`."""

    __tablename__ = "memberships"
    __table_args__ = (Index("ix_memberships_user_id", "user_id"),)
    __mapper_args__ = {"eager_defaults": True}  # noqa: RUF012  (SQLAlchemy reads a plain dict)

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[WorkspaceRole] = mapped_column(workspace_role)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


document_status = Enum(
    DocumentStatus,
    name="document_status",
    values_callable=lambda statuses: [status.value for status in statuses],
)


class DocumentModel(Base):
    """Tenant data. The unique (workspace_id, sha256) also indexes `workspace_id` lookups."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("workspace_id", "sha256", name=DOCUMENTS_CONTENT_UNIQUE),
        Index("ix_documents_workspace_id_created_at", "workspace_id", text("created_at DESC")),
        Index("ix_documents_workspace_id_status", "workspace_id", "status"),
        Index("ix_documents_uploaded_by", "uploaded_by"),
        CheckConstraint(
            "char_length(filename) BETWEEN 1 AND 255", name="ck_documents_filename_length"
        ),
        CheckConstraint("size_bytes > 0", name="ck_documents_size_bytes_positive"),
        CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name="ck_documents_sha256_hex"),
        CheckConstraint("chunk_count >= 0", name="ck_documents_chunk_count_non_negative"),
        # Target of the chunks' composite foreign key.
        UniqueConstraint("workspace_id", "id", name="uq_documents_workspace_id_id"),
    )
    __mapper_args__ = {"eager_defaults": True}  # noqa: RUF012  (SQLAlchemy reads a plain dict)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(Text)
    status: Mapped[DocumentStatus] = mapped_column(
        document_status, server_default=DocumentStatus.PENDING.value
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    uploaded_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ChunkModel(Base):
    """Tenant data. The composite foreign key keeps a chunk in its document's workspace.

    The HNSW and GIN indexes are created by hand in migration 0005 (autogenerate misses them).
    """

    __tablename__ = "chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "document_id"],
            ["documents.workspace_id", "documents.id"],
            name="fk_chunks_workspace_id_document_id_documents",
            ondelete="CASCADE",
        ),
        UniqueConstraint("document_id", "ordinal", name="uq_chunks_document_id_ordinal"),
        Index("ix_chunks_workspace_id_document_id", "workspace_id", "document_id"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        CheckConstraint("ordinal >= 0", name="ck_chunks_ordinal_non_negative"),
        CheckConstraint("page IS NULL OR page >= 1", name="ck_chunks_page_positive"),
        CheckConstraint("char_length(text) > 0", name="ck_chunks_text_not_empty"),
    )
    __mapper_args__ = {"eager_defaults": True}  # noqa: RUF012  (SQLAlchemy reads a plain dict)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    document_id: Mapped[uuid.UUID]
    ordinal: Mapped[int] = mapped_column(Integer)
    page: Mapped[int | None] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    # Deferred: loaded only when asked for; search compares them inside the database.
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIMENSION), deferred=True)
    # `simple` configuration: lowercased, not stemmed, so it suits every language.
    tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('simple', text)", persisted=True), deferred=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

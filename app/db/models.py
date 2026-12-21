"""SQLAlchemy ORM models. Import this module so Alembic sees every table."""

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.domain.entities import DocumentStatus, WorkspaceRole

USERS_EMAIL_UNIQUE_INDEX = "uq_users_email_lower"
DOCUMENTS_CONTENT_UNIQUE = "uq_documents_workspace_id_sha256"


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

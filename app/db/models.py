"""SQLAlchemy ORM models. Import this module so Alembic sees every table."""

import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Enum, ForeignKey, Index, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.domain.entities import WorkspaceRole

USERS_EMAIL_UNIQUE_INDEX = "uq_users_email_lower"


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

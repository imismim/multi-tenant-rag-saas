"""add chunks

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-21

Written by hand: autogenerate misses the HNSW and GIN indexes and the generated column.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR
from sqlalchemy.dialects import postgresql

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Fixed here on purpose: a migration must not change when the code's settings do.
EMBEDDING_DIMENSION = 1024


def upgrade() -> None:
    # Indexing results; set while a document is `ready`. Existing rows get NULL.
    op.add_column("documents", sa.Column("chunk_count", sa.Integer(), nullable=True))
    op.add_column("documents", sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint(
        "ck_documents_chunk_count_non_negative", "documents", "chunk_count >= 0"
    )
    # Target of the composite foreign key below (`id` alone is already unique).
    op.create_unique_constraint("uq_documents_workspace_id_id", "documents", ["workspace_id", "id"])

    op.create_table(
        "chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("workspace_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", VECTOR(EMBEDDING_DIMENSION), nullable=False),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('simple', text)", persisted=True),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_chunks"),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_chunks_workspace_id_workspaces",
            ondelete="CASCADE",
        ),
        # A chunk can never point at a document of another workspace.
        sa.ForeignKeyConstraint(
            ["workspace_id", "document_id"],
            ["documents.workspace_id", "documents.id"],
            name="fk_chunks_workspace_id_document_id_documents",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("document_id", "ordinal", name="uq_chunks_document_id_ordinal"),
        sa.CheckConstraint("ordinal >= 0", name="ck_chunks_ordinal_non_negative"),
        sa.CheckConstraint("page IS NULL OR page >= 1", name="ck_chunks_page_positive"),
        sa.CheckConstraint("char_length(text) > 0", name="ck_chunks_text_not_empty"),
    )
    # Both foreign keys and replace-by-document; leads with workspace_id for tenant filters.
    op.create_index("ix_chunks_workspace_id_document_id", "chunks", ["workspace_id", "document_id"])
    # Vector search (Phase 4). Voyage vectors are normalized, so cosine distance.
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    # Full-text search (Phase 4).
    op.execute("CREATE INDEX ix_chunks_tsv ON chunks USING gin (tsv)")


def downgrade() -> None:
    op.drop_index("ix_chunks_tsv", table_name="chunks")
    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks")
    op.drop_index("ix_chunks_workspace_id_document_id", table_name="chunks")
    op.drop_table("chunks")
    op.drop_constraint("uq_documents_workspace_id_id", "documents", type_="unique")
    op.drop_constraint("ck_documents_chunk_count_non_negative", "documents", type_="check")
    op.drop_column("documents", "indexed_at")
    op.drop_column("documents", "chunk_count")

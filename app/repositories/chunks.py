import uuid
from collections.abc import Sequence

from sqlalchemy import ColumnElement, Float, Select, delete, func, insert, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ChunkModel, DocumentModel
from app.domain.entities import Chunk, ChunkHit, NewChunk

# The text search configuration of `chunks.tsv`; queries must use the same one.
_TEXT_SEARCH_CONFIG: ColumnElement[str] = literal_column("'simple'::regconfig")


class ChunkRepository:
    """Every method takes `workspace_id` and filters by it."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def replace(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, chunks: Sequence[NewChunk]
    ) -> None:
        """Make `chunks` the document's only chunks: delete and insert in one savepoint,
        so either both happen or neither does. Re-running never duplicates chunks."""
        async with self._session.begin_nested():
            await self._delete(workspace_id, document_id)
            if chunks:
                await self._session.execute(
                    insert(ChunkModel),
                    [
                        {
                            "workspace_id": workspace_id,
                            "document_id": document_id,
                            "ordinal": chunk.ordinal,
                            "page": chunk.page,
                            "text": chunk.text,
                            "embedding": chunk.embedding,
                        }
                        for chunk in chunks
                    ],
                )

    async def delete_for_document(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> int:
        """Delete the document's chunks; return how many there were."""
        return await self._delete(workspace_id, document_id)

    async def list_for_document(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID
    ) -> list[Chunk]:
        """The document's chunks in document order, without embeddings."""
        rows = await self._session.execute(
            select(
                ChunkModel.id,
                ChunkModel.workspace_id,
                ChunkModel.document_id,
                ChunkModel.ordinal,
                ChunkModel.page,
                ChunkModel.text,
                ChunkModel.created_at,
            )
            .where(ChunkModel.workspace_id == workspace_id, ChunkModel.document_id == document_id)
            .order_by(ChunkModel.ordinal)
        )
        return [Chunk(*row) for row in rows]

    async def vector_search(
        self, workspace_id: uuid.UUID, embedding: Sequence[float], *, limit: int, ef_search: int
    ) -> list[ChunkHit]:
        """The workspace's `limit` chunks nearest to `embedding` by cosine distance.

        Iterative index scans keep the HNSW index scanning until `limit` rows of this
        workspace are found; without them the index returns the `ef_search` nearest rows of
        all workspaces and the filter can leave a small workspace with few or none.
        Both settings last until the end of the current transaction.
        """
        await self._session.execute(
            select(
                func.set_config("hnsw.iterative_scan", "strict_order", True),
                func.set_config("hnsw.ef_search", str(ef_search), True),
            )
        )
        # Rank over `chunks` alone, ordered by distance only, so Postgres can choose the HNSW
        # index (large workspace) or the workspace B-tree (small one). A join or a second sort
        # key here would rule out the index and sort every chunk of the workspace.
        distance = ChunkModel.embedding.op("<=>", return_type=Float)(list(embedding))
        nearest = (
            select(ChunkModel.id.label("id"), distance.label("distance"))
            .where(ChunkModel.workspace_id == workspace_id)
            .order_by(distance)
            .limit(limit)
            .subquery()
        )
        rows = await self._session.execute(
            _hits(workspace_id, score=1 - nearest.c.distance)
            .join(nearest, nearest.c.id == ChunkModel.id)
            .order_by(nearest.c.distance, ChunkModel.id)
        )
        return [ChunkHit(*row) for row in rows]

    async def text_search(
        self, workspace_id: uuid.UUID, query: str, *, limit: int
    ) -> list[ChunkHit]:
        """The workspace's best `limit` full-text matches for `query`, best first.

        `query` uses web search syntax (quoted phrases, `-word`, `or`). A query without
        searchable words (only punctuation, say) matches nothing.
        """
        tsquery = func.websearch_to_tsquery(_TEXT_SEARCH_CONFIG, query)
        rank = func.ts_rank_cd(ChunkModel.tsv, tsquery, type_=Float)
        rows = await self._session.execute(
            _hits(workspace_id, score=rank)
            .where(ChunkModel.tsv.bool_op("@@")(tsquery))
            .order_by(rank.desc(), ChunkModel.id)
            .limit(limit)
        )
        return [ChunkHit(*row) for row in rows]

    async def _delete(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> int:
        deleted = await self._session.scalars(
            delete(ChunkModel)
            .where(ChunkModel.workspace_id == workspace_id, ChunkModel.document_id == document_id)
            .returning(ChunkModel.id)
        )
        return len(deleted.all())


_HitRow = Select[uuid.UUID, uuid.UUID, str, int, int | None, str, float]


def _hits(workspace_id: uuid.UUID, *, score: ColumnElement[float]) -> _HitRow:
    """The columns of a `ChunkHit`, for the workspace's chunks only. Documents are joined on
    the composite key, so a chunk can only ever show its own workspace's filename."""
    return (
        select(
            ChunkModel.id,
            ChunkModel.document_id,
            DocumentModel.filename,
            ChunkModel.ordinal,
            ChunkModel.page,
            ChunkModel.text,
            score,
        )
        .join(
            DocumentModel,
            (DocumentModel.workspace_id == ChunkModel.workspace_id)
            & (DocumentModel.id == ChunkModel.document_id),
        )
        .where(ChunkModel.workspace_id == workspace_id)
    )

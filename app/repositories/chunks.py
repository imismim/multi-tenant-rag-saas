import uuid
from collections.abc import Sequence

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ChunkModel
from app.domain.entities import Chunk, NewChunk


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

    async def _delete(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> int:
        deleted = await self._session.scalars(
            delete(ChunkModel)
            .where(ChunkModel.workspace_id == workspace_id, ChunkModel.document_id == document_id)
            .returning(ChunkModel.id)
        )
        return len(deleted.all())

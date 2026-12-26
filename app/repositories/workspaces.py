import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import MembershipModel, WorkspaceModel
from app.domain.entities import UserWorkspace, Workspace
from app.domain.errors import NotFoundError


def _to_entity(model: WorkspaceModel) -> Workspace:
    return Workspace(id=model.id, name=model.name, created_at=model.created_at)


class WorkspaceRepository:
    """Methods take the workspace id; `list_for_user` is scoped through memberships."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, *, name: str) -> Workspace:
        model = WorkspaceModel(name=name)
        self._session.add(model)
        await self._session.flush()
        return _to_entity(model)

    async def get(self, workspace_id: uuid.UUID) -> Workspace | None:
        model = await self._get_model(workspace_id)
        return _to_entity(model) if model is not None else None

    async def rename(self, workspace_id: uuid.UUID, name: str) -> Workspace:
        model = await self._get_model(workspace_id)
        if model is None:
            raise NotFoundError("Workspace not found.")
        model.name = name
        await self._session.flush()
        return _to_entity(model)

    async def delete(self, workspace_id: uuid.UUID) -> None:
        """Hard delete; memberships (and later all workspace data) cascade in the DB."""
        await self._session.execute(delete(WorkspaceModel).where(WorkspaceModel.id == workspace_id))

    async def list_for_user(self, user_id: uuid.UUID) -> list[UserWorkspace]:
        """The user's workspaces with their role, by name."""
        rows = await self._session.execute(
            select(WorkspaceModel, MembershipModel.role)
            .join(MembershipModel, MembershipModel.workspace_id == WorkspaceModel.id)
            .where(MembershipModel.user_id == user_id)
            .order_by(func.lower(WorkspaceModel.name), WorkspaceModel.id)
        )
        return [UserWorkspace(workspace=_to_entity(ws), role=role) for ws, role in rows]

    async def _get_model(self, workspace_id: uuid.UUID) -> WorkspaceModel | None:
        # A query, not session.get(): the identity map could still hold a row the DB
        # already removed through a cascade.
        return await self._session.scalar(
            select(WorkspaceModel).where(WorkspaceModel.id == workspace_id)
        )

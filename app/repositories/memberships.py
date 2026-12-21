import uuid

from sqlalchemy import Select, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import MembershipModel, UserModel
from app.domain.entities import Member, Membership, WorkspaceRole
from app.domain.errors import ConflictError, NotFoundError


def _to_entity(model: MembershipModel) -> Membership:
    return Membership(
        workspace_id=model.workspace_id,
        user_id=model.user_id,
        role=model.role,
        created_at=model.created_at,
    )


def _members_query(workspace_id: uuid.UUID) -> Select[MembershipModel, str, str]:
    return (
        select(MembershipModel, UserModel.email, UserModel.name)
        .join(UserModel, UserModel.id == MembershipModel.user_id)
        .where(MembershipModel.workspace_id == workspace_id)
    )


def _to_member(model: MembershipModel, email: str, name: str) -> Member:
    return Member(
        user_id=model.user_id, email=email, name=name, role=model.role, created_at=model.created_at
    )


class MembershipRepository:
    """Every method takes `workspace_id` and filters by it."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID, role: WorkspaceRole
    ) -> Membership:
        """Raise `ConflictError("already_member")` if the user is already a member."""
        model = MembershipModel(workspace_id=workspace_id, user_id=user_id, role=role)
        try:
            # A savepoint, so a duplicate leaves the surrounding transaction usable.
            async with self._session.begin_nested():
                self._session.add(model)
        except IntegrityError as exc:
            if "pk_memberships" in str(exc.orig):
                raise ConflictError(
                    "The user is already a member of this workspace.", code="already_member"
                ) from exc
            raise
        return _to_entity(model)

    async def get(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Membership | None:
        model = await self._get_model(workspace_id, user_id)
        return _to_entity(model) if model is not None else None

    async def get_member(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Member | None:
        rows = await self._session.execute(
            _members_query(workspace_id).where(MembershipModel.user_id == user_id)
        )
        row = rows.one_or_none()
        return _to_member(*row) if row is not None else None

    async def list_members(self, workspace_id: uuid.UUID) -> list[Member]:
        """Members by join date, then email."""
        rows = await self._session.execute(
            _members_query(workspace_id).order_by(MembershipModel.created_at, UserModel.email)
        )
        return [_to_member(*row) for row in rows]

    async def set_role(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID, role: WorkspaceRole
    ) -> Membership:
        model = await self._get_model(workspace_id, user_id)
        if model is None:
            raise NotFoundError("Member not found.")
        model.role = role
        await self._session.flush()
        return _to_entity(model)

    async def delete(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> None:
        model = await self._get_model(workspace_id, user_id)
        if model is not None:
            await self._session.delete(model)
            await self._session.flush()

    async def lock_owner_count(self, workspace_id: uuid.UUID) -> int:
        """Count owners, locking their rows until the transaction ends.

        Two concurrent demotions or removals of owners serialize here, so the
        last-owner rule cannot be bypassed by racing requests.
        """
        rows = await self._session.scalars(
            select(MembershipModel.user_id)
            .where(
                MembershipModel.workspace_id == workspace_id,
                MembershipModel.role == WorkspaceRole.OWNER,
            )
            .with_for_update()
        )
        return len(rows.all())

    async def _get_model(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID
    ) -> MembershipModel | None:
        # A query, not session.get(): the identity map could still hold a row the DB
        # already removed through a cascade.
        return await self._session.scalar(
            select(MembershipModel).where(
                MembershipModel.workspace_id == workspace_id, MembershipModel.user_id == user_id
            )
        )

import uuid

from app.domain.entities import Member, Membership, WorkspaceRole
from app.domain.errors import NotFoundError
from app.domain.membership_rules import (
    ensure_can_add_member,
    ensure_can_change_role,
    ensure_can_remove_member,
)
from app.repositories.memberships import MembershipRepository
from app.repositories.users import UserRepository


def _member_not_found() -> NotFoundError:
    return NotFoundError("Member not found.")


class MembershipService:
    """Member management within one workspace; the rules live in `membership_rules`.

    `actor` is the caller's membership from `WorkspaceService.authorize`, so every
    operation is scoped to `actor.workspace_id`.
    """

    def __init__(self, *, memberships: MembershipRepository, users: UserRepository) -> None:
        self._memberships = memberships
        self._users = users

    async def list_members(self, actor: Membership) -> list[Member]:
        return await self._memberships.list_members(actor.workspace_id)

    async def add(self, actor: Membership, email: str, role: WorkspaceRole) -> Member:
        ensure_can_add_member(actor, role)
        user = await self._users.get_by_email(email)
        if user is None:
            raise NotFoundError("No registered user has this email.", code="user_not_found")
        await self._memberships.add(actor.workspace_id, user.id, role)
        return await self._get_member(actor.workspace_id, user.id)

    async def change_role(
        self, actor: Membership, user_id: uuid.UUID, role: WorkspaceRole
    ) -> Member:
        # Lock owners first, then re-read actor and target, so the rule sees one state.
        owner_count = await self._memberships.lock_owner_count(actor.workspace_id)
        actor = await self._reload_actor(actor)
        target = await self._get_target(actor.workspace_id, user_id)
        ensure_can_change_role(actor, target, role, owner_count)
        if role is not target.role:
            await self._memberships.set_role(actor.workspace_id, user_id, role)
        return await self._get_member(actor.workspace_id, user_id)

    async def remove(self, actor: Membership, user_id: uuid.UUID) -> None:
        owner_count = await self._memberships.lock_owner_count(actor.workspace_id)
        actor = await self._reload_actor(actor)
        target = await self._get_target(actor.workspace_id, user_id)
        ensure_can_remove_member(actor, target, owner_count)
        await self._memberships.delete(actor.workspace_id, user_id)

    async def _reload_actor(self, actor: Membership) -> Membership:
        """The actor's current membership: their role may have changed since authorization."""
        current = await self._memberships.get(actor.workspace_id, actor.user_id)
        if current is None:
            raise NotFoundError("Workspace not found.")
        return current

    async def _get_target(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Membership:
        target = await self._memberships.get(workspace_id, user_id)
        if target is None:
            raise _member_not_found()
        return target

    async def _get_member(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Member:
        member = await self._memberships.get_member(workspace_id, user_id)
        if member is None:
            raise _member_not_found()
        return member

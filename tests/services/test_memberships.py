import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.entities import WorkspaceRole
from app.domain.errors import NotFoundError, PermissionDeniedError
from app.repositories.memberships import MembershipRepository
from app.repositories.users import UserRepository
from app.repositories.workspaces import WorkspaceRepository
from app.services.memberships import MembershipService

pytestmark = pytest.mark.db

OWNER, MEMBER = WorkspaceRole.OWNER, WorkspaceRole.MEMBER


async def test_actor_role_is_rechecked_after_taking_the_owner_lock(session: AsyncSession) -> None:
    """A request authorized as owner must not act as owner if it was demoted meanwhile."""
    users, memberships = UserRepository(session), MembershipRepository(session)
    ada = await users.add(email="ada@example.com", name="Ada", password_hash="x")
    grace = await users.add(email="grace@example.com", name="Grace", password_hash="x")
    workspace = await WorkspaceRepository(session).add(name="W")
    stale_actor = await memberships.add(workspace.id, ada.id, OWNER)
    await memberships.add(workspace.id, grace.id, OWNER)
    await memberships.set_role(workspace.id, ada.id, MEMBER)  # demoted after authorization
    service = MembershipService(memberships=memberships, users=users)

    with pytest.raises(PermissionDeniedError):
        await service.remove(stale_actor, grace.id)
    with pytest.raises(PermissionDeniedError):
        await service.change_role(stale_actor, grace.id, MEMBER)


async def test_actor_removed_meanwhile_gets_not_found(session: AsyncSession) -> None:
    users, memberships = UserRepository(session), MembershipRepository(session)
    ada = await users.add(email="ada@example.com", name="Ada", password_hash="x")
    grace = await users.add(email="grace@example.com", name="Grace", password_hash="x")
    workspace = await WorkspaceRepository(session).add(name="W")
    stale_actor = await memberships.add(workspace.id, ada.id, OWNER)
    await memberships.add(workspace.id, grace.id, OWNER)
    await memberships.delete(workspace.id, ada.id)
    service = MembershipService(memberships=memberships, users=users)

    with pytest.raises(NotFoundError):
        await service.change_role(stale_actor, grace.id, MEMBER)

import uuid

from app.domain.entities import Membership, UserWorkspace, WorkspaceRole
from app.domain.errors import NotFoundError, PermissionDeniedError
from app.repositories.memberships import MembershipRepository
from app.repositories.workspaces import WorkspaceRepository


def _not_found() -> NotFoundError:
    return NotFoundError("Workspace not found.")


def _require_owner(actor: Membership) -> None:
    if actor.role is not WorkspaceRole.OWNER:
        raise PermissionDeniedError("Only owners can change or delete the workspace.")


class WorkspaceService:
    """Workspaces and access to them.

    Methods acting on one workspace take the caller's `Membership` (from `authorize`),
    so the workspace id always comes from a verified membership.
    """

    def __init__(
        self, *, workspaces: WorkspaceRepository, memberships: MembershipRepository
    ) -> None:
        self._workspaces = workspaces
        self._memberships = memberships

    async def authorize(
        self, workspace_id: uuid.UUID, user_id: uuid.UUID, min_role: WorkspaceRole
    ) -> Membership:
        """Return the caller's membership.

        Non-members (and unknown workspaces) get `NotFoundError`, so workspace ids cannot
        be probed; members below `min_role` get `PermissionDeniedError`.
        """
        membership = await self._memberships.get(workspace_id, user_id)
        if membership is None:
            raise _not_found()
        if not membership.role.at_least(min_role):
            raise PermissionDeniedError(f"This action requires the {min_role} role.")
        return membership

    async def create(self, user_id: uuid.UUID, name: str) -> UserWorkspace:
        workspace = await self._workspaces.add(name=name)
        await self._memberships.add(workspace.id, user_id, WorkspaceRole.OWNER)
        return UserWorkspace(workspace=workspace, role=WorkspaceRole.OWNER)

    async def list_for_user(self, user_id: uuid.UUID) -> list[UserWorkspace]:
        return await self._workspaces.list_for_user(user_id)

    async def get(self, actor: Membership) -> UserWorkspace:
        workspace = await self._workspaces.get(actor.workspace_id)
        if workspace is None:
            raise _not_found()
        return UserWorkspace(workspace=workspace, role=actor.role)

    async def rename(self, actor: Membership, name: str) -> UserWorkspace:
        _require_owner(actor)
        workspace = await self._workspaces.rename(actor.workspace_id, name)
        return UserWorkspace(workspace=workspace, role=actor.role)

    async def delete(self, actor: Membership) -> None:
        _require_owner(actor)
        await self._workspaces.delete(actor.workspace_id)

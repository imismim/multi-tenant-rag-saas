"""Who may change which memberships. Pure functions; services load the inputs.

- Only an owner may grant, change or revoke the `owner` role, or act on an owner's membership.
- Admins may add, remove, and switch members between `member` and `admin`.
- Any member may remove themselves (leave).
- The last owner cannot leave, be removed or be demoted.

`owner_count` is the number of owners in the workspace, read under a lock by the caller.
"""

from app.domain.entities import Membership, WorkspaceRole
from app.domain.errors import ConflictError, PermissionDeniedError

OWNER, ADMIN = WorkspaceRole.OWNER, WorkspaceRole.ADMIN


def _forbidden(message: str) -> PermissionDeniedError:
    return PermissionDeniedError(message)


def _require_admin(actor: Membership) -> None:
    if not actor.role.at_least(ADMIN):
        raise _forbidden("Only admins and owners can manage members.")


def _require_owner(actor: Membership) -> None:
    if actor.role is not OWNER:
        raise _forbidden("Only owners can grant, change or revoke the owner role.")


def _ensure_not_last_owner(target: Membership, owner_count: int) -> None:
    if target.role is OWNER and owner_count <= 1:
        raise ConflictError("A workspace must keep at least one owner.", code="last_owner")


def ensure_can_add_member(actor: Membership, role: WorkspaceRole) -> None:
    _require_admin(actor)
    if role is OWNER:
        _require_owner(actor)


def ensure_can_change_role(
    actor: Membership, target: Membership, new_role: WorkspaceRole, owner_count: int
) -> None:
    _require_admin(actor)
    if OWNER in (target.role, new_role):
        _require_owner(actor)
    if new_role is not OWNER:
        _ensure_not_last_owner(target, owner_count)


def ensure_can_remove_member(actor: Membership, target: Membership, owner_count: int) -> None:
    if actor.user_id != target.user_id:
        _require_admin(actor)
        if target.role is OWNER:
            _require_owner(actor)
    _ensure_not_last_owner(target, owner_count)

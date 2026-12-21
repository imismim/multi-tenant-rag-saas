import uuid
from datetime import UTC, datetime

import pytest

from app.domain.entities import Membership, WorkspaceRole
from app.domain.errors import ConflictError, PermissionDeniedError
from app.domain.membership_rules import (
    ensure_can_add_member,
    ensure_can_change_role,
    ensure_can_remove_member,
)

OWNER, ADMIN, MEMBER = WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.MEMBER
WORKSPACE_ID = uuid.uuid4()


def membership(role: WorkspaceRole) -> Membership:
    return Membership(
        workspace_id=WORKSPACE_ID,
        user_id=uuid.uuid4(),
        role=role,
        created_at=datetime(2026, 12, 18, tzinfo=UTC),
    )


def assert_forbidden(exc_info: pytest.ExceptionInfo[PermissionDeniedError]) -> None:
    assert exc_info.value.code == "forbidden"


def assert_last_owner(exc_info: pytest.ExceptionInfo[ConflictError]) -> None:
    assert exc_info.value.code == "last_owner"


# --- Role ordering ---


@pytest.mark.parametrize(
    ("role", "minimum", "expected"),
    [
        (OWNER, OWNER, True),
        (OWNER, ADMIN, True),
        (OWNER, MEMBER, True),
        (ADMIN, OWNER, False),
        (ADMIN, ADMIN, True),
        (ADMIN, MEMBER, True),
        (MEMBER, OWNER, False),
        (MEMBER, ADMIN, False),
        (MEMBER, MEMBER, True),
    ],
)
def test_role_at_least(role: WorkspaceRole, minimum: WorkspaceRole, expected: bool) -> None:
    assert role.at_least(minimum) is expected


def test_role_values_match_the_database_enum() -> None:
    assert [r.value for r in WorkspaceRole] == ["owner", "admin", "member"]


# --- Adding members ---


@pytest.mark.parametrize(
    ("actor", "role"),
    [(OWNER, OWNER), (OWNER, ADMIN), (OWNER, MEMBER), (ADMIN, ADMIN), (ADMIN, MEMBER)],
)
def test_allowed_additions(actor: WorkspaceRole, role: WorkspaceRole) -> None:
    ensure_can_add_member(membership(actor), role)


@pytest.mark.parametrize(
    ("actor", "role"),
    [(ADMIN, OWNER), (MEMBER, MEMBER), (MEMBER, ADMIN), (MEMBER, OWNER)],
)
def test_forbidden_additions(actor: WorkspaceRole, role: WorkspaceRole) -> None:
    with pytest.raises(PermissionDeniedError) as exc_info:
        ensure_can_add_member(membership(actor), role)
    assert_forbidden(exc_info)


# --- Changing roles (of someone else) ---


@pytest.mark.parametrize(
    ("actor", "target", "new_role"),
    [
        (OWNER, MEMBER, OWNER),
        (OWNER, MEMBER, ADMIN),
        (OWNER, ADMIN, OWNER),
        (OWNER, ADMIN, MEMBER),
        (OWNER, OWNER, ADMIN),  # another owner exists: the actor
        (OWNER, OWNER, MEMBER),
        (ADMIN, MEMBER, ADMIN),
        (ADMIN, ADMIN, MEMBER),
    ],
)
def test_allowed_role_changes(
    actor: WorkspaceRole, target: WorkspaceRole, new_role: WorkspaceRole
) -> None:
    ensure_can_change_role(membership(actor), membership(target), new_role, owner_count=2)


@pytest.mark.parametrize(
    ("actor", "target", "new_role"),
    [
        (ADMIN, MEMBER, OWNER),  # only owners grant owner
        (ADMIN, ADMIN, OWNER),
        (ADMIN, OWNER, ADMIN),  # only owners act on an owner's membership
        (ADMIN, OWNER, MEMBER),
        (MEMBER, MEMBER, ADMIN),  # members manage nobody
        (MEMBER, ADMIN, MEMBER),
    ],
)
def test_forbidden_role_changes(
    actor: WorkspaceRole, target: WorkspaceRole, new_role: WorkspaceRole
) -> None:
    with pytest.raises(PermissionDeniedError) as exc_info:
        ensure_can_change_role(membership(actor), membership(target), new_role, owner_count=2)
    assert_forbidden(exc_info)


def test_members_cannot_change_their_own_role() -> None:
    actor = membership(MEMBER)

    with pytest.raises(PermissionDeniedError):
        ensure_can_change_role(actor, actor, ADMIN, owner_count=1)


def test_admin_may_step_down_to_member() -> None:
    actor = membership(ADMIN)

    ensure_can_change_role(actor, actor, MEMBER, owner_count=1)


# --- Last owner ---


@pytest.mark.parametrize("new_role", [ADMIN, MEMBER])
def test_last_owner_cannot_demote_themselves(new_role: WorkspaceRole) -> None:
    owner = membership(OWNER)

    with pytest.raises(ConflictError) as exc_info:
        ensure_can_change_role(owner, owner, new_role, owner_count=1)
    assert_last_owner(exc_info)


@pytest.mark.parametrize("new_role", [ADMIN, MEMBER])
def test_owner_may_demote_themselves_when_another_owner_exists(new_role: WorkspaceRole) -> None:
    owner = membership(OWNER)

    ensure_can_change_role(owner, owner, new_role, owner_count=2)


def test_keeping_the_last_owner_an_owner_is_fine() -> None:
    owner = membership(OWNER)

    ensure_can_change_role(owner, owner, OWNER, owner_count=1)


def test_last_owner_cannot_leave() -> None:
    owner = membership(OWNER)

    with pytest.raises(ConflictError) as exc_info:
        ensure_can_remove_member(owner, owner, owner_count=1)
    assert_last_owner(exc_info)


def test_owner_may_leave_when_another_owner_exists() -> None:
    owner = membership(OWNER)

    ensure_can_remove_member(owner, owner, owner_count=2)


def test_last_owner_cannot_be_removed_or_demoted_even_with_a_stale_count() -> None:
    # Defense in depth: an owner acting on another owner when the count says one.
    actor, target = membership(OWNER), membership(OWNER)

    with pytest.raises(ConflictError):
        ensure_can_remove_member(actor, target, owner_count=1)
    with pytest.raises(ConflictError):
        ensure_can_change_role(actor, target, MEMBER, owner_count=1)


def test_admin_cannot_remove_the_last_owner() -> None:
    with pytest.raises(PermissionDeniedError):
        ensure_can_remove_member(membership(ADMIN), membership(OWNER), owner_count=1)


# --- Removing members ---


@pytest.mark.parametrize("role", [OWNER, ADMIN, MEMBER])
def test_anyone_may_leave(role: WorkspaceRole) -> None:
    actor = membership(role)

    ensure_can_remove_member(actor, actor, owner_count=2)


@pytest.mark.parametrize(
    ("actor", "target"),
    [(OWNER, OWNER), (OWNER, ADMIN), (OWNER, MEMBER), (ADMIN, ADMIN), (ADMIN, MEMBER)],
)
def test_allowed_removals(actor: WorkspaceRole, target: WorkspaceRole) -> None:
    ensure_can_remove_member(membership(actor), membership(target), owner_count=2)


@pytest.mark.parametrize(
    ("actor", "target"),
    [(ADMIN, OWNER), (MEMBER, OWNER), (MEMBER, ADMIN), (MEMBER, MEMBER)],
)
def test_forbidden_removals(actor: WorkspaceRole, target: WorkspaceRole) -> None:
    with pytest.raises(PermissionDeniedError) as exc_info:
        ensure_can_remove_member(membership(actor), membership(target), owner_count=2)
    assert_forbidden(exc_info)

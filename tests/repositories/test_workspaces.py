import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.entities import User, WorkspaceRole
from app.domain.errors import ConflictError
from app.repositories.memberships import MembershipRepository
from app.repositories.users import UserRepository
from app.repositories.workspaces import WorkspaceRepository

pytestmark = pytest.mark.db

OWNER, ADMIN, MEMBER = WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.MEMBER


@pytest.fixture
def workspaces(session: AsyncSession) -> WorkspaceRepository:
    return WorkspaceRepository(session)


@pytest.fixture
def memberships(session: AsyncSession) -> MembershipRepository:
    return MembershipRepository(session)


async def make_user(session: AsyncSession, name: str) -> User:
    return await UserRepository(session).add(
        email=f"{name.lower()}@example.com", name=name, password_hash="unused"
    )


# --- Workspaces ---


async def test_add_and_get_workspace(workspaces: WorkspaceRepository) -> None:
    created = await workspaces.add(name="Research")

    assert created.name == "Research"
    assert created.created_at.tzinfo is not None
    assert await workspaces.get(created.id) == created
    assert await workspaces.get(uuid.uuid4()) is None


async def test_rename_workspace(workspaces: WorkspaceRepository) -> None:
    created = await workspaces.add(name="Research")

    renamed = await workspaces.rename(created.id, "R&D")

    assert renamed.name == "R&D"
    assert renamed.id == created.id
    assert await workspaces.get(created.id) == renamed


async def test_delete_workspace_cascades_to_memberships(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada = await make_user(session, "Ada")
    workspace = await workspaces.add(name="Research")
    await memberships.add(workspace.id, ada.id, OWNER)

    await workspaces.delete(workspace.id)

    assert await workspaces.get(workspace.id) is None
    assert await memberships.get(workspace.id, ada.id) is None


async def test_list_for_user_returns_only_their_workspaces_with_their_role(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada, grace = await make_user(session, "Ada"), await make_user(session, "Grace")
    a = await workspaces.add(name="A")
    b = await workspaces.add(name="B")
    c = await workspaces.add(name="C")
    await memberships.add(a.id, ada.id, OWNER)
    await memberships.add(b.id, ada.id, MEMBER)
    await memberships.add(b.id, grace.id, OWNER)
    await memberships.add(c.id, grace.id, OWNER)

    listed = await workspaces.list_for_user(ada.id)

    assert [(w.workspace, w.role) for w in listed] == [(a, OWNER), (b, MEMBER)]


# --- Memberships ---


async def test_add_and_get_membership(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada = await make_user(session, "Ada")
    workspace = await workspaces.add(name="Research")

    added = await memberships.add(workspace.id, ada.id, ADMIN)

    assert (added.workspace_id, added.user_id, added.role) == (workspace.id, ada.id, ADMIN)
    assert await memberships.get(workspace.id, ada.id) == added


async def test_role_is_stored_as_the_enum_value(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada = await make_user(session, "Ada")
    workspace = await workspaces.add(name="Research")
    await memberships.add(workspace.id, ada.id, ADMIN)

    raw = await session.scalar(
        text("SELECT role::text FROM memberships WHERE workspace_id = :w"), {"w": workspace.id}
    )

    assert raw == "admin"


async def test_get_membership_is_scoped_to_the_workspace(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada = await make_user(session, "Ada")
    a = await workspaces.add(name="A")
    b = await workspaces.add(name="B")
    await memberships.add(a.id, ada.id, OWNER)

    assert await memberships.get(b.id, ada.id) is None
    assert await memberships.get_member(b.id, ada.id) is None


async def test_duplicate_membership_is_a_conflict_and_session_stays_usable(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada, grace = await make_user(session, "Ada"), await make_user(session, "Grace")
    workspace = await workspaces.add(name="Research")
    await memberships.add(workspace.id, ada.id, OWNER)

    with pytest.raises(ConflictError) as exc_info:
        await memberships.add(workspace.id, ada.id, MEMBER)
    assert exc_info.value.code == "already_member"

    assert (await memberships.add(workspace.id, grace.id, MEMBER)).user_id == grace.id


async def test_list_members_joins_user_fields_and_stays_in_the_workspace(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada, grace = await make_user(session, "Ada"), await make_user(session, "Grace")
    outsider = await make_user(session, "Outsider")
    workspace = await workspaces.add(name="Research")
    other = await workspaces.add(name="Other")
    await memberships.add(workspace.id, ada.id, OWNER)
    await memberships.add(workspace.id, grace.id, MEMBER)
    await memberships.add(other.id, outsider.id, OWNER)

    members = await memberships.list_members(workspace.id)

    assert [(m.user_id, m.email, m.name, m.role) for m in members] == [
        (ada.id, "ada@example.com", "Ada", OWNER),
        (grace.id, "grace@example.com", "Grace", MEMBER),
    ]
    assert await memberships.get_member(workspace.id, grace.id) == members[1]


async def test_set_role_and_delete_membership(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada = await make_user(session, "Ada")
    workspace = await workspaces.add(name="Research")
    await memberships.add(workspace.id, ada.id, MEMBER)

    updated = await memberships.set_role(workspace.id, ada.id, ADMIN)
    assert updated.role is ADMIN
    assert (await memberships.get(workspace.id, ada.id)) == updated

    await memberships.delete(workspace.id, ada.id)
    assert await memberships.get(workspace.id, ada.id) is None


async def test_lock_owner_count_counts_only_owners_of_that_workspace(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada, grace = await make_user(session, "Ada"), await make_user(session, "Grace")
    workspace = await workspaces.add(name="Research")
    other = await workspaces.add(name="Other")
    await memberships.add(workspace.id, ada.id, OWNER)
    await memberships.add(workspace.id, grace.id, ADMIN)
    await memberships.add(other.id, grace.id, OWNER)

    assert await memberships.lock_owner_count(workspace.id) == 1
    await memberships.set_role(workspace.id, grace.id, OWNER)
    assert await memberships.lock_owner_count(workspace.id) == 2


async def test_deleting_a_user_removes_their_memberships(
    session: AsyncSession, workspaces: WorkspaceRepository, memberships: MembershipRepository
) -> None:
    ada = await make_user(session, "Ada")
    workspace = await workspaces.add(name="Research")
    await memberships.add(workspace.id, ada.id, OWNER)

    await session.execute(text("DELETE FROM users WHERE id = :id"), {"id": ada.id})

    assert await memberships.get(workspace.id, ada.id) is None

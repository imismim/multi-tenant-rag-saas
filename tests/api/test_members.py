import uuid

import pytest
from httpx import AsyncClient, Response

from app.domain.entities import WorkspaceRole
from tests.api.conftest import AddMember, Caller, MakeUser
from tests.api.helpers import assert_error

pytestmark = pytest.mark.db

OWNER, ADMIN, MEMBER = WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.MEMBER


@pytest.fixture
async def team(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember
) -> dict[str, Caller | str]:
    """One workspace with an owner, an admin and a member, plus a registered outsider."""
    owner = await make_user("Owner")
    response = await client.post("/workspaces", json={"name": "Team"}, headers=owner.headers)
    workspace_id = response.json()["id"]
    admin, member = await make_user("Admin"), await make_user("Member")
    await add_member(uuid.UUID(workspace_id), admin, ADMIN)
    await add_member(uuid.UUID(workspace_id), member, MEMBER)
    return {
        "id": workspace_id,
        "owner": owner,
        "admin": admin,
        "member": member,
        "outsider": await make_user("Outsider"),
    }


def caller(team: dict[str, Caller | str], name: str) -> Caller:
    value = team[name]
    assert isinstance(value, Caller)
    return value


def members_url(team: dict[str, Caller | str], user: Caller | None = None) -> str:
    base = f"/workspaces/{team['id']}/members"
    return f"{base}/{user.id}" if user else base


async def roles(client: AsyncClient, team: dict[str, Caller | str]) -> dict[str, str]:
    response = await client.get(members_url(team), headers=caller(team, "owner").headers)
    return {m["email"]: m["role"] for m in response.json()}


async def add(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, email: str, role: str
) -> Response:
    return await client.post(
        members_url(team), json={"email": email, "role": role}, headers=caller(team, actor).headers
    )


async def change(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, target: str, role: str
) -> Response:
    return await client.patch(
        members_url(team, caller(team, target)),
        json={"role": role},
        headers=caller(team, actor).headers,
    )


async def remove(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, target: str
) -> Response:
    return await client.delete(
        members_url(team, caller(team, target)), headers=caller(team, actor).headers
    )


# --- List ---


@pytest.mark.parametrize("actor", ["owner", "admin", "member"])
async def test_any_member_can_list_members(
    client: AsyncClient, team: dict[str, Caller | str], actor: str
) -> None:
    response = await client.get(members_url(team), headers=caller(team, actor).headers)

    assert response.status_code == 200
    body = response.json()
    assert all(set(m) == {"user_id", "email", "name", "role", "created_at"} for m in body)
    assert {(m["email"], m["name"], m["role"]) for m in body} == {
        ("owner@example.com", "Owner", "owner"),
        ("admin@example.com", "Admin", "admin"),
        ("member@example.com", "Member", "member"),
    }


# --- Add ---


@pytest.mark.parametrize(
    ("actor", "role"),
    [("owner", "owner"), ("owner", "admin"), ("admin", "admin"), ("admin", "member")],
)
async def test_allowed_additions(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, role: str
) -> None:
    response = await add(client, team, actor, "OUTSIDER@example.com", role)

    assert response.status_code == 201
    body = response.json()
    assert body["user_id"] == str(caller(team, "outsider").id)
    assert (body["email"], body["name"], body["role"]) == ("outsider@example.com", "Outsider", role)
    assert (await roles(client, team))["outsider@example.com"] == role


async def test_added_user_sees_the_workspace(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    await add(client, team, "admin", "outsider@example.com", "member")

    response = await client.get("/workspaces", headers=caller(team, "outsider").headers)

    assert [(w["id"], w["role"]) for w in response.json()] == [(team["id"], "member")]


async def test_admin_cannot_add_an_owner(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    response = await add(client, team, "admin", "outsider@example.com", "owner")

    assert_error(response, 403, "forbidden")
    assert "outsider@example.com" not in await roles(client, team)


async def test_member_cannot_add(client: AsyncClient, team: dict[str, Caller | str]) -> None:
    response = await add(client, team, "member", "outsider@example.com", "member")

    assert_error(response, 403, "forbidden")


async def test_adding_an_unknown_email_is_user_not_found(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    response = await add(client, team, "admin", "nobody@example.com", "member")

    assert_error(response, 404, "user_not_found")


async def test_adding_an_existing_member_is_a_conflict(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    response = await add(client, team, "owner", "member@example.com", "admin")

    assert_error(response, 409, "already_member")
    assert (await roles(client, team))["member@example.com"] == "member"


@pytest.mark.parametrize(
    "payload",
    [{"email": "outsider@example.com", "role": "superuser"}, {"email": "nope", "role": "member"}],
)
async def test_add_validates_input(
    client: AsyncClient, team: dict[str, Caller | str], payload: dict[str, str]
) -> None:
    response = await client.post(
        members_url(team), json=payload, headers=caller(team, "admin").headers
    )

    assert_error(response, 422, "validation_error")


# --- Change role ---


@pytest.mark.parametrize(
    ("actor", "target", "role"),
    [
        ("owner", "member", "owner"),
        ("owner", "admin", "member"),
        ("admin", "member", "admin"),
        ("admin", "admin", "member"),  # stepping down
    ],
)
async def test_allowed_role_changes(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, target: str, role: str
) -> None:
    response = await change(client, team, actor, target, role)

    assert response.status_code == 200
    assert response.json()["role"] == role
    assert (await roles(client, team))[f"{target}@example.com"] == role


@pytest.mark.parametrize(
    ("actor", "target", "role"),
    [
        ("admin", "member", "owner"),
        ("admin", "owner", "member"),
        ("member", "member", "admin"),
        ("member", "admin", "member"),
    ],
)
async def test_forbidden_role_changes(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, target: str, role: str
) -> None:
    before = await roles(client, team)

    response = await change(client, team, actor, target, role)

    assert_error(response, 403, "forbidden")
    assert await roles(client, team) == before


@pytest.mark.parametrize("role", ["admin", "member"])
async def test_last_owner_cannot_be_demoted(
    client: AsyncClient, team: dict[str, Caller | str], role: str
) -> None:
    response = await change(client, team, "owner", "owner", role)

    assert_error(response, 409, "last_owner")
    assert (await roles(client, team))["owner@example.com"] == "owner"


async def test_owner_can_step_down_once_another_owner_exists(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    assert (await change(client, team, "owner", "admin", "owner")).status_code == 200

    response = await change(client, team, "owner", "owner", "member")

    assert response.status_code == 200
    assert (await roles(client, team))["owner@example.com"] == "member"


async def test_changing_a_non_member_is_404(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    response = await change(client, team, "owner", "outsider", "member")

    assert_error(response, 404, "not_found")


# --- Remove ---


@pytest.mark.parametrize("actor", ["admin", "member"])
async def test_anyone_can_leave(
    client: AsyncClient, team: dict[str, Caller | str], actor: str
) -> None:
    response = await remove(client, team, actor, actor)

    assert response.status_code == 204
    assert f"{actor}@example.com" not in await roles(client, team)
    workspace = await client.get(f"/workspaces/{team['id']}", headers=caller(team, actor).headers)
    assert_error(workspace, 404, "not_found")


@pytest.mark.parametrize(("actor", "target"), [("owner", "admin"), ("admin", "member")])
async def test_allowed_removals(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, target: str
) -> None:
    response = await remove(client, team, actor, target)

    assert response.status_code == 204
    assert f"{target}@example.com" not in await roles(client, team)


@pytest.mark.parametrize(
    ("actor", "target"), [("admin", "owner"), ("member", "admin"), ("member", "owner")]
)
async def test_forbidden_removals(
    client: AsyncClient, team: dict[str, Caller | str], actor: str, target: str
) -> None:
    response = await remove(client, team, actor, target)

    assert_error(response, 403, "forbidden")
    assert f"{target}@example.com" in await roles(client, team)


async def test_last_owner_cannot_leave(client: AsyncClient, team: dict[str, Caller | str]) -> None:
    response = await remove(client, team, "owner", "owner")

    assert_error(response, 409, "last_owner")


async def test_owner_can_remove_another_owner_and_then_leave_is_blocked(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    await change(client, team, "owner", "admin", "owner")

    assert (await remove(client, team, "owner", "admin")).status_code == 204
    assert_error(await remove(client, team, "owner", "owner"), 409, "last_owner")


async def test_removing_a_non_member_is_404(
    client: AsyncClient, team: dict[str, Caller | str]
) -> None:
    response = await remove(client, team, "owner", "outsider")

    assert_error(response, 404, "not_found")

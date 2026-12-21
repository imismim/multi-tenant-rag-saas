import uuid

import pytest
from httpx import AsyncClient

from app.domain.entities import WorkspaceRole
from tests.api.conftest import AddMember, Caller, MakeUser
from tests.api.helpers import assert_error

pytestmark = pytest.mark.db

OWNER, ADMIN, MEMBER = WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.MEMBER


async def create_workspace(client: AsyncClient, caller: Caller, name: str = "Research") -> str:
    response = await client.post("/workspaces", json={"name": name}, headers=caller.headers)
    assert response.status_code == 201, response.text
    workspace_id: str = response.json()["id"]
    return workspace_id


async def caller_with_role(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember, role: WorkspaceRole
) -> tuple[str, Caller]:
    """A workspace (owned by someone else unless role is owner) and a caller with `role`."""
    owner = await make_user("Owner")
    workspace_id = await create_workspace(client, owner)
    if role is OWNER:
        return workspace_id, owner
    caller = await make_user(f"Caller-{role}")
    await add_member(uuid.UUID(workspace_id), caller, role)
    return workspace_id, caller


# --- Create ---


async def test_create_workspace_makes_the_creator_owner(
    client: AsyncClient, make_user: MakeUser
) -> None:
    ada = await make_user("Ada")

    response = await client.post("/workspaces", json={"name": "  Research "}, headers=ada.headers)

    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"id", "name", "created_at", "role"}
    assert body["name"] == "Research"
    assert body["role"] == "owner"


@pytest.mark.parametrize("name", ["", "   ", "n" * 101])
async def test_create_workspace_rejects_invalid_names(
    client: AsyncClient, make_user: MakeUser, name: str
) -> None:
    ada = await make_user("Ada")

    response = await client.post("/workspaces", json={"name": name}, headers=ada.headers)

    assert_error(response, 422, "validation_error")


async def test_workspace_routes_require_a_token(client: AsyncClient) -> None:
    some_id = uuid.uuid4()
    for method, path in [
        ("POST", "/workspaces"),
        ("GET", "/workspaces"),
        ("GET", f"/workspaces/{some_id}"),
        ("PATCH", f"/workspaces/{some_id}"),
        ("DELETE", f"/workspaces/{some_id}"),
    ]:
        response = await client.request(method, path, json={"name": "x"})
        assert_error(response, 401, "invalid_token")


# --- List and get ---


async def test_list_returns_the_callers_workspaces_with_their_role(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember
) -> None:
    ada, grace = await make_user("Ada"), await make_user("Grace")
    alpha = await create_workspace(client, ada, "Alpha")
    beta = await create_workspace(client, grace, "Beta")
    await add_member(uuid.UUID(beta), ada, MEMBER)
    await create_workspace(client, grace, "Gamma")

    response = await client.get("/workspaces", headers=ada.headers)

    assert response.status_code == 200
    assert [(w["id"], w["name"], w["role"]) for w in response.json()] == [
        (alpha, "Alpha", "owner"),
        (beta, "Beta", "member"),
    ]


async def test_list_is_empty_for_a_new_user(client: AsyncClient, make_user: MakeUser) -> None:
    ada = await make_user("Ada")

    response = await client.get("/workspaces", headers=ada.headers)

    assert response.json() == []


@pytest.mark.parametrize("role", [OWNER, ADMIN, MEMBER])
async def test_any_member_can_get_the_workspace(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember, role: WorkspaceRole
) -> None:
    workspace_id, caller = await caller_with_role(client, make_user, add_member, role)

    response = await client.get(f"/workspaces/{workspace_id}", headers=caller.headers)

    assert response.status_code == 200
    assert response.json()["id"] == workspace_id
    assert response.json()["role"] == role.value


async def test_unknown_workspace_is_404(client: AsyncClient, make_user: MakeUser) -> None:
    ada = await make_user("Ada")

    response = await client.get(f"/workspaces/{uuid.uuid4()}", headers=ada.headers)

    assert_error(response, 404, "not_found")


async def test_malformed_workspace_id_is_422(client: AsyncClient, make_user: MakeUser) -> None:
    ada = await make_user("Ada")

    response = await client.get("/workspaces/not-a-uuid", headers=ada.headers)

    assert_error(response, 422, "validation_error")


# --- Rename ---


async def test_owner_can_rename(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember
) -> None:
    workspace_id, owner = await caller_with_role(client, make_user, add_member, OWNER)

    response = await client.patch(
        f"/workspaces/{workspace_id}", json={"name": "R&D"}, headers=owner.headers
    )

    assert response.status_code == 200
    assert response.json()["name"] == "R&D"
    assert response.json()["role"] == "owner"


@pytest.mark.parametrize("role", [ADMIN, MEMBER])
async def test_non_owners_cannot_rename(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember, role: WorkspaceRole
) -> None:
    workspace_id, caller = await caller_with_role(client, make_user, add_member, role)

    response = await client.patch(
        f"/workspaces/{workspace_id}", json={"name": "R&D"}, headers=caller.headers
    )

    assert_error(response, 403, "forbidden")


async def test_rename_validates_the_name(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember
) -> None:
    workspace_id, owner = await caller_with_role(client, make_user, add_member, OWNER)

    response = await client.patch(
        f"/workspaces/{workspace_id}", json={"name": " "}, headers=owner.headers
    )

    assert_error(response, 422, "validation_error")


# --- Delete ---


async def test_owner_can_delete(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember
) -> None:
    workspace_id, owner = await caller_with_role(client, make_user, add_member, OWNER)

    response = await client.delete(f"/workspaces/{workspace_id}", headers=owner.headers)

    assert response.status_code == 204
    assert_error(
        await client.get(f"/workspaces/{workspace_id}", headers=owner.headers), 404, "not_found"
    )
    assert (await client.get("/workspaces", headers=owner.headers)).json() == []


@pytest.mark.parametrize("role", [ADMIN, MEMBER])
async def test_non_owners_cannot_delete(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember, role: WorkspaceRole
) -> None:
    workspace_id, caller = await caller_with_role(client, make_user, add_member, role)

    response = await client.delete(f"/workspaces/{workspace_id}", headers=caller.headers)

    assert_error(response, 403, "forbidden")
    assert (
        await client.get(f"/workspaces/{workspace_id}", headers=caller.headers)
    ).status_code == 200

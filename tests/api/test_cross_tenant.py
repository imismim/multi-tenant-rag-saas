"""A user of workspace A gets 404 for anything in workspace B, and B is left untouched."""

import pytest
from httpx import AsyncClient

from tests.api.conftest import Caller, MakeUser
from tests.api.helpers import assert_error

pytestmark = pytest.mark.db


@pytest.fixture
async def tenants(client: AsyncClient, make_user: MakeUser) -> tuple[Caller, Caller, str, str]:
    """Alice owns workspace A, Bob owns workspace B."""
    alice, bob = await make_user("Alice"), await make_user("Bob")
    a = await client.post("/workspaces", json={"name": "A"}, headers=alice.headers)
    b = await client.post("/workspaces", json={"name": "B"}, headers=bob.headers)
    return alice, bob, a.json()["id"], b.json()["id"]


async def test_list_never_shows_other_tenants(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, a, _ = tenants

    response = await client.get("/workspaces", headers=alice.headers)

    assert [w["id"] for w in response.json()] == [a]


async def test_get_other_workspace_is_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, _, b = tenants

    assert_error(await client.get(f"/workspaces/{b}", headers=alice.headers), 404, "not_found")


async def test_rename_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.patch(f"/workspaces/{b}", json={"name": "Pwned"}, headers=alice.headers)

    assert_error(response, 404, "not_found")
    assert (await client.get(f"/workspaces/{b}", headers=bob.headers)).json()["name"] == "B"


async def test_rename_other_workspace_with_invalid_body_is_still_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, _, b = tenants

    response = await client.patch(f"/workspaces/{b}", json={"name": ""}, headers=alice.headers)

    assert_error(response, 404, "not_found")


async def test_delete_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.delete(f"/workspaces/{b}", headers=alice.headers)

    assert_error(response, 404, "not_found")
    assert (await client.get(f"/workspaces/{b}", headers=bob.headers)).status_code == 200

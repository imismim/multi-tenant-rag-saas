import hashlib
import uuid

import pytest

from app.domain.errors import AuthenticationError
from app.services.refresh_tokens import RefreshTokenService
from tests.fakes import FakeRefreshTokenStore


@pytest.fixture
def store() -> FakeRefreshTokenStore:
    return FakeRefreshTokenStore()


@pytest.fixture
def service(store: FakeRefreshTokenStore) -> RefreshTokenService:
    return RefreshTokenService(store)


def sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def assert_rejected(service: RefreshTokenService, token: str) -> None:
    with pytest.raises(AuthenticationError) as exc_info:
        await service.rotate(token)
    assert exc_info.value.code == "invalid_token"


async def test_issue_stores_only_the_hash(
    service: RefreshTokenService, store: FakeRefreshTokenStore
) -> None:
    user_id = uuid.uuid4()

    token = await service.issue(user_id)

    assert len(token) >= 43  # secrets.token_urlsafe(32)
    assert token not in store.active
    assert store.active[sha256(token)].user_id == user_id


async def test_each_issue_starts_a_new_family(
    service: RefreshTokenService, store: FakeRefreshTokenStore
) -> None:
    user_id = uuid.uuid4()

    first = await service.issue(user_id)
    second = await service.issue(user_id)

    assert store.active[sha256(first)].family_id != store.active[sha256(second)].family_id


async def test_rotate_returns_the_user_and_a_new_token_in_the_same_family(
    service: RefreshTokenService, store: FakeRefreshTokenStore
) -> None:
    user_id = uuid.uuid4()
    token = await service.issue(user_id)
    family_id = store.active[sha256(token)].family_id

    rotated = await service.rotate(token)

    assert rotated.user_id == user_id
    assert rotated.token != token
    assert store.active[sha256(rotated.token)].family_id == family_id


async def test_rotated_token_can_be_rotated_again(service: RefreshTokenService) -> None:
    first = await service.rotate(await service.issue(uuid.uuid4()))

    second = await service.rotate(first.token)

    assert second.user_id == first.user_id


async def test_unknown_token_is_rejected(service: RefreshTokenService) -> None:
    await assert_rejected(service, "never-issued")


async def test_reusing_a_rotated_token_revokes_the_whole_family(
    service: RefreshTokenService,
) -> None:
    stolen = await service.issue(uuid.uuid4())
    latest = (await service.rotate(stolen)).token

    await assert_rejected(service, stolen)

    # The legitimate holder's newest token died with the family.
    await assert_rejected(service, latest)


async def test_reuse_does_not_revoke_other_families_of_the_same_user(
    service: RefreshTokenService,
) -> None:
    user_id = uuid.uuid4()
    other_device = await service.issue(user_id)
    stolen = await service.issue(user_id)
    await service.rotate(stolen)

    await assert_rejected(service, stolen)

    assert (await service.rotate(other_device)).user_id == user_id


async def test_revoke_invalidates_the_token_and_its_family(service: RefreshTokenService) -> None:
    first = await service.issue(uuid.uuid4())
    latest = (await service.rotate(first)).token

    await service.revoke(latest)

    await assert_rejected(service, latest)


async def test_revoke_with_an_already_rotated_token_revokes_the_family(
    service: RefreshTokenService,
) -> None:
    first = await service.issue(uuid.uuid4())
    latest = (await service.rotate(first)).token

    await service.revoke(first)

    await assert_rejected(service, latest)


async def test_revoke_with_an_unknown_token_is_silent(service: RefreshTokenService) -> None:
    await service.revoke("never-issued")  # no exception: logout is not a token oracle


async def test_revoke_leaves_other_families_alone(service: RefreshTokenService) -> None:
    user_id = uuid.uuid4()
    kept = await service.issue(user_id)

    await service.revoke(await service.issue(user_id))

    assert (await service.rotate(kept)).user_id == user_id

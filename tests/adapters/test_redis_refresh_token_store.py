import hashlib
import secrets
import uuid
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
from redis.asyncio import Redis

from app.adapters.redis_refresh_token_store import RedisRefreshTokenStore
from app.core.config import Settings
from app.domain.entities import RefreshTokenRecord

pytestmark = pytest.mark.db

TTL = timedelta(minutes=5)


@pytest.fixture
async def redis(docker_settings: Settings) -> AsyncIterator[Redis]:
    client = Redis.from_url(docker_settings.redis_url, decode_responses=True)
    yield client
    await client.aclose()


def random_hash() -> str:
    return hashlib.sha256(secrets.token_bytes(32)).hexdigest()


async def test_refresh_token_lifecycle_against_real_redis(redis: Redis) -> None:
    store = RedisRefreshTokenStore(redis, ttl=TTL)
    record = RefreshTokenRecord(user_id=uuid.uuid4(), family_id=uuid.uuid4())
    first, second = random_hash(), random_hash()
    keys = [
        f"refresh:{first}",
        f"refresh:{second}",
        f"refresh_used:{first}",
        f"refresh_family:{record.family_id}",
    ]
    try:
        await store.add(first, record)
        assert await store.get(first) == record
        assert 0 < await redis.ttl(f"refresh:{first}") <= TTL.total_seconds()
        assert 0 < await redis.ttl(f"refresh_family:{record.family_id}") <= TTL.total_seconds()

        # Consume is one-shot and leaves a "used" marker pointing at the family.
        assert await store.consume(first) == record
        assert await store.consume(first) is None
        assert await store.get(first) is None
        assert await store.get_used_family(first) == record.family_id
        assert 0 < await redis.ttl(f"refresh_used:{first}") <= TTL.total_seconds()

        # Revoking the family removes its active tokens; the used marker stays.
        await store.add(second, record)
        await store.revoke_family(record.family_id)
        assert await store.get(second) is None
        assert await store.consume(second) is None
        assert await store.get_used_family(first) == record.family_id

        assert await store.get(random_hash()) is None
        assert await store.get_used_family(random_hash()) is None
    finally:
        await redis.delete(*keys)

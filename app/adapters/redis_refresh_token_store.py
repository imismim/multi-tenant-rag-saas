"""Refresh token state in Redis.

Keys (all expire after the refresh TTL):
- `refresh:<hash>`          -> JSON `{user_id, family_id}` of an active token
- `refresh_family:<family>` -> set of every hash issued in the family
- `refresh_used:<hash>`     -> family id of a token that was already rotated
"""

import json
import uuid
from datetime import timedelta

from redis.asyncio import Redis

from app.domain.entities import RefreshTokenRecord

# GET + DEL + SET in one step, so two concurrent rotations cannot both succeed.
_CONSUME_LUA = """
local raw = redis.call('GET', KEYS[1])
if not raw then
  return false
end
redis.call('DEL', KEYS[1])
redis.call('SET', KEYS[2], cjson.decode(raw)['family_id'], 'EX', ARGV[1])
return raw
"""


def _active_key(token_hash: str) -> str:
    return f"refresh:{token_hash}"


def _used_key(token_hash: str) -> str:
    return f"refresh_used:{token_hash}"


def _family_key(family_id: uuid.UUID) -> str:
    return f"refresh_family:{family_id}"


def _encode(record: RefreshTokenRecord) -> str:
    return json.dumps({"user_id": str(record.user_id), "family_id": str(record.family_id)})


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _decode(raw: bytes | str) -> RefreshTokenRecord:
    data = json.loads(raw)
    return RefreshTokenRecord(
        user_id=uuid.UUID(data["user_id"]), family_id=uuid.UUID(data["family_id"])
    )


class RedisRefreshTokenStore:
    """Implements `RefreshTokenStore` (see `app/domain/ports.py`)."""

    def __init__(self, redis: Redis, *, ttl: timedelta) -> None:
        self._redis = redis
        self._ttl_seconds = int(ttl.total_seconds())
        self._consume_script = redis.register_script(_CONSUME_LUA)

    async def add(self, token_hash: str, record: RefreshTokenRecord) -> None:
        family_key = _family_key(record.family_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(_active_key(token_hash), _encode(record), ex=self._ttl_seconds)
            pipe.sadd(family_key, token_hash)
            pipe.expire(family_key, self._ttl_seconds)
            await pipe.execute()

    async def get(self, token_hash: str) -> RefreshTokenRecord | None:
        raw = await self._redis.get(_active_key(token_hash))
        return _decode(raw) if raw is not None else None

    async def consume(self, token_hash: str) -> RefreshTokenRecord | None:
        raw = await self._consume_script(
            keys=[_active_key(token_hash), _used_key(token_hash)], args=[self._ttl_seconds]
        )
        return _decode(raw) if raw is not None else None

    async def get_used_family(self, token_hash: str) -> uuid.UUID | None:
        raw = await self._redis.get(_used_key(token_hash))
        return uuid.UUID(_text(raw)) if raw is not None else None

    async def revoke_family(self, family_id: uuid.UUID) -> None:
        family_key = _family_key(family_id)
        hashes = await self._redis.smembers(family_key)
        await self._redis.delete(family_key, *(_active_key(_text(h)) for h in hashes))

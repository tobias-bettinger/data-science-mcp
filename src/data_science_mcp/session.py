"""Session lifecycle management with Redis key scoping and TTL."""

import uuid

import redis.asyncio as redis

DEFAULT_TTL_SECONDS = 7200  # 2 hours


class SessionManager:
    def __init__(self, redis_client: redis.Redis, ttl: int = DEFAULT_TTL_SECONDS):
        self._redis = redis_client
        self._ttl = ttl

    def create_session(self) -> str:
        return str(uuid.uuid4())

    def _key(self, session_id: str, namespace: str, name: str) -> str:
        return f"session:{session_id}:{namespace}:{name}"

    def _pattern(self, session_id: str, namespace: str) -> str:
        return f"session:{session_id}:{namespace}:*"

    async def set(
        self, session_id: str, namespace: str, name: str, data: bytes
    ) -> None:
        key = self._key(session_id, namespace, name)
        await self._redis.set(key, data, ex=self._ttl)

    async def get(
        self, session_id: str, namespace: str, name: str
    ) -> bytes | None:
        key = self._key(session_id, namespace, name)
        data = await self._redis.get(key)
        if data is not None:
            await self._redis.expire(key, self._ttl)
        return data

    async def delete(self, session_id: str, namespace: str, name: str) -> bool:
        key = self._key(session_id, namespace, name)
        return await self._redis.delete(key) > 0

    async def list_keys(self, session_id: str, namespace: str) -> list[str]:
        pattern = self._pattern(session_id, namespace)
        prefix = f"session:{session_id}:{namespace}:"
        keys = []
        async for key in self._redis.scan_iter(match=pattern):
            name = key.decode().removeprefix(prefix)
            keys.append(name)
        return keys

    async def refresh(self, session_id: str) -> int:
        """Refresh TTL on all keys in a session. Returns count of refreshed keys."""
        pattern = f"session:{session_id}:*"
        count = 0
        async for key in self._redis.scan_iter(match=pattern):
            await self._redis.expire(key, self._ttl)
            count += 1
        return count

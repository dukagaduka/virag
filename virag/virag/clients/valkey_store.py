from __future__ import annotations

import logging
from typing import Any, Iterable, TypeAlias

import orjson
import redis.asyncio as redis
from redis.exceptions import AuthenticationError as RedisAuthenticationError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from virag.errors import not_ready
from virag.settings import ValkeySettings
from virag.utils import unavailable_as_503


log = logging.getLogger(__name__)


JsonValue: TypeAlias = dict[str, Any] | list[Any] | str | int | float | bool | None


class ValkeyStore:
    """Async API to Valkey: plain and JSON values, and values that are set, kept and
    deleted on a condition and run out by themselves, every key under one prefix. It
    knows nothing of what the keys mean — that is the Coordinator's."""

    # SET … IFEQ arrived in Valkey 8.1, DELIFEQ in 9.0: compare-and-set / -delete
    # without Lua.
    MIN_VERSION = (9, 0)

    # Defined first: it decorates methods below while the class body is still executing
    _unavailable_as_503 = staticmethod(unavailable_as_503("Valkey", RedisConnectionError, RedisTimeoutError))


    def __init__(
        self,
        url: str,
        prefix: str,
        *,
        timeout: float,
        max_connections: int,
    ) -> None:

        self.prefix = prefix

        self.pool = redis.ConnectionPool.from_url(
            url,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
            health_check_interval=30,
            max_connections=max_connections,
            decode_responses=True,
        )
        self.redis = redis.Redis(connection_pool=self.pool)


    @classmethod
    def from_settings(cls, vs: ValkeySettings) -> ValkeyStore:
        return cls(
            url=vs.url,
            prefix=vs.prefix,
            timeout=vs.timeout_sec,
            max_connections=vs.max_connections,
        )


    def _key(self, name: str) -> str:
        """The fully qualified key of `name`."""
        return f"{self.prefix}:{name}"


    @_unavailable_as_503
    async def ping(self) -> None:
        """Valkey answers: asked by the readiness probe."""
        await self.redis.ping()


    @_unavailable_as_503
    async def check_connection(self) -> None:
        """Reachable, the password in VALKEY_URL accepted, and new enough for the
        conditional commands."""
        try:
            await self.redis.ping()

        except RedisAuthenticationError as e:
            raise not_ready(
                "Valkey rejects the password in VALKEY_URL: set the requirepass of its valkey.conf",
                error=repr(e),
            ) from e

        version = (await self.redis.info("server")).get("valkey_version")
        parsed = tuple(int(part) for part in str(version).split(".")[:2]) if version else None

        if parsed is None or parsed < self.MIN_VERSION:
            raise not_ready(
                f"Valkey {version or '(not Valkey)'} is too old: virag needs "
                f"{'.'.join(map(str, self.MIN_VERSION))}+ (SET IFEQ, DELIFEQ)",
            )

        log.info("valkey: version=%s prefix=%s", version, self.prefix)


    # ------------------------------------------------------------------ #
    # values
    # ------------------------------------------------------------------ #
    @_unavailable_as_503
    async def get(self, name: str) -> str | None:
        return await self.redis.get(self._key(name))


    @_unavailable_as_503
    async def get_json(self, name: str) -> JsonValue:
        raw = await self.redis.get(self._key(name))

        return None if raw is None else orjson.loads(raw)


    @_unavailable_as_503
    async def set_json(self, name: str, value: JsonValue) -> None:
        await self.redis.set(self._key(name), orjson.dumps(value))


    @_unavailable_as_503
    async def set_nx_each(self, names: Iterable[str], value: str, ttl_sec: float) -> list[bool]:
        """Set each of `names` that does not exist yet, to expire in `ttl_sec`. Which were
        set, in one round trip."""
        return await self._each(("SET", self._key(name), value, "NX", "PX", self._ms(ttl_sec)) for name in names)


    @_unavailable_as_503
    async def set_ifeq_each(self, names: Iterable[str], value: str, expected: str, ttl_sec: float) -> list[bool]:
        """Set each of `names` that holds `expected` now, to expire in `ttl_sec` from now.
        Which were set, in one round trip."""
        # Sent as is: redis-py flags its own `ifeq` argument experimental (Redis' variant).
        return await self._each(
            ("SET", self._key(name), value, "IFEQ", expected, "PX", self._ms(ttl_sec)) for name in names
        )


    @_unavailable_as_503
    async def delete_ifeq_each(self, names: Iterable[str], expected: str) -> list[bool]:
        """Delete each of `names` that holds `expected` now. Which were deleted, in one
        round trip."""
        return await self._each(("DELIFEQ", self._key(name), expected) for name in names)


    @_unavailable_as_503
    async def get_each(self, names: Iterable[str]) -> list[str | None]:
        """The value of each of `names` (None where there is none), in one round trip."""
        names = list(names)
        if not names:
            return []

        return await self.redis.mget([self._key(name) for name in names])


    @_unavailable_as_503
    async def names(self, pattern: str) -> list[str]:
        """Every name matching the glob `pattern`. A scan of the whole keyspace: for the
        few keys virag keeps, never on a request's path."""
        prefix = self._key("")

        return [key.removeprefix(prefix) async for key in self.redis.scan_iter(match=self._key(pattern), count=1000)]


    async def close(self) -> None:
        await self.redis.aclose()


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    async def _each(self, commands: Iterable[tuple]) -> list[bool]:
        """Send `commands` in one round trip; whether each of them did what it says."""
        commands = list(commands)
        if not commands:
            return []

        pipe = self.redis.pipeline(transaction=False)
        for command in commands:
            pipe.execute_command(*command)

        return [bool(done) for done in await pipe.execute()]


    @staticmethod
    def _ms(seconds: float) -> int:
        return max(1, int(seconds * 1000))

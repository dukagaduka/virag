"""ValkeyStore against a real Valkey (VALKEY_TEST_URL, e.g. redis://localhost:6379/15):
the conditional commands the Coordinator's rules rest on, and the 503 when unreachable.
Skipped without it."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from virag.clients.valkey_store import ValkeyStore
from virag.errors import ApiError


URL = os.environ.get("VALKEY_TEST_URL")

needs_valkey = pytest.mark.skipif(not URL, reason="VALKEY_TEST_URL is not set")


def _run(check):
    """Run `check(store)` against a fresh key prefix, cleaned up afterwards."""
    async def go():
        store = ValkeyStore(URL, f"virag-test-{uuid.uuid4().hex}", timeout=2, max_connections=4)

        try:
            await store.check_connection()
            return await check(store)

        finally:
            keys = [key async for key in store.redis.scan_iter(match=f"{store.prefix}:*")]
            if keys:
                await store.redis.delete(*keys)
            await store.close()

    return asyncio.run(go())


@needs_valkey
def test_a_name_is_set_only_while_free_and_kept_only_by_its_holder():
    async def check(store):
        return (
            await store.set_nx_each(["a", "b"], "mine", 30),
            await store.set_nx_each(["b", "c"], "theirs", 30),          # b is taken
            await store.set_ifeq_each(["a", "b", "c", "missing"], "mine", "mine", 30),
            await store.get_each(["a", "b", "c", "missing"]),
            await store.set_nx_each([], "mine", 30),
        )

    assert _run(check) == (
        [True, True],
        [False, True],
        [True, True, False, False],                                     # another's is not kept, nor made
        ["mine", "mine", "theirs", None],
        [],
    )


@needs_valkey
def test_delete_ifeq_spares_another_holder():
    async def check(store):
        await store.set_nx_each(["mine", "theirs"], "me", 30)
        await store.set_ifeq_each(["theirs"], "them", "me", 30)

        return await store.delete_ifeq_each(["mine", "theirs", "missing"], "me"), await store.get_each(["mine", "theirs"])

    assert _run(check) == ([True, False, False], [None, "them"])


@needs_valkey
def test_what_is_kept_lives_on_and_what_ran_out_never_comes_back():
    async def check(store):
        await store.set_nx_each(["kept", "gone"], "me", 0.05)
        kept = await store.set_ifeq_each(["kept"], "me", "me", 30)
        await asyncio.sleep(0.1)                                        # the 0.05 s ttl has passed

        return kept, await store.set_ifeq_each(["kept", "gone"], "me", "me", 30), await store.get_each(["kept", "gone"])

    assert _run(check) == ([True], [True, False], ["me", None])


@needs_valkey
def test_json_round_trip():
    async def check(store):
        await store.set_json("status", {"state": "running", "n": 1})

        return await store.get_json("status"), await store.get_json("missing")

    assert _run(check) == ({"state": "running", "n": 1}, None)


@needs_valkey
def test_names_are_listed_by_pattern_and_read_in_one_trip():
    async def check(store):
        await store.set_nx_each(["enroll:a", "revision:on"], "t1", 30)
        await store.set_nx_each(["enroll:b"], "t2", 30)

        names = sorted(await store.names("enroll:*"))

        return names, await store.get_each([*names, "enroll:missing"]), await store.names("nothing:*")

    assert _run(check) == (["enroll:a", "enroll:b"], ["t1", "t2", None], [])


def test_unreachable_valkey_is_503():
    async def go():
        store = ValkeyStore("redis://127.0.0.1:1/0", "virag-test", timeout=0.2, max_connections=1)

        try:
            await store.get("k")

        finally:
            await store.close()

    with pytest.raises(ApiError) as exc:
        asyncio.run(go())

    assert exc.value.status_code == 503 and exc.value.code == "NOT_READY"

"""AsyncLRU: one render per missing key, whoever asks and whoever leaves."""

from __future__ import annotations

import asyncio

import pytest

from tiler.store.cache import AsyncLRU


class Renders:
    """A factory per key that counts its runs and ends when told to."""

    def __init__(self):
        self.runs: dict = {}
        self.gates: dict = {}
        self.cancelled: list = []

    def of(self, key, *, value=None, error: Exception | None = None):
        async def factory():
            run = self.runs[key] = self.runs.get(key, 0) + 1
            gate = self.gates.setdefault(key, asyncio.Event())

            try:
                await gate.wait()

            except asyncio.CancelledError:
                self.cancelled.append(key)
                raise

            if error is not None:
                raise error

            return value if value is not None else f"{key}#{run}"

        return factory

    def finish(self, key) -> None:
        self.gates.setdefault(key, asyncio.Event()).set()


async def _settle() -> None:
    """Let what is ready to run, run."""
    for _ in range(5):
        await asyncio.sleep(0)


async def test_a_value_is_rendered_once_and_then_served_from_the_cache():
    cache, renders = AsyncLRU(4, "t-once"), Renders()
    renders.finish("a")

    assert await cache.get_or_create("a", renders.of("a")) == "a#1"
    assert await cache.get_or_create("a", renders.of("a")) == "a#1"
    assert renders.runs == {"a": 1}
    assert (cache.hits, cache.misses, cache.coalesced) == (1, 1, 0)


async def test_concurrent_callers_of_a_missing_key_share_one_render():
    cache, renders = AsyncLRU(4, "t-share"), Renders()

    callers = [asyncio.create_task(cache.get_or_create("a", renders.of("a"))) for _ in range(5)]
    await _settle()
    renders.finish("a")

    assert await asyncio.gather(*callers) == ["a#1"] * 5
    assert renders.runs == {"a": 1}
    assert (cache.misses, cache.coalesced) == (1, 4)


async def test_a_caller_that_leaves_does_not_take_the_render_from_the_others():
    """The first caller started the render; cancelled, it used to cancel everyone's."""
    cache, renders = AsyncLRU(4, "t-leave"), Renders()

    first = asyncio.create_task(cache.get_or_create("a", renders.of("a")))
    await _settle()
    others = [asyncio.create_task(cache.get_or_create("a", renders.of("a"))) for _ in range(3)]
    await _settle()

    first.cancel()
    await _settle()
    renders.finish("a")

    assert await asyncio.gather(*others) == ["a#1"] * 3
    assert first.cancelled() and renders.cancelled == [] and renders.runs == {"a": 1}
    assert await cache.get_or_create("a", renders.of("a")) == "a#1"     # and the value was kept


async def test_a_render_nobody_waits_for_any_more_is_stopped():
    cache, renders = AsyncLRU(4, "t-stop"), Renders()

    callers = [asyncio.create_task(cache.get_or_create("a", renders.of("a"))) for _ in range(2)]
    await _settle()

    callers[0].cancel()
    await _settle()
    assert renders.cancelled == []                                      # one of them still wants it

    callers[1].cancel()
    await _settle()
    assert renders.cancelled == ["a"]                                   # nobody does: the work is stopped

    # Whoever comes next does not ride the stopped render: it starts its own.
    renders.finish("a")
    assert await cache.get_or_create("a", renders.of("a")) == "a#2"
    assert cache.stats()["size"] == 1


async def test_a_failed_render_fails_every_caller_once_and_is_not_kept():
    """Each waiter used to run the render again on its own: N callers, N failures one
    after another."""
    cache, renders = AsyncLRU(4, "t-fail"), Renders()
    broken = ValueError("cannot decode")

    callers = [asyncio.create_task(cache.get_or_create("a", renders.of("a", error=broken))) for _ in range(4)]
    await _settle()
    renders.finish("a")

    outcomes = await asyncio.gather(*callers, return_exceptions=True)

    assert outcomes == [broken] * 4                                     # the same failure for all of them
    assert renders.runs == {"a": 1}                                     # from one run

    with pytest.raises(ValueError):                                     # and the next caller tries again
        await cache.get_or_create("a", renders.of("a", error=broken))

    assert renders.runs == {"a": 2} and cache.stats()["size"] == 0


async def test_a_key_invalidated_while_it_renders_is_not_kept():
    """The render began from what the invalidation has since thrown away: its callers
    get its result, the cache does not, and whoever comes after renders anew."""
    cache, renders = AsyncLRU(4, "t-stale"), Renders()

    early = asyncio.create_task(cache.get_or_create(("doc", 0), renders.of(("doc", 0))))
    await _settle()

    await cache.invalidate(lambda key: key[0] == "doc")

    late = asyncio.create_task(cache.get_or_create(("doc", 0), renders.of(("doc", 0))))
    await _settle()
    renders.finish(("doc", 0))

    assert await early == "('doc', 0)#1"                                # what it had asked for
    assert await late == "('doc', 0)#2"                                 # a render of its own, from the new state
    assert await cache.get_or_create(("doc", 0), renders.of(("doc", 0))) == "('doc', 0)#2"   # which is the one kept


async def test_invalidate_drops_the_stored_keys_it_names_and_no_other():
    cache, renders = AsyncLRU(8, "t-inval"), Renders()

    for key in (("a", 0), ("a", 1), ("b", 0)):
        renders.finish(key)
        await cache.get_or_create(key, renders.of(key))

    await cache.invalidate(lambda key: key[0] == "a")

    assert cache.stats()["size"] == 1
    assert await cache.get_or_create(("b", 0), renders.of(("b", 0))) == "('b', 0)#1"
    assert await cache.get_or_create(("a", 0), renders.of(("a", 0))) == "('a', 0)#2"


async def test_more_keys_may_render_at_once_than_the_cache_keeps():
    """The capacity bounds what is kept. A render in flight is never thrown out to make
    room — it would only be rendered again."""
    cache, renders = AsyncLRU(2, "t-many"), Renders()
    keys = [f"k{n}" for n in range(9)]

    callers = [asyncio.create_task(cache.get_or_create(key, renders.of(key))) for key in keys for _ in range(2)]
    await _settle()

    for key in keys:
        renders.finish(key)

    values = await asyncio.gather(*callers)

    assert renders.runs == {key: 1 for key in keys}                     # every key once, two callers each
    assert values == [f"{key}#1" for key in keys for _ in range(2)]
    assert cache.stats()["size"] == 2                                   # and the two newest kept


async def test_the_least_recently_used_value_goes_first():
    cache, renders = AsyncLRU(2, "t-lru"), Renders()

    for key in "abc":
        renders.finish(key)

    await cache.get_or_create("a", renders.of("a"))
    await cache.get_or_create("b", renders.of("b"))
    await cache.get_or_create("a", renders.of("a"))                     # a is the fresher now
    await cache.get_or_create("c", renders.of("c"))                     # so b goes

    assert await cache.get_or_create("a", renders.of("a")) == "a#1"
    assert await cache.get_or_create("b", renders.of("b")) == "b#2"

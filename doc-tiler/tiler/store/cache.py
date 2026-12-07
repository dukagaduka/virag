"""Async LRU cache with in-flight coalescing.

Two consumers: final JPEG bytes keyed by `(doc_id, tile_num)`, and the full-page
PNG keyed by the blob path so sequential strip requests reuse one render.
Concurrent misses on the same key render exactly once. Every lookup is counted in
`tiler_cache_total` under the cache's name.

A render belongs to nobody in particular: it runs as a task of its own, and everyone
who wants its key waits for that task. So a caller that goes away takes nothing from
the others, a render that fails fails for all of them once, and a render nobody is
left waiting for is stopped. Renders in flight are kept apart from the stored values:
the capacity bounds what is kept, not how many keys may be rendered at once.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Hashable

from tiler import metrics


@dataclass(slots=True, eq=False)
class Render:
    """One render in flight: its task, how many callers wait for it, and whether its
    key was invalidated meanwhile — its result is then theirs, and is not stored."""

    task: asyncio.Task = field(init=False)
    waiting: int = 0
    stale: bool = False


class AsyncLRU:
    """Bounded async LRU that renders each missing key exactly once."""


    def __init__(self, capacity: int, name: str = "cache"):
        self.capacity = max(1, capacity)
        self.name = name
        self._data: OrderedDict[Hashable, Any] = OrderedDict()
        self._renders: dict[Hashable, Render] = {}
        self.hits = 0
        self.misses = 0
        self.coalesced = 0


    async def get_or_create(
        self, key: Hashable, factory: Callable[[], Awaitable[Any]]
    ) -> Any:
        """Return the cached value, or run `factory` once to produce it.

        Concurrent callers for the same missing key wait for one render. What it
        raises, each of them gets; nothing of a failed render is kept, so the next
        caller renders again. A caller cancelled while it waits leaves the render to
        the others — and stops it if it was the last.
        """
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            self._count("hit")

            return self._data[key]

        render = self._renders.get(key)

        if render is None:
            self.misses += 1
            render = self._renders[key] = self._start(key, factory)

        else:
            # Not served from the cache either: a miss that rides another's render.
            self.coalesced += 1

        self._count("miss")
        render.waiting += 1

        try:
            # Shielded: this caller's cancellation is its own, not the render's.
            return await asyncio.shield(render.task)

        finally:
            render.waiting -= 1

            if not render.waiting and not render.task.done():
                # Nobody is left to want it. Whoever comes for the key now starts anew.
                self._forget(key, render)
                render.task.cancel()


    async def invalidate(self, predicate: Callable[[Hashable], bool]) -> None:
        """Drop every cached key for which `predicate` returns true. A render of such a
        key still in flight was started from what is now out of date: its callers get
        its result, the cache does not, and whoever comes next renders anew."""
        for key in [k for k in self._data if predicate(k)]:
            del self._data[key]

        for key, render in [(k, r) for k, r in self._renders.items() if predicate(k)]:
            render.stale = True
            self._forget(key, render)


    def stats(self) -> dict[str, int]:
        """Return current size and hit/miss/coalesce counters."""
        return {
            "size": len(self._data),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "coalesced": self.coalesced,
        }


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _start(self, key: Hashable, factory: Callable[[], Awaitable[Any]]) -> Render:
        """Start the render of `key` as a task of its own."""
        render = Render()
        render.task = asyncio.create_task(self._render(key, factory, render))

        # Its outcome is its callers' to take; when none is left, nobody must be told.
        render.task.add_done_callback(lambda task: task.cancelled() or task.exception())

        return render


    async def _render(self, key: Hashable, factory: Callable[[], Awaitable[Any]], render: Render) -> Any:
        """Run `factory` and keep its value — unless the key was invalidated meanwhile."""
        try:
            value = await factory()

        finally:
            self._forget(key, render)

        if not render.stale:
            self._data[key] = value
            self._data.move_to_end(key)

            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

        return value


    def _forget(self, key: Hashable, render: Render) -> None:
        """Take `render` out of the renders in flight, if it is still the one of its key."""
        if self._renders.get(key) is render:
            del self._renders[key]


    def _count(self, outcome: str) -> None:
        """Count one lookup's outcome."""
        metrics.CACHE.labels(cache=self.name, outcome=outcome).inc()

"""Renderer: the one way from a document's file to its tiles.

Whoever needs tiles — an ingest rendering an upload, a revision rendering a stored doc
anew, a request for a stored doc's tiles — asks here, and there are two things to ask:

    height, cut = await renderer.cut(doc_type, path, bulk=True)

    async for tile in renderer.tiles(doc_type, path, cut, purpose="ingest", bulk=True):
        ...

`cut` measures the document and cuts it into tiles; `tiles` renders the tiles of a cut,
in tile order — of the one just made, or of a stored doc's, kept since its ingest.
Whatever its format, a document is one image `TILE_WIDTH` wide: how a format is cut and
read is its reader's business (`readers.py`), inside the render workers. The Renderer
knows no format: it splits the work into tasks for the RenderPool and keeps the order.

The callers differ only in what they pass. `bulk` marks background work, held to the
pool's bulk slots so that an interactive request never queues behind it. What becomes
of the tiles is the caller's business.

Every render is recorded in the metrics under its `purpose`.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from itertools import islice
from pathlib import Path
from typing import AsyncIterator, Coroutine, Iterator, Literal

import anyio

from tiler import metrics
from tiler.models import DocType
from tiler.render.geometry import Tile
from tiler.render.pool import RenderPool
from tiler.render.readers import READERS
from tiler.render.types import EncodedImage, RenderedTile
from tiler.render.worker import Worker

Purpose = Literal["ingest", "revise", "tiles"]

# A batch of tiles and the task that renders it.
Batch = tuple[list[Tile], "asyncio.Task[list[EncodedImage]]"]


class Renderer:
    """Cuts documents and renders their tiles in the RenderPool, and records the renders."""

    MAX_BATCH = 16  # tiles per task: bounds the result size per hop


    def __init__(self, pool: RenderPool):
        self.pool = pool


    async def cut(self, doc_type: DocType, path: str | Path, *, bulk: bool = False) -> tuple[int, list[Tile]]:
        """Measure the document in the file at `path` (a stored blob or a spooled upload)
        and cut it into tiles: the height of the document image, and its tiles."""
        return await self.pool.run(Worker.cut, doc_type, str(path), bulk=bulk)


    async def tiles(
        self,
        doc_type: DocType,
        path: str | Path,
        cut: list[Tile],
        *,
        purpose: Purpose,
        bulk: bool = False,
    ) -> AsyncIterator[RenderedTile]:
        """The tiles of `cut` rendered from the file at `path`, in tile order.

        They render batch by batch, as many batches at once as the pool gives this kind
        of work. A batch nobody waits for any more — the consumer went away, an earlier
        batch failed — is stopped, and is gone by the time the stream ends.

        The render's wall time is recorded whatever its outcome; the render and its
        tiles once it succeeded.
        """
        slots = self.pool.slots(bulk)
        pending = (
            (batch, self.pool.run(Worker.render, doc_type, str(path), batch, bulk=bulk))
            for batch in self._batches(doc_type, cut, slots)
        )
        running: deque[Batch] = deque()
        started = time.perf_counter()
        rendered = 0

        try:
            self._start(running, pending, slots)

            while running:
                batch, task = running[0]
                encoded = await task
                running.popleft()
                self._start(running, pending, slots)

                for tile, image in zip(batch, encoded):
                    rendered += 1

                    yield RenderedTile.build(tile, image, self.pool.params.tile_width)

        finally:
            await self._stop(running)
            metrics.RENDER_SECONDS.labels(doc_type=doc_type, path=purpose).observe(time.perf_counter() - started)

        metrics.RENDERS.labels(doc_type=doc_type, path=purpose).inc()
        metrics.TILES.labels(doc_type=doc_type, path=purpose).inc(rendered)


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _batches(self, doc_type: DocType, cut: list[Tile], slots: int) -> list[list[Tile]]:
        """How the tiles split into render tasks (in order): even chunks across the
        slots, at most MAX_BATCH tiles each; a document whose reader cannot split stays
        one task."""
        if not cut:
            return []

        if not READERS[doc_type].splits_batches:
            return [cut]

        size = max(1, min(self.MAX_BATCH, math.ceil(len(cut) / slots)))

        return [cut[i:i + size] for i in range(0, len(cut), size)]


    @staticmethod
    def _start(
        running: deque[Batch],
        pending: Iterator[tuple[list[Tile], Coroutine[None, None, list[EncodedImage]]]],
        slots: int,
    ) -> None:
        """Start the next batches until `slots` of them are running."""
        for batch, render in islice(pending, slots - len(running)):
            running.append((batch, asyncio.create_task(render)))


    @staticmethod
    async def _stop(running: deque[Batch]) -> None:
        """Stop the batches still rendering and wait until they are gone — also when the
        stream itself is being cancelled. What they end with is nobody's any more."""
        for _, task in running:
            task.cancel()

        with anyio.CancelScope(shield=True):
            await asyncio.gather(*(task for _, task in running), return_exceptions=True)

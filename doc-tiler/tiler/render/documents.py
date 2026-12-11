"""Documents: a document opened for rendering (through `Renderer.open`).

Whatever its format, a document is one image `TILE_WIDTH` wide and `height` tall:
`tiles()` yields its tiles rendered, measuring the document and cutting it into tiles
first unless the cut is given. How a format is cut (`_cut`) and how a batch of its tiles
is rendered (`_render`) is the document's own business: `WorkerDocument` (PDF, images)
does both entirely inside the render workers, by the format's reader (`readers.py`),
through the RenderPool, which bounds the work. A web page is a PDF by the time it is
stored (`tiler/browser.py`).
"""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from collections import deque
from itertools import islice
from typing import AsyncIterator, Iterator

from tiler.models import DocType
from tiler.render.geometry import Tile
from tiler.render.pool import RenderPool
from tiler.render.readers import READERS
from tiler.render.types import EncodedImage, RenderedTile
from tiler.render.worker import Worker


class Document(ABC):
    """A stored document opened for rendering: one image `tile_width` wide.

    A session (`async with`), closed on exit. `bulk` marks background work (ingest),
    held to the pool's bulk slots;
    `height`, already known for a stored document, spares measuring it.
    """


    def __init__(
        self,
        pool: RenderPool,
        doc_type: DocType,
        path: str,
        *,
        bulk: bool = False,
        height: int | None = None,
    ):

        self.pool = pool
        self.params = pool.params
        self.doc_type = doc_type
        self.path = path
        self.bulk = bulk
        self.rendered = 0  # tiles yielded so far
        self._height = height


    async def __aenter__(self) -> Document:
        return self


    async def __aexit__(self, *exc: object) -> None:
        await self.close()


    @property
    def height(self) -> int:
        """Height of the document image: measured when it is cut, or given for a stored doc."""
        if self._height is None:
            raise RuntimeError("the document is not cut yet")

        return self._height


    async def tiles(self, cut: list[Tile] | None = None) -> AsyncIterator[RenderedTile]:
        """The document's tiles, rendered, in tile order: those of `cut` (made before,
        for a stored doc), or all of them — the document is then measured and cut first.
        They render batch by batch, up to `_parallel` batches at once."""
        if cut is None:
            cut = await self._cut()

        batches = iter(self._batches(cut))
        running: deque[tuple[list[Tile], asyncio.Task]] = deque()

        try:
            self._top_up(running, batches)

            while running:
                batch, task = running.popleft()
                encoded = await task
                self._top_up(running, batches)

                for tile, image in zip(batch, encoded):
                    self.rendered += 1

                    yield RenderedTile.build(tile, image, self.params.tile_width)

        finally:
            for _, task in running:
                task.cancel()


    async def close(self) -> None:
        """Release what the session holds."""


    # ------------------------------------------------------------------ #
    # what a format provides
    # ------------------------------------------------------------------ #
    @abstractmethod
    async def _cut(self) -> list[Tile]:
        """Measure the document and cut it into tiles."""


    @abstractmethod
    async def _render(self, tiles: list[Tile]) -> list[EncodedImage]:
        """Render and encode the given tiles, in order."""


    @property
    def _parallel(self) -> int:
        """How many batches may render at once."""
        return 1


    def _batches(self, tiles: list[Tile]) -> list[list[Tile]]:
        """How the tiles split into render tasks (in order)."""
        return [tiles] if tiles else []


    def _top_up(self, running: deque[tuple[list[Tile], asyncio.Task]], batches: Iterator[list[Tile]]) -> None:
        """Start the next batches until `_parallel` of them are running."""
        for batch in islice(batches, self._parallel - len(running)):
            task = asyncio.ensure_future(self._render(batch))
            # A batch abandoned after an earlier one failed must not log its error.
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            running.append((batch, task))


class WorkerDocument(Document):
    """A PDF or an image: its reader does everything inside the render workers."""

    MAX_BATCH = 16  # tiles per task: bounds the result size per hop


    async def _cut(self) -> list[Tile]:
        self._height, tiles = await self.pool.run(Worker.cut, self.doc_type, self.path, bulk=self.bulk)

        return tiles


    async def _render(self, tiles: list[Tile]) -> list[EncodedImage]:
        return await self.pool.run(Worker.render, self.doc_type, self.path, tiles, bulk=self.bulk)


    @property
    def _parallel(self) -> int:
        """The worker slots this session may take: the bulk ones, or all of them."""
        s = self.pool.settings

        return s.bulk_render_workers if self.bulk else s.render_workers


    def _batches(self, tiles: list[Tile]) -> list[list[Tile]]:
        """Even chunks across the parallel slots, at most MAX_BATCH tiles each; a
        document whose reader cannot split stays one task."""
        if not tiles or not READERS[self.doc_type].splits_batches:
            return super()._batches(tiles)

        size = max(1, min(self.MAX_BATCH, math.ceil(len(tiles) / self._parallel)))

        return [tiles[i:i + size] for i in range(0, len(tiles), size)]


# The document class of each stored document type.
DOCUMENTS: dict[DocType, type[Document]] = {
    DocType.PDF: WorkerDocument,
    DocType.IMG: WorkerDocument,
}

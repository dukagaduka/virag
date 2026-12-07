"""Enroll: how a document's points are written.

The Enroller consumes the tile stream of the tiler's ingest — `Begin`, a `Tile` per
tile, then `Committed` — and turns it into points:

  1. `Begin` names the document. The enroll takes it (`Coordinator.enrolling`): a
     second enroll of the same document is refused with 409 until this one ends, and a
     reconcile pass leaves the document alone meanwhile.
  2. The metadata the upload came with goes to the tiler, which keeps it for everyone
     (points carry none), and the document's earlier points are dropped.
  3. Tiles are embedded and upserted batch by batch, into the collection the serving
     alias resolved to when the document was taken. A search does not see these points
     yet.
  4. `Committed` ends the write: the document's points are marked completed, all at
     once (`QdrantStore.mark_completed`) — from here a search finds the document, whole.
  5. Before it answers, the enroll looks at the alias again: if a revision or a rollback
     moved it meanwhile, the document is indexed into the collection now serving too.
     An enroll that answered 200 left its document whole where the search looks.

A document whose ingest fails right after `Begin` may be gone from the tiler before its
metadata is patched; the enroll then ends with what the stream failed with, not with the
patch that found no document.

A stream that fails or ends without `Committed` rolls the document back out of Qdrant,
and so does an enroll that is stopped: its client went away, or its hold on the
document could not be kept (`LockLost` — Valkey has not answered for too long). The
rollback runs only while the document is still this process's: a process that stalled
past its lock may find another enroll writing it already. Nothing records the failure: a new document
the tiler drops itself when its ingest ends without a commit, and one the tiler holds
is found unindexed by the next reconcile pass, which indexes it from the stored tiles.
An enroll cut short by the death of its process leaves points nobody marked — unseen by
a search, and the same pass's to redo.

The other writer is the bulk one (`reembed`), for a reconcile pass: every tile of every
document it is given is fetched from the tiler and embedded in one flat stream across
documents, into the same points an enroll writes, and the documents written whole are
marked completed at the end. It takes nothing: whoever calls it holds the documents, or
writes a build nobody else touches.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import time
from collections.abc import Callable
from contextlib import aclosing
from typing import AsyncIterator

from virag import metrics
from virag.clients.qdrant_store import QdrantStore, TilePoint
from virag.clients.retriever_client import RetrieverClient
from virag.clients.tiler_client import Begin, Committed, Event, Tile, TilerClient, TilerDoc
from virag.coordination import Coordinator, EnrollInProgress
from virag.errors import ApiError, bad_gateway, not_ready
from virag.settings import EnrollSettings
from virag.utils import chunked, gather


log = logging.getLogger("virag.enroll")


class Enroller:
    """Writes points from the tiler's tiles: one document's from the tile stream of its
    ingest, or many documents' in bulk."""

    # Tiles assumed in flight when the tiler has no bulk concurrency cap; sizes the
    # window of a re-embed.
    UNCAPPED_TILES = 128


    def __init__(
        self,
        store: QdrantStore,
        coordinator: Coordinator,
        tiler: TilerClient,
        retriever: RetrieverClient,
        enroll_settings: EnrollSettings,
    ):

        self.store       = store
        self.coordinator = coordinator
        self.tiler       = tiler
        self.retriever   = retriever

        self.batch_size = enroll_settings.batch_size


    async def enroll(
        self,
        events: AsyncIterator[Event],
        *,
        metadata: Callable[[], dict | None] | None = None,
    ) -> dict:
        """Enroll the document `events` streams and return its summary.

        `metadata` gives the document's metadata; it is asked at `Begin` — an upload
        relayed to the tiler has only then gone by in full. The tiler keeps it for
        everyone (points carry none) and leaves the metadata of bytes it already holds as
        it is, so it is patched here, and a re-enroll updates it.

        Raises what the tiler refused the document with (before `Begin`) or failed its
        stream with, EnrollInProgress when another enroll holds it, and whatever broke
        the write — after rolling it back.
        """
        started = time.monotonic()
        result = "failed"

        try:
            summary = await self._enroll(events, metadata)
            result = "enrolled"
            metrics.ENROLL_POINTS.inc(summary["enrolled"])

            return summary

        except EnrollInProgress:
            result = "in_progress"
            raise

        except ApiError as e:
            if e.status_code < 500:
                result = "refused"

            raise

        finally:
            metrics.ENROLLS.labels(result).inc()
            metrics.ENROLL_SECONDS.observe(time.monotonic() - started)

    async def reembed(self, docs: list[TilerDoc], collection: str) -> set[str]:
        """Embed tiler docs into `collection` in bulk — documents the caller holds, or a
        build nobody else writes; docs that fail are retried once in per-document
        batches, so a doc that merely shared a batch with a broken one recovers. Returns
        the doc_ids that still failed: their points stay unmarked."""
        failed_doc_ids = await self._reembed_pass(docs, collection)

        if not failed_doc_ids:
            return failed_doc_ids

        log.warning("reembed: retrying %d failed doc(s)", len(failed_doc_ids))

        return await self._reembed_pass([doc for doc in docs if doc.doc_id in failed_doc_ids], collection, per_doc=True)


    # ------------------------------------------------------------------ #
    # one document's stream
    # ------------------------------------------------------------------ #
    async def _enroll(self, events: AsyncIterator[Event], metadata: Callable[[], dict | None] | None) -> dict:
        """The enroll itself: take the document, write its points, mark them completed."""
        # Closed with the enroll: a stream it gives up on ends in the tiler at once.
        async with aclosing(events):
            begin = await self._begin(events)
            doc_id = begin.doc_id

            async with self.coordinator.enrolling(doc_id) as collection:
                given = metadata() if metadata is not None else None

                try:
                    if given:
                        await self.tiler.patch_metadata(doc_id, given)

                except ApiError as e:
                    # The tiler has dropped the doc already: its ingest failed right after
                    # `Begin`. The stream ends with the reason — that is what to answer with.
                    if self.tiler.unknown_doc(e):
                        await self._end(events)

                    raise

                try:
                    await self.store.delete_by_doc(doc_id, collection=collection)

                    enrolled, commit = await self._write(begin, events, collection)

                    # Only now does a search see the document, and it sees it whole.
                    await self.store.mark_completed([doc_id], collection=collection)

                    await self._follow_the_alias(TilerDoc(doc_id, begin.doc_type, commit.tile_count, begin.render_version), collection)

                except (Exception, asyncio.CancelledError):
                    # Stopped counts as failed: nothing of an enroll that did not end is kept.
                    await self._rollback(doc_id, collection)
                    raise

        log.info("enrolled: doc_id=%s points=%d", doc_id, enrolled)

        return {
            "doc_id": doc_id,
            "doc_type": begin.doc_type,
            "render_version": begin.render_version,
            "tile_count": commit.tile_count,
            "enrolled": enrolled,
        }


    async def _follow_the_alias(self, doc: TilerDoc, written: str) -> None:
        """Before an enroll answers: its document is whole in the collection that serves
        now. A revision or a rollback may have moved the alias while the enroll wrote
        the collection it had resolved; the document — the tiler holds it by now — is
        then indexed into the one serving, from the stored tiles, still held by this
        enroll. So nobody has to wait for enrolls in flight when an alias moves."""
        while (serving := await self.store.serving_physical()) != written:
            log.info("enroll: the alias moved to %s meanwhile; doc_id=%s is indexed there too", serving, doc.doc_id)

            await self.store.delete_by_doc(doc.doc_id, collection=serving)

            if await self.reembed([doc], serving):
                raise not_ready(
                    "The collection was replaced while the document was being enrolled, and it could not be "
                    "indexed into the new one; send it again",
                    doc_id=doc.doc_id,
                )

            written = serving


    async def _begin(self, events: AsyncIterator[Event]) -> Begin:
        """The stream's first event, which names the document."""
        try:
            event = await anext(events)

        except StopAsyncIteration:
            raise bad_gateway("tiler stream ended before it began") from None

        if not isinstance(event, Begin):
            raise bad_gateway(f"tiler stream began with {type(event).__name__}")

        return event


    @staticmethod
    async def _end(events: AsyncIterator[Event]) -> None:
        """Read a stream the tiler has given up on to its end, raising what it ends with."""
        async for _ in events:
            pass


    async def _write(self, begin: Begin, events: AsyncIterator[Event], collection: str) -> tuple[int, Committed]:
        """Embed and upsert the stream's tiles batch by batch, up to its `Committed`
        event. Returns how many points were written, and that event."""
        batch: list[Tile] = []
        enrolled = 0

        async for event in events:
            if isinstance(event, Tile):
                batch.append(event)

                if len(batch) >= self.batch_size:
                    enrolled += await self._flush(begin, batch, collection)
                    batch = []

            elif isinstance(event, Committed):
                enrolled += await self._flush(begin, batch, collection)

                return enrolled, event

        raise bad_gateway("tiler stream ended without a committed event")


    async def _flush(self, begin: Begin, batch: list[Tile], collection: str) -> int:
        """Embed one batch of tiles and upsert it. The tiler knows the doc since `Begin`
        (Qdrant ⊆ Tiler) and serves its tiles once the ingest commits."""
        if not batch:
            return 0

        vectors = await self.retriever.embed_images([tile.data for tile in batch], bulk=True)
        points = [TilePoint(begin.doc_id, tile.tile_num, tile.image_hash, begin.render_version) for tile in batch]

        await self.store.upsert(vectors, points, collection=collection)

        return len(batch)


    async def _rollback(self, doc_id: str, collection: str) -> None:
        """Drop the document's points after a failed write — unless the document is no
        longer this process's. Never masks the failure being handled."""
        try:
            if not self.coordinator.holds_enroll(doc_id):
                log.error("rollback skipped: doc_id=%s is no longer this process's to write", doc_id)

                return

            await self.store.delete_by_doc(doc_id, collection=collection)

        except Exception as e:  # noqa: BLE001
            log.error("rollback failed for doc_id=%s: %r", doc_id, e)


    # ------------------------------------------------------------------ #
    # the flat re-embed
    # ------------------------------------------------------------------ #
    async def _reembed_pass(self, docs: list[TilerDoc], collection: str, per_doc: bool = False) -> set[str]:
        """One pass of the flat tile stream.

        Every (doc_id, tile_num) of every doc is cut into batches of `batch_size` across
        document boundaries, so small docs share full batches. Each batch fetches its
        tiles concurrently (bulk, capped by the tiler's `max_concurrency`), embeds them in
        one bulk retriever call and upserts once. A window of batches stays in flight, so
        one batch fetches while another embeds; it is derived from the tiler cap — more
        would only queue at the guard. The points are the ones an enroll writes (`TilePoint`),
        ids included.

        A failed batch fails every doc it touched (their later tiles are skipped).
        `per_doc` keeps batches within one document (the retry pass). The docs the pass
        wrote whole are marked completed at its end; a failed one stays unmarked.
        """
        by_id = {doc.doc_id: doc for doc in docs}
        failed: set[str] = set()

        async def process(batch: list[tuple[str, int]]) -> None:
            batch = [(doc_id, n) for doc_id, n in batch if doc_id not in failed]
            if not batch:
                return

            try:
                jpegs = await gather(self.tiler.get_tile(doc_id, n, bulk=True) for doc_id, n in batch)
                b64s = [base64.b64encode(j).decode("ascii") for j in jpegs]
                vectors = await self.retriever.embed_images(b64s, bulk=True)

                points = [
                    TilePoint(doc_id, n, hashlib.sha256(j).hexdigest(), by_id[doc_id].render_version)
                    for (doc_id, n), j in zip(batch, jpegs)
                ]

                await self.store.upsert(vectors, points, collection=collection)

            except Exception as e:  # noqa: BLE001 - a failed batch fails its docs, not the stream
                touched = {doc_id for doc_id, _ in batch}
                failed.update(touched)
                log.error("reembed: batch failed for doc(s) %s: %r", sorted(touched), e)

        if per_doc:
            batches = (
                batch
                for doc_id, doc in by_id.items()
                for batch in chunked(((doc_id, n) for n in range(doc.tile_count)), self.batch_size)
            )
        else:
            tiles = ((doc_id, n) for doc_id, doc in by_id.items() for n in range(doc.tile_count))
            batches = chunked(tiles, self.batch_size)

        window = max(1, (self.tiler.max_concurrency or self.UNCAPPED_TILES) // self.batch_size) + 1
        slots = asyncio.Semaphore(window)

        async def run(batch: list[tuple[str, int]]) -> None:
            try:
                await process(batch)

            finally:
                slots.release()

        async with asyncio.TaskGroup() as group:
            for batch in batches:
                await slots.acquire()
                group.create_task(run(batch))

        await self.store.mark_completed([doc_id for doc_id in by_id if doc_id not in failed], collection=collection)

        return failed

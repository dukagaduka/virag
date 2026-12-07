"""Reconcile: make a collection hold exactly what the tiler holds.

The tiler is the corpus: a document exists once the tiler has taken it, and no longer
once it is gone from there. A collection is an index over it. A pass reads both and
closes the difference, in both directions:

  - points of a document the tiler no longer holds, or holds quarantined (its tiles
    answer 410), are deleted;
  - a document the tiler holds and the collection does not hold whole — no points, some
    points, points nobody marked completed — is indexed from scratch, from the tiler's
    stored tiles: its points are dropped and written again, in bulk (`Enroller.reembed`),
    and marked completed at the end.

Nothing is ever continued from where it stopped, and nothing but the two stores says
what there is to do: no mark in the tiler, no journal, no record of an enroll that
failed. Whatever left a document half-indexed — an enroll cut short by its process's
death, a failed revision sync, a bug — the next pass finds by looking, and redoes.

The same pass serves every case, on whichever collection it is given:

  the serving collection   periodically, in the process leading reconcile
                           (`Coordinator.lead_reconcile`), and at startup;
  a revision's build       an empty collection is filled by it, then looked at again;
  after an alias move      of a revision or a rollback, for what was enrolled into the
                           collection that stopped serving.

On the serving collection a pass holds every document it writes or deletes
(`Coordinator.holding`), a batch at a time, and looks at them again once they are held:
an enroll is never written under, and what an enroll finished between the pass's look
and its hold is left alone. A build nobody else reads or writes needs neither.

Before it touches anything a pass asks whether the collection's binding still holds
(`Binding.check`): on another tiler volume every point would look orphaned, and by
another retriever's vectors nothing may be added.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from virag import metrics
from virag.binding import Binding
from virag.clients.qdrant_store import QdrantStore
from virag.clients.tiler_client import TilerClient, TilerDoc
from virag.coordination import Coordinator
from virag.enroll import Enroller
from virag.utils import chunked


log = logging.getLogger("virag.reconcile")


@dataclass(frozen=True, slots=True)
class Pass:
    """What one reconcile pass found and did."""

    listed: int = 0                     # documents the tiler lists
    wanted: int = 0                     # those of them that can be indexed (complete, not quarantined)
    deleted: int = 0                    # documents whose points were deleted
    indexed: int = 0                    # documents indexed from scratch
    busy: int = 0                       # documents left to the enroll holding them
    failed_doc_ids: frozenset[str] = field(default_factory=frozenset)   # documents that could not be indexed
    refusal: str | None = None          # why the pass touched nothing


    @property
    def settled(self) -> bool:
        """The collection is what the tiler holds: the pass had nothing to do."""
        return self.refusal is None and not (self.deleted or self.indexed or self.busy or self.failed_doc_ids)


class Reconciler:
    """Makes a collection hold exactly what the tiler holds: the periodic pass over the
    serving collection (`run`), or one pass over any collection (`reconcile`)."""

    # Documents written, or deleted, under one hold.
    BATCH = 256


    def __init__(
        self,
        store: QdrantStore,
        coordinator: Coordinator,
        tiler: TilerClient,
        enroller: Enroller,
        binding: Binding,
    ):

        self.store       = store
        self.coordinator = coordinator
        self.tiler       = tiler
        self.enroller    = enroller
        self.binding     = binding


    async def run(self) -> None:
        """The periodic pass over the serving collection, in the process that leads
        reconcile. Every process looks at the binding on the way: a retriever changed
        under a running process is found here."""
        refusal = await self.binding.check()

        leads = await self.coordinator.lead_reconcile()
        metrics.RECONCILE_LEADER.set(int(leads))

        if not leads:
            log.debug("reconcile: led by another process")

            return

        with metrics.RECONCILE_SECONDS.time():
            await self._pass(None, refusal)


    async def reconcile(self, *, collection: str | None = None) -> Pass:
        """One pass over the serving collection, or over `collection` — a build nobody
        else reads or writes."""
        return await self._pass(collection, await self.binding.check(collection=collection))


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    async def _pass(self, collection: str | None, refusal: str | None) -> Pass:
        """The pass itself; `refusal` is what the binding said against the collection, if anything."""
        if refusal is not None:
            log.error("reconcile: nothing is touched: %s", refusal)

            return Pass(refusal=refusal)

        target = collection or await self.store.serving_physical()
        shared = collection is None

        # The collection first, the tiler after: a document with points was in the tiler
        # before they were written, so the listing has it.
        points_by_doc = await self.store.completed_points(collection=target)
        docs = await self.tiler.docs()

        wanted = {doc.doc_id: doc for doc in docs if doc.embeddable}
        extra_doc_ids = sorted(set(points_by_doc) - set(wanted))
        missing_docs = [doc for doc in wanted.values() if points_by_doc.get(doc.doc_id, 0) != doc.tile_count]

        deleted = await self._delete(extra_doc_ids, target, shared)
        indexed, busy, failed_doc_ids = await self._index(missing_docs, target, shared)

        metrics.RECONCILE_DOCS.labels("deleted").inc(deleted)
        metrics.RECONCILE_DOCS.labels("indexed").inc(indexed)
        metrics.RECONCILE_DOCS.labels("busy").inc(busy)
        metrics.RECONCILE_DOCS.labels("failed").inc(len(failed_doc_ids))

        if deleted or indexed or busy or failed_doc_ids:
            log.info(
                "reconcile: %s: %d doc(s) deleted, %d indexed, %d left to their enrolls, %d failed",
                target, deleted, indexed, busy, len(failed_doc_ids),
            )

        return Pass(
            listed=len(docs),
            wanted=len(wanted),
            deleted=deleted,
            indexed=indexed,
            busy=busy,
            failed_doc_ids=frozenset(failed_doc_ids),
        )


    async def _delete(self, extra_doc_ids: list[str], target: str, shared: bool) -> int:
        """Delete the points of documents the tiler does not hold to be indexed. On the
        serving collection they are held first and the tiler is listed again: one that
        came back meanwhile — enrolled again between the listing and the hold — keeps
        its points, and one being enrolled right now is its enroll's."""
        if not extra_doc_ids:
            return 0

        if not shared:
            await self.store.delete_by_docs(extra_doc_ids, collection=target)

            return len(extra_doc_ids)

        deleted = 0

        for batch in chunked(iter(extra_doc_ids), self.BATCH):
            async with self.coordinator.holding(batch) as held_doc_ids:
                doc_ids_back = {doc.doc_id for doc in await self.tiler.docs() if doc.embeddable}
                gone_doc_ids = sorted(held_doc_ids - doc_ids_back)

                await self.store.delete_by_docs(gone_doc_ids, collection=target)
                deleted += len(gone_doc_ids)

        if deleted:
            log.warning("reconcile: deleted the points of %d doc(s) the tiler no longer serves", deleted)

        return deleted


    async def _index(self, missing_docs: list[TilerDoc], target: str, shared: bool) -> tuple[int, int, set[str]]:
        """Index the documents the collection does not hold whole, a batch at a time.
        Returns how many were indexed, how many were left to the enrolls holding them,
        and which failed."""
        indexed, busy, failed_doc_ids = 0, 0, set()

        for batch in chunked(iter(missing_docs), self.BATCH):
            if not shared:
                failed_in_batch = await self._write(batch, target)

            else:
                async with self.coordinator.holding(doc.doc_id for doc in batch) as held_doc_ids:
                    busy += len(batch) - len(held_doc_ids)

                    # Held, they cannot change: what an enroll finished since the look is whole now.
                    points_now = await self.store.completed_points(doc_ids=sorted(held_doc_ids), collection=target)
                    batch = [doc for doc in batch if doc.doc_id in held_doc_ids and points_now.get(doc.doc_id, 0) != doc.tile_count]

                    failed_in_batch = await self._write(batch, target)

            indexed += len(batch) - len(failed_in_batch)
            failed_doc_ids |= failed_in_batch

        if failed_doc_ids:
            log.error("reconcile: %d doc(s) could not be indexed and stay out of the search: %s", len(failed_doc_ids), sorted(failed_doc_ids)[:20])

        return indexed, busy, failed_doc_ids


    async def _write(self, docs: list[TilerDoc], target: str) -> set[str]:
        """Index documents from scratch: what is left of them goes first, so nothing
        partial lies under the new points. Returns the doc_ids that failed."""
        if not docs:
            return set()

        await self.store.delete_by_docs([doc.doc_id for doc in docs], collection=target)

        return await self.enroller.reembed(docs, target)

"""Corpus revision: index everything into a fresh collection and blue-green swap it in.

One job at a time across every virag process: a job holds `revision:on` (the
Coordinator) and any process answers its status; a second request gets 409, and a job
whose process died is taken over by the next request.

A revision is reconcile (`Reconciler.reconcile`) given another collection:

  1. Resolve the serving collection, drop any leftover target, create `<serving>__vN+1`
     and stamp it with what it is built from: the tiler's render_version and this
     process's retriever (`Binding.stamp`).
  2. A reconcile pass over it: the collection is empty, so every document the tiler can
     serve is indexed. Then another: what was enrolled while the first one ran is in the
     tiler by now, and missing here. Docs still failing abort the job without a swap —
     the old collection keeps serving.
  3. Check the job is still this process's and the tiler still renders what the build
     was made from, then swap the alias. The replaced collection is retained as the
     rollback target; whoever takes a document from now on writes into the new one.
  4. Wait (up to VIRAG_REVISION_DRAIN_TIMEOUT_SEC) for the enrolls in flight: one of them
     may still be writing into the old collection.
  5. A reconcile pass over the collection now serving: whatever was enrolled into the
     old one since step 2 is in the tiler and not here, and is indexed.

A job that stops before it moved the alias leaves the serving collection as it was: the
next request starts from scratch. One that stops after — during steps 4 and 5, or the
same stretch of a rollback — has left the alias on a collection that lacks a few
documents; its status stays `running`, and any live process finishes it
(`resume_orphaned`, at startup and on the reconcile interval). Nothing but the names of
the collections is needed for that: what is missing is found by looking.

A collection is bound to the render_version its tiles were embedded from (collection
metadata; every point carries it too, and chat refuses a tile the tiler now renders by
another one): a revision starts only while the tiler is serving, and aborts without a
swap if the tiler's render_version changed meanwhile. It is how virag follows a new
tiler render (by POST /revision, or at startup with VIRAG_REVISION_ON_RENDER_MISMATCH).

A collection is bound as well to the retriever that embedded it, by its signature
(`Binding`): a revision is how a collection another retriever built is replaced, and so
how a new retriever model is rolled out.

A rollback repoints the alias to the retained collection, waits for the enrolls in
flight (they may be writing into the abandoned one), drops it and runs a reconcile pass
over the restored one — what was enrolled, or deleted, since it stopped serving. It is
refused when that collection was embedded from another render_version than the tiler's,
or by another retriever than the one configured now.
"""

from __future__ import annotations

import asyncio
import logging
import time

from virag import metrics
from virag.binding import Binding
from virag.clients.qdrant_store import QdrantStore
from virag.clients.tiler_client import TilerClient
from virag.coordination import Coordinator
from virag.errors import ApiError, conflict
from virag.reconcile import Pass, Reconciler
from virag.settings import RevisionSettings


log = logging.getLogger("virag.revision")


class RevisionManager:
    """Runs this process's revision/rollback job; the job's lock and status live in the
    Coordinator, so every process answers for the cluster. The job only decides what
    happens and when: what a collection holds is the Reconciler's to bring to what the
    tiler holds."""

    def __init__(
        self,
        store: QdrantStore,
        coordinator: Coordinator,
        tiler: TilerClient,
        reconciler: Reconciler,
        binding: Binding,
        revision_settings: RevisionSettings,
    ):

        self.store       = store
        self.coordinator = coordinator
        self.tiler       = tiler
        self.reconciler  = reconciler
        self.binding     = binding

        self.drain_timeout = revision_settings.revision_drain_timeout_sec

        # This process's job, if it runs one; `status` is what it publishes.
        self._task: asyncio.Task | None = None
        self.status: dict = {}

        # Whether this process's job has moved the alias: from there on it is finished,
        # by this process or by another, never failed.
        self._alias_moved = False


    @property
    def running(self) -> bool:
        """Whether this process runs a job right now."""
        return self._task is not None and not self._task.done()


    async def get_status(self) -> dict:
        """The current or last job's status, whichever process runs it."""
        return await self.coordinator.get_status()


    async def start(self) -> dict:
        """Launch a revision in the background; 409 while a job is already running or
        while the tiler is not serving."""
        async def prepare():
            render_version = await self.tiler.render_version()

            return self._revise(render_version)

        return await self._launch("revision", prepare)


    async def start_rollback(self) -> dict:
        """Launch a rollback to the retained collection; 409 while a job is running, or
        when that collection was embedded from another render_version than the tiler's
        or by another retriever than the one this process talks to."""
        async def prepare():
            abandoned, restored = await self.store.resolve()
            if restored is None:
                raise conflict("No previous collection to roll back to")

            render_version = await self.tiler.render_version()
            meta = await self.store.get_collection_metadata(collection=restored)

            if meta.get("render_version") != render_version:
                raise conflict(
                    f"Previous collection {restored} was embedded from "
                    f"render_version {meta.get('render_version')} but the tiler renders "
                    f"{render_version}; chat would answer RENDER_VERSION_MISMATCH",
                )

            if not self.binding.fits(meta):
                raise conflict(
                    f"Previous collection {restored} was built by another retriever "
                    f"({meta.get('retriever_model')}) than the one RETRIEVER_BASE_URL serves now; "
                    f"chat would answer {self.binding.RETRIEVER_MISMATCH}",
                )

            return self._rollback(abandoned, restored)

        return await self._launch("rollback", prepare)


    async def revise_if_stale(self, *, auto: bool) -> None:
        """Startup check: a collection embedded from another render_version than the
        tiler's answers chat with 409 RENDER_VERSION_MISMATCH until it is rebuilt. With
        `auto` (VIRAG_REVISION_ON_RENDER_MISMATCH) the rebuild starts right here, unless
        another process already runs it; otherwise the mismatch is logged and left to
        POST /revision."""
        render_version = await self.tiler.render_version()
        embedded = (await self.store.get_collection_metadata()).get("render_version")

        if embedded == render_version:
            return

        log.warning(
            "render_version mismatch: the collection was embedded from %s but the tiler "
            "renders %s; chat answers RENDER_VERSION_MISMATCH until it is rebuilt (%s)",
            embedded,
            render_version,
            "starting the revision" if auto else "POST /revision",
        )

        if not auto:
            return

        try:
            await self.start()

        except ApiError as e:
            if e.status_code != 409:
                raise

            log.info("revision: not started here: %s", e.message)


    async def resume_orphaned(self) -> None:
        """Finish a job that stopped after moving the alias — its process died or was shut
        down, or a backend failed it: what is left is the wait for the enrolls in flight
        and the reconcile pass over the collection now serving. Any process may try, at
        any time; taking the job over settles who does it. A job that stopped before its
        alias move is left alone."""
        if self.running or await self._resumable_orphan() is None:
            return

        if await self.coordinator.acquire_revision() is not None:
            return                                                  # a live process has it

        try:
            # Looked at again under the job: it may have been finished since the first look.
            orphan = await self._resumable_orphan()
            if orphan is None:
                await self.coordinator.release_revision()

                return

            self.status = {
                **{key: value for key, value in orphan.items() if key != "interrupted"},
                "owner": self.coordinator.identity,
                "resumed_at": int(time.time()),
            }
            await self.coordinator.set_status(self.status)

        except BaseException:
            await self.coordinator.release_revision()
            raise

        left_by = orphan["owner"]
        log.warning("%s: finishing the job %s/%s left after its alias move", orphan["kind"], left_by.get("host"), left_by.get("pid"))

        if orphan["kind"] == "rollback":
            job = self._after_repoint(orphan["abandoned"])
        else:
            job = self._after_swap()

        self._task = asyncio.create_task(self._guarded(job))


    async def close(self) -> None:
        """Cancel this process's job on shutdown. One still building is failed, and the
        next revision rebuilds from scratch; one past its alias move is left `running`,
        for `resume_orphaned` to finish."""
        if not self.running:
            return

        self._task.cancel()  # type: ignore[union-attr]

        try:
            await self._task  # type: ignore[misc]

        except asyncio.CancelledError:
            pass


    # ------------------------------------------------------------------ #
    # the job
    # ------------------------------------------------------------------ #
    async def _launch(self, kind: str, prepare) -> dict:
        """Take the job (409 while a live process holds it), run `prepare` under it — its
        checks; a refusal hands the job back — and run the job it returns in the background."""
        holder = await self.coordinator.acquire_revision()
        if holder is not None:
            raise conflict(f"A {holder.get('kind', 'revision')} is already running", status=holder)

        job = None

        try:
            job = await prepare()

            self.status = {
                "kind": kind,
                "state": "running",
                "started_at": int(time.time()),
                "owner": self.coordinator.identity,
            }
            await self.coordinator.set_status(self.status)

        except BaseException:
            if job is not None:
                job.close()                                         # never started

            await self.coordinator.release_revision()
            raise

        self._task = asyncio.create_task(self._guarded(job))

        return self.status


    async def _guarded(self, job) -> None:
        """Run a job and record its outcome; a failure never escapes the task. A job
        stopped past its alias move is not failed: its status stays `running`, the job
        is released, and `resume_orphaned` finishes it — here or in another process."""
        self._alias_moved = False
        kind = self.status["kind"]
        metrics.REVISION_RUNNING.labels(kind).set(1)

        try:
            await job

        except asyncio.CancelledError:
            if not self._alias_moved:
                self._finish("failed", error="cancelled (shutdown)")

            raise

        except Exception as e:  # noqa: BLE001 - surfaced through the status, not the loop
            log.exception("%s failed", self.status["kind"])

            if self._alias_moved:
                self.status["interrupted"] = repr(e)
            else:
                self._finish("failed", error=repr(e))

        finally:
            # One left `running` was stopped past its alias move: another run finishes it.
            state = self.status["state"]
            metrics.REVISION_RUNNING.labels(kind).set(0)
            metrics.REVISION_JOBS.labels(kind, "interrupted" if state == "running" else state).inc()

            try:
                await self.coordinator.set_status(self.status)
                await self.coordinator.release_revision()

            except Exception as e:  # noqa: BLE001 - the job's own outcome is already logged
                log.error("%s: cannot publish the outcome or release the job: %r", self.status["kind"], e)


    async def _update(self, **fields) -> None:
        """Record progress and publish it."""
        self.status.update(fields)
        await self.coordinator.set_status(self.status)


    def _finish(self, state: str, **fields) -> None:
        self.status.update(fields, state=state, finished_at=int(time.time()))


    async def _revise(self, render_version: str) -> None:
        store = self.store

        old, stale_previous = await store.resolve()

        target = await store.create_revision_collection(old)

        # What the build is made from, whatever the collection it replaces was.
        await store.set_collection_metadata({"render_version": render_version, **self.binding.stamp()}, collection=target)
        await self._update(collection=target, render_version=render_version, phase="building")
        log.info("revision: building %s from render_version %s", target, render_version)

        swapped = False

        try:
            # Twice: what was enrolled while the first pass ran is in the tiler by now.
            first = await self.reconciler.reconcile(collection=target)
            second = await self.reconciler.reconcile(collection=target)

            refused = first.refused or second.refused
            if refused is not None:
                # Not the collection the job set out to build any more — the tiler's
                # render changed, or the retriever.
                self._finish("failed", error=f"{refused}; alias not swapped")

                return

            failed = second.failed
            reembedded = first.indexed + second.indexed

            # Incomplete or quarantined docs have no servable tiles; leave them for a re-enroll.
            await self._update(total=second.listed, skipped=second.listed - second.wanted, reembedded=reembedded)

            metrics.REVISION_DOCS.labels("skipped").inc(second.listed - second.wanted)
            metrics.REVISION_DOCS.labels("reembedded").inc(reembedded)
            metrics.REVISION_DOCS.labels("reembed_failed").inc(len(failed))

            if failed:
                # A swap would silently drop these docs from search; keep the old one serving.
                self._finish(
                    "failed",
                    error="documents failed to re-embed; alias not swapped",
                    failed_doc_ids=sorted(failed),
                )

                return

            # The vectors must match what the tiler renders now, not when the job began.
            current = await self.tiler.render_version()
            if current != render_version:
                self._finish(
                    "failed",
                    error=f"the tiler's render_version changed during the build "
                          f"({render_version} → {current}); alias not swapped",
                )

                return

            # Fencing: a process whose lease expired may already have been replaced by another.
            if not await self.coordinator.owns_revision():
                self._finish("failed", error="the job was lost (this process's lease expired); alias not swapped")

                return

            await store.swap_alias(target, old, stale_previous)
            swapped = True
            log.info("revision: alias now → %s (previous %s retained)", target, old)

        finally:
            if not swapped:
                try:
                    await store.drop_collection(target)

                except Exception as e:  # noqa: BLE001 - never mask the original outcome
                    log.error("revision: cannot drop aborted build %s: %r", target, e)

        await self._after_swap()


    async def _after_swap(self) -> None:
        """A revision from its alias swap on — also how a process finishes one that
        stopped here: nothing is needed but the collection now serving."""
        self._alias_moved = True

        await self._update(phase="syncing")

        if not await self.coordinator.drain(self.drain_timeout):
            log.warning("revision: enrolls that may be writing into the replaced collection still running after %ss", self.drain_timeout)

        self._conclude(await self.reconciler.reconcile())


    async def _rollback(self, abandoned: str, restored: str) -> None:
        store = self.store

        # Published before the repoint: what it takes to finish the job from there on.
        await self._update(collection=restored, abandoned=abandoned, phase="repointing")

        if not await self.coordinator.owns_revision():
            self._finish("failed", error="the job was lost (this process's lease expired); alias not repointed")

            return

        await store.rollback_alias(restored)
        log.warning("rollback: alias now → %s; dropping %s once the enrolls in flight are done", restored, abandoned)

        await self._after_repoint(abandoned)


    async def _after_repoint(self, abandoned: str) -> None:
        """A rollback from its alias repoint on — also how a process finishes one that
        stopped here."""
        self._alias_moved = True

        await self._update(phase="syncing")

        if not await self.coordinator.drain(self.drain_timeout):
            log.warning("rollback: enrolls that may be writing into %s still running after %ss", abandoned, self.drain_timeout)

        await self.store.drop_collection(abandoned)

        # What was enrolled since the restored collection stopped serving exists only in
        # the dropped one — and in the tiler.
        self._conclude(await self.reconciler.reconcile())


    async def _resumable_orphan(self) -> dict | None:
        """The status of a job nobody is running that had moved the alias already — the
        serving collection is the one it was moving the alias to; None otherwise."""
        orphan = await self.coordinator.orphaned_job()

        if orphan is None or orphan.get("collection") != await self.store.serving_physical():
            return None

        return orphan


    def _conclude(self, last: Pass) -> None:
        """Close a job whose alias has moved by the pass that followed the move."""
        self.status["synced"] = last.indexed

        metrics.REVISION_DOCS.labels("synced").inc(last.indexed)
        metrics.REVISION_DOCS.labels("sync_failed").inc(len(last.failed))
        log.info("%s: done, %d doc(s) indexed after the alias move", self.status["kind"], last.indexed)

        if last.refused is not None:
            # The alias has moved; the periodic pass goes on from here once it may.
            self._finish("degraded", error=last.refused)

            return

        if last.failed:
            # The alias has moved; these docs stay out of the search until a pass indexes them.
            self._finish("degraded", sync_failed_doc_ids=sorted(last.failed))

            return

        self._finish("succeeded")

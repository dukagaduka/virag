"""Corpus revision: index everything into a fresh collection and blue-green swap it in.

One job at a time across every virag process: a job holds `revision:on` (the
Coordinator) for as long as it runs, and any process answers its status; a second
request gets 409. The job is stopped when the lock cannot be kept, and after a process
that died the next request begins anew once its lock ran out.

A revision is reconcile (`Reconciler.reconcile`) given another collection:

  1. Resolve the serving collection, drop any leftover target, create `<serving>__vN+1`
     and stamp it with what it is built from: the tiler's render_version and this
     process's retriever (`Binding.stamp`).
  2. Reconcile passes over it, until one finds nothing to do: the first fills the empty
     collection with every document the tiler can serve, the next ones add what the
     tiler took meanwhile — less each time. At most `BUILD_PASSES` of them: under a
     steady stream of enrolls the build is swapped in as it is, and step 4 closes the
     rest. Docs still failing abort the job without a swap — the old collection keeps
     serving.
  3. Check the job is still this process's and the tiler still renders what the build
     was made from, then swap the alias. The replaced collection is retained as the
     rollback target; whoever takes a document from now on writes into the new one.
  4. A reconcile pass over the collection now serving: whatever was enrolled into the
     old one since the build's last pass is in the tiler and not here, and is indexed.
     An enroll still in flight at the swap needs no waiting for: when it is done it finds
     the alias moved and indexes its document into the new collection itself
     (`Enroller`).

A job is all or nothing up to its alias move: one that stops before it — its process
died or was shut down, a backend failed it — leaves the serving collection as it was,
its build is dropped, and the next request starts from scratch. After the move there is
nothing left that only the job could do: the pass of step 4 is the same one the
reconcile leader runs on its interval and every process runs when it starts. A job that
stops there ends `degraded` — the alias has moved, the collection may lack a few
documents until that pass.

A collection is bound to the render_version its tiles were embedded from (collection
metadata; every point carries it too, and chat refuses a tile the tiler now renders by
another one): a revision starts only while the tiler is serving, and aborts without a
swap if the tiler's render_version changed meanwhile. It is how virag follows a new
tiler render (by POST /revision, or at startup with VIRAG_REVISION_ON_RENDER_MISMATCH).

A collection is bound as well to the retriever that embedded it, by its signature
(`Binding`): a revision is how a collection another retriever built is replaced, and so
how a new retriever model is rolled out.

A rollback repoints the alias to the retained collection, runs a reconcile pass over it
— what was enrolled, or deleted, since it stopped serving — then waits (up to
VIRAG_REVISION_DRAIN_TIMEOUT_SEC) for the enrolls that were in flight at the repoint and
drops the abandoned collection: one of them may still be writing into it, and must not
lose it mid-write. It is refused when the retained collection was embedded from another
render_version than the tiler's, or by another retriever than the one configured now.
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

    # Reconcile passes over a build before it is swapped in as it is: the first fills it,
    # each next one adds what the tiler took during the one before.
    BUILD_PASSES = 5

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

        # Whether this process's job has moved the alias: a job that stops before is
        # failed, one that stops after is degraded.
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
            abandoned_collection, restored_collection = await self.store.resolve()
            if restored_collection is None:
                raise conflict("No previous collection to roll back to")

            render_version = await self.tiler.render_version()
            meta = await self.store.get_collection_metadata(collection=restored_collection)

            if meta.get("render_version") != render_version:
                raise conflict(
                    f"Previous collection {restored_collection} was embedded from "
                    f"render_version {meta.get('render_version')} but the tiler renders "
                    f"{render_version}; chat would answer RENDER_VERSION_MISMATCH",
                )

            if not self.binding.fits(meta):
                raise conflict(
                    f"Previous collection {restored_collection} was built by another retriever "
                    f"({meta.get('retriever_model')}) than the one RETRIEVER_BASE_URL serves now; "
                    f"chat would answer {self.binding.RETRIEVER_MISMATCH}",
                )

            return self._rollback(abandoned_collection, restored_collection)

        return await self._launch("rollback", prepare)


    async def revise_if_stale(self, *, auto: bool) -> None:
        """Startup check: a collection embedded from another render_version than the
        tiler's answers chat with 409 RENDER_VERSION_MISMATCH until it is rebuilt. With
        `auto` (VIRAG_REVISION_ON_RENDER_MISMATCH) the rebuild starts right here, unless
        another process already runs it; otherwise the mismatch is logged and left to
        POST /revision."""
        render_version = await self.tiler.render_version()
        collection_version = (await self.store.get_collection_metadata()).get("render_version")

        if collection_version == render_version:
            return

        log.warning(
            "render_version mismatch: the collection was embedded from %s but the tiler "
            "renders %s; chat answers RENDER_VERSION_MISMATCH until it is rebuilt (%s)",
            collection_version,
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


    async def close(self) -> None:
        """Cancel this process's job on shutdown: failed if it had not moved the alias —
        the next revision rebuilds from scratch — degraded if it had."""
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

        self._task = asyncio.create_task(self._run_guarded(job))

        return self.status


    async def _run_guarded(self, job) -> None:
        """Run a job and record its outcome; a failure never escapes the task. A job
        that stops before its alias move is failed and has changed nothing; one that
        stops after is degraded — the alias stays moved, and what the collection now
        serving may lack is the next reconcile pass's to index."""
        self._alias_moved = False
        kind = self.status["kind"]
        metrics.REVISION_RUNNING.labels(kind).set(1)

        try:
            # Stopped (LockLost) when the job cannot be kept: Valkey has not answered for too long.
            async with self.coordinator.revising():
                await job

        except asyncio.CancelledError:
            self._finish("degraded" if self._alias_moved else "failed", error="cancelled (shutdown)")
            raise

        except Exception as e:  # noqa: BLE001 - surfaced through the status, not the loop
            log.exception("%s failed", self.status["kind"])
            self._finish("degraded" if self._alias_moved else "failed", error=repr(e))

        finally:
            metrics.REVISION_RUNNING.labels(kind).set(0)
            metrics.REVISION_JOBS.labels(kind, self.status["state"]).inc()

            try:
                await self.coordinator.set_status(self.status)

            except Exception as e:  # noqa: BLE001 - the job's own outcome is already logged
                log.error("%s: cannot publish the outcome: %r", self.status["kind"], e)

            await self.coordinator.release_revision()


    async def _update(self, **fields) -> None:
        """Record progress and publish it."""
        self.status.update(fields)
        await self.coordinator.set_status(self.status)


    def _finish(self, state: str, **fields) -> None:
        self.status.update(fields, state=state, finished_at=int(time.time()))


    async def _revise(self, render_version: str) -> None:
        store = self.store

        old_collection, stale_previous = await store.resolve()

        target = await store.create_revision_collection(old_collection)

        # What the build is made from, whatever the collection it replaces was.
        await store.set_collection_metadata({"render_version": render_version, **self.binding.stamp()}, collection=target)
        await self._update(collection=target, render_version=render_version, phase="building")
        log.info("revision: building %s from render_version %s", target, render_version)

        swapped = False

        try:
            # Until a pass finds nothing to do: what was enrolled while one ran is in the
            # tiler by the next. Bounded — under a steady stream of enrolls the build is
            # swapped in as it is, and the pass after the swap closes the rest.
            reembedded = 0

            for _ in range(self.BUILD_PASSES):
                last_pass = await self.reconciler.reconcile(collection=target)
                reembedded += last_pass.indexed

                await self._update(total=last_pass.listed, skipped=last_pass.listed - last_pass.wanted, reembedded=reembedded)

                if last_pass.refusal is not None or last_pass.settled:
                    break

            if last_pass.refusal is not None:
                # Not the collection the job set out to build any more — the tiler's
                # render changed, or the retriever.
                self._finish("failed", error=f"{last_pass.refusal}; alias not swapped")

                return

            failed_doc_ids = last_pass.failed_doc_ids

            # Incomplete or quarantined docs have no servable tiles; leave them for a re-enroll.
            metrics.REVISION_DOCS.labels("skipped").inc(last_pass.listed - last_pass.wanted)
            metrics.REVISION_DOCS.labels("reembedded").inc(reembedded)
            metrics.REVISION_DOCS.labels("reembed_failed").inc(len(failed_doc_ids))

            if failed_doc_ids:
                # A swap would silently drop these docs from search; keep the old one serving.
                self._finish(
                    "failed",
                    error="documents failed to re-embed; alias not swapped",
                    failed_doc_ids=sorted(failed_doc_ids),
                )

                return

            # The vectors must match what the tiler renders now, not when the job began.
            tiler_version = await self.tiler.render_version()
            if tiler_version != render_version:
                self._finish(
                    "failed",
                    error=f"the tiler's render_version changed during the build "
                          f"({render_version} → {tiler_version}); alias not swapped",
                )

                return

            # A process that stalled past its lock may already have been replaced by another.
            if not self.coordinator.owns_revision():
                self._finish("failed", error="the job was lost (its lock ran out); alias not swapped")

                return

            await store.swap_alias(target, old_collection, stale_previous)
            swapped = True
            log.info("revision: alias now → %s (previous %s retained)", target, old_collection)

        finally:
            if not swapped:
                await self._drop_build(target)

        # From here the job cannot fail, only fall short: the alias has moved.
        self._alias_moved = True
        await self._update(phase="syncing")

        # What was enrolled into the replaced collection since the build's last pass. An
        # enroll still in flight follows the alias by itself when it is done.
        self._conclude(await self.reconciler.reconcile())


    async def _drop_build(self, target: str) -> None:
        """Drop the build of a job that ends without the alias moved — while the job is
        still this process's, which a job stopped in time is. One whose lock ran out
        under a stalled process may have been followed by another already, and that one
        builds under the same name: the build is not this job's to drop. What is left
        then, the next revision drops as it starts."""
        try:
            if self.coordinator.owns_revision():
                await self.store.drop_collection(target)

            else:
                log.warning("revision: the job was lost; its build %s is left to the job that came after, or to the next revision", target)

        except Exception as e:  # noqa: BLE001 - never mask the original outcome
            log.error("revision: cannot drop aborted build %s: %r", target, e)


    async def _rollback(self, abandoned_collection: str, restored_collection: str) -> None:
        store = self.store

        await self._update(collection=restored_collection, abandoned=abandoned_collection, phase="repointing")

        if not self.coordinator.owns_revision():
            self._finish("failed", error="the job was lost (its lock ran out); alias not repointed")

            return

        await store.rollback_alias(restored_collection)
        log.warning("rollback: alias now → %s; dropping %s once the enrolls in flight are done", restored_collection, abandoned_collection)

        self._alias_moved = True
        await self._update(phase="syncing")

        # What was enrolled since the restored collection stopped serving exists only in
        # the abandoned one — and in the tiler.
        last_pass = await self.reconciler.reconcile()

        # An enroll in flight at the repoint may still be writing into the abandoned
        # collection: it must not lose it mid-write. Done, it follows the alias by itself.
        if not await self.coordinator.drain(self.drain_timeout):
            log.warning("rollback: enrolls that may be writing into %s still running after %ss", abandoned_collection, self.drain_timeout)

        await store.drop_collection(abandoned_collection)

        self._conclude(last_pass)


    def _conclude(self, last_pass: Pass) -> None:
        """Close a job whose alias has moved by the pass that followed the move."""
        self.status["synced"] = last_pass.indexed

        metrics.REVISION_DOCS.labels("synced").inc(last_pass.indexed)
        metrics.REVISION_DOCS.labels("sync_failed").inc(len(last_pass.failed_doc_ids))
        log.info("%s: done, %d doc(s) indexed after the alias move", self.status["kind"], last_pass.indexed)

        if last_pass.refusal is not None:
            # The alias has moved; the periodic pass goes on from here once it may.
            self._finish("degraded", error=last_pass.refusal)

            return

        if last_pass.failed_doc_ids:
            # The alias has moved; these docs stay out of the search until a pass indexes them.
            self._finish("degraded", sync_failed_doc_ids=sorted(last_pass.failed_doc_ids))

            return

        self._finish("succeeded")

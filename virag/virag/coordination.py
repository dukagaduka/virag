"""Coordination of virag processes through Valkey: who enrolls which document, who
runs the revision, who leads reconcile.

A lock is one key: its name says what is locked, its value is the token of the process
that took it, and it has a TTL (`VIRAG_LOCK_TTL_SEC`). It is taken with SET NX; the
process renews what it holds every quarter of the TTL with SET IFEQ <own token> — only
while the key is still its own, so a lock that ran out never comes back; it is released
with DELIFEQ <own token>. A process that dies releases nothing, and has nothing taken
from it: its locks run out by themselves.

Work runs under its lock and does not outlive it. A process knows by its own clock
until when a lock is its own for sure: the TTL after the last renewal Valkey answered.
Work whose lock went unrenewed for four fifths of the TTL — Valkey does not answer — is
stopped there (`LockLost`, a 503), while the lock still holds, so that what the work
began is cleaned up under it: an enroll drops the points it wrote, a revision its
build. A lock found gone or another's at a renewal, or past its time when the process
looks — the process stalled for longer than the TTL — stops its work at once, and that
work cleans nothing up: what it would touch may be another's by now.

Keys (under VALKEY_PREFIX):

  enroll:<doc_id>     the process writing this document's points
  revision:on         the process running a revision or rollback
  reconcile:on        the reconcile leader
  revision:status     the job status, with its owner (no TTL)

Nothing here is the record of anything: what is indexed is read from Qdrant, what there
is to index from the tiler. Losing every key loses no work, only who was doing it.

Collections are not coordinated here: Qdrant's serving alias is the one atomic pointer
to the serving collection, and it is resolved afresh wherever it matters.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Iterable

from virag import metrics
from virag.clients.qdrant_store import QdrantStore
from virag.clients.valkey_store import ValkeyStore
from virag.errors import ApiError


log = logging.getLogger("virag.coordination")


REVISION_ON      = "revision:on"
REVISION_STATUS  = "revision:status"
RECONCILE_ON     = "reconcile:on"


class EnrollInProgress(ApiError):
    """The document is held by another enroll, in this process or in any other."""

    def __init__(self, doc_id: str) -> None:

        super().__init__(
            status_code=409,
            message=f"doc_id {doc_id} is being enrolled by another request; retry once it is done",
            details={"doc_id": doc_id},
            code="ENROLL_IN_PROGRESS",
        )


class LockLost(ApiError):
    """Work was stopped: the lock it ran under could not be kept."""

    def __init__(self, what: str, why: str) -> None:

        super().__init__(status_code=503, message=f"Stopped, nothing of it is kept: {why} ({what})")


@dataclass(slots=True, eq=False)
class Hold:
    """What one piece of work holds: the names of its locks, until when they are this
    process's for sure, and the deadline of the work running under them."""

    names: frozenset[str]
    until: float                                # by the loop's clock
    watch: asyncio.Timeout | None = None        # while work runs under them
    lost: bool = False                          # found gone or another's at a renewal


class Coordinator:
    """What this process holds cluster-wide, and every rule built on it."""

    # How often drain looks at the documents it waits for.
    DRAIN_POLL_SEC = 0.5

    # Parts of the TTL. What is held is renewed every quarter of it; work whose lock
    # went unrenewed for four fifths of it is stopped — three renewals were tried by
    # then, and a fifth is left to clean up while the lock still holds.
    RENEW_EVERY = 1 / 4
    STOP_AFTER  = 4 / 5


    def __init__(self, valkey: ValkeyStore, store: QdrantStore, *, lock_ttl_sec: float):

        self.valkey = valkey
        self.store  = store
        self.ttl    = lock_ttl_sec

        # This process, as the others know it: the value of every lock it takes.
        self.token = uuid.uuid4().hex
        self.identity = {
            "token": self.token,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": int(time.time()),
        }

        # What this process holds now: lock name → what it was taken with.
        self._holds: dict[str, Hold] = {}


    # ------------------------------------------------------------------ #
    # keeping what is held
    # ------------------------------------------------------------------ #
    async def keep(self) -> None:
        """Renew what this process holds, every quarter of the TTL, until cancelled."""
        log.info("locks: this process is %s (%s/%s); what it holds runs out %gs after its last renewal",
                 self.token, self.identity["host"], self.identity["pid"], self.ttl)

        while True:
            await asyncio.sleep(self.ttl * self.RENEW_EVERY)
            await self._renew()


    async def close(self) -> None:
        """Release what is still held — the reconcile lead — so nobody waits out the TTL."""
        for hold in self._all_holds():
            await self._release(hold)


    # ------------------------------------------------------------------ #
    # documents being enrolled
    # ------------------------------------------------------------------ #
    @asynccontextmanager
    async def enrolling(self, doc_id: str):
        """Hold a document for the whole write of its points, from `begin` to the commit
        or the rollback: nobody else writes or deletes them meanwhile, and a second
        enroll of it is refused (EnrollInProgress). Yields the collection the serving
        alias resolves to now, so every write and the rollback delete go there and the
        document lands in one collection whole. The body is stopped (LockLost) when the
        document cannot be kept.

        The document is held before the alias is resolved; an enroll that finds the alias
        moved when it is done indexes its document into the collection then serving."""
        hold = await self._take([self._enroll_key(doc_id)])

        if not hold.names:
            raise EnrollInProgress(doc_id)

        try:
            async with self._under(hold):
                yield await self.store.serving_physical()

        finally:
            await self._release(hold)


    @asynccontextmanager
    async def holding(self, doc_ids: Iterable[str]):
        """Hold many documents at once, as `enrolling` holds one: for a reconcile pass,
        which writes or deletes the points of a whole batch of them. Yields the ones it
        took; a document held already — its enroll is running — is left out, and is
        that enroll's to finish. The body is stopped (LockLost) when they cannot be kept."""
        hold = await self._take([self._enroll_key(doc_id) for doc_id in doc_ids])

        try:
            async with self._under(hold):
                yield {name.removeprefix(self._enroll_key("")) for name in hold.names}

        finally:
            await self._release(hold)


    def holds_enroll(self, doc_id: str) -> bool:
        """Before the rollback delete: the document is still this process's."""
        return self._is_held(self._enroll_key(doc_id))


    async def enrolling_now(self) -> dict[str, str]:
        """doc_id → the token of the process enrolling it, across the cluster."""
        names = await self.valkey.names(self._enroll_key("*"))
        holders = await self.valkey.get_each(names)

        return {
            name.removeprefix(self._enroll_key("")): holder
            for name, holder in zip(names, holders) if holder is not None
        }


    async def drain(self, timeout: float) -> bool:
        """Wait for every enroll in flight right now to end — called after a rollback's
        repoint, before the abandoned collection is dropped: one of them may still be
        writing into it, while whoever takes a document from now on resolves the restored
        one. False if the timeout ran out first."""
        enrolls_in_flight = await self.enrolling_now()

        def busy(enrolls_now: dict[str, str]) -> bool:
            return any(enrolls_now.get(doc_id) == holder for doc_id, holder in enrolls_in_flight.items())

        try:
            async with asyncio.timeout(timeout):
                while busy(await self.enrolling_now()):
                    await asyncio.sleep(self.DRAIN_POLL_SEC)

        except TimeoutError:
            return False

        return True


    # ------------------------------------------------------------------ #
    # the revision / rollback job
    # ------------------------------------------------------------------ #
    async def acquire_revision(self) -> dict | None:
        """Take `revision:on` for a job of this process. None once taken; otherwise the
        status of the job holding it."""
        if (await self._take([REVISION_ON])).names:
            return None

        return await self.get_status()


    @asynccontextmanager
    async def revising(self):
        """Run the job in the body under `revision:on`, taken with `acquire_revision`:
        it is stopped (LockLost) when the job cannot be kept."""
        hold = self._holds.get(REVISION_ON)

        if hold is None:
            raise LockLost(REVISION_ON, "the job is not this process's")

        async with self._under(hold):
            yield


    def owns_revision(self) -> bool:
        """Before the alias is moved or a collection dropped: the job is still this process's."""
        return self._is_held(REVISION_ON)


    async def release_revision(self) -> None:
        """Release `revision:on` if this process holds it."""
        hold = self._holds.get(REVISION_ON)

        if hold is not None:
            await self._release(hold)


    async def set_status(self, status: dict) -> None:
        """Publish the job status — only while the job is still this process's, so one
        that lost it never overwrites the status of the job that came after."""
        if self.owns_revision():
            await self.valkey.set_json(REVISION_STATUS, status)


    async def get_status(self) -> dict:
        """The current or last job's status, from any process. A running job whose owner
        no longer holds `revision:on` ended without saying so — its process died, or
        could not reach Valkey: failed if the alias had not moved — nothing changed;
        degraded if it had — the collection it was moving the alias to serves, and the
        reconcile pass indexes what it may lack."""
        status = await self.valkey.get_json(REVISION_STATUS) or {"state": "idle"}
        owner = status.get("owner") or {}

        if status.get("state") == "running" and owner.get("token") and await self.valkey.get(REVISION_ON) != owner["token"]:
            lost = f"owner lost ({owner.get('host')}/{owner.get('pid')})"

            if status.get("collection") == await self.store.serving_physical():
                return {**status, "state": "degraded", "error": f"{lost} after the alias move"}

            return {**status, "state": "failed", "error": lost}

        return status


    # ------------------------------------------------------------------ #
    # reconcile
    # ------------------------------------------------------------------ #
    async def lead_reconcile(self) -> bool:
        """Whether this process runs the reconcile pass: it leads already, or takes the
        free lead. The lead is held while the leader lives and Valkey answers it."""
        hold = self._holds.get(RECONCILE_ON)

        if hold is not None:
            if self._valid(hold):
                return True

            # Ran out while Valkey was away: taken anew, like anybody would.
            self._forget(hold)

        return bool((await self._take([RECONCILE_ON])).names)


    # ------------------------------------------------------------------ #
    # internals: taking, keeping, releasing
    # ------------------------------------------------------------------ #
    async def _take(self, names: Iterable[str]) -> Hold:
        """Take the locks of `names` that are free. What comes back holds the ones taken
        — none, when every one of them is held, by this process or by another."""
        free_names = [name for name in names if name not in self._holds]
        asked_at = self._now()

        was_taken = await self.valkey.set_nx_each(free_names, self.token, self.ttl)

        hold = Hold(frozenset(name for name, ok in zip(free_names, was_taken) if ok), asked_at + self.ttl)

        for name in hold.names:
            self._holds[name] = hold

        return hold


    async def _release(self, hold: Hold) -> None:
        """Let go of what is held. Never raises: a lock Valkey cannot be told to drop
        runs out by itself."""
        try:
            # Past its time it is nobody's to delete: the name may be held anew by now —
            # by this very process too, under the same token.
            if self._valid(hold):
                await self.valkey.delete_ifeq_each(sorted(hold.names), self.token)

        except ApiError as e:
            log.warning("%s: cannot release (%s); it runs out by itself within %gs", self._said(hold), e.message, self.ttl)

        finally:
            self._forget(hold)


    async def _renew(self) -> None:
        """One round of renewals: everything held, in one round trip. Never raises."""
        renewed_holds = [hold for hold in self._all_holds() if not hold.lost]
        names = sorted(name for hold in renewed_holds for name in hold.names)

        if not names:
            return

        asked_at = self._now()

        try:
            kept_by_name = dict(zip(names, await self.valkey.set_ifeq_each(names, self.token, self.token, self.ttl)))

        except ApiError as e:
            metrics.LOCK_RENEW_FAILURES.inc()
            log.warning("locks: cannot renew (%s); the work under them is stopped unless Valkey answers in time", e.message)

            return

        for hold in renewed_holds:
            if any(self._holds.get(name) is not hold for name in hold.names):
                continue                                        # released meanwhile

            if all(kept_by_name[name] for name in hold.names):
                hold.until = asked_at + self.ttl

            else:
                hold.lost = True
                log.error("%s: no longer this process's — it ran out, or was removed; the work under it is stopped", self._said(hold))

            self._rewatch(hold)


    @asynccontextmanager
    async def _under(self, hold: Hold):
        """Run the body under what is held. It is stopped when that cannot be kept: the
        body is cancelled where it waits, what it cleans up on the way out runs, and
        LockLost is raised in its place."""
        try:
            async with asyncio.timeout_at(self._deadline(hold)) as hold.watch:
                yield

        except TimeoutError:
            if not hold.watch.expired():
                raise                                           # a deadline of the body's own

            metrics.LOCKS_LOST.inc()

            if self._valid(hold):
                raise LockLost(self._said(hold), f"Valkey has not answered for {self.ttl * self.STOP_AFTER:g} s") from None

            raise LockLost(self._said(hold), "its lock ran out under this process") from None

        finally:
            hold.watch = None


    def _rewatch(self, hold: Hold) -> None:
        """Move the deadline of the work under `hold` to where its locks now allow."""
        if hold.watch is not None and not hold.watch.expired():
            hold.watch.reschedule(self._deadline(hold))


    def _deadline(self, hold: Hold) -> float:
        """When the work under `hold` is stopped, unless a renewal comes first."""
        if hold.lost:
            return self._now()

        return hold.until - self.ttl * (1 - self.STOP_AFTER)


    def _is_held(self, name: str) -> bool:
        hold = self._holds.get(name)

        return hold is not None and self._valid(hold)


    def _valid(self, hold: Hold) -> bool:
        """The locks are this process's for sure: nobody may have taken them."""
        return not hold.lost and self._now() < hold.until


    def _forget(self, hold: Hold) -> None:
        for name in hold.names:
            if self._holds.get(name) is hold:
                del self._holds[name]


    def _all_holds(self) -> list[Hold]:
        """Everything held, each piece of work's once."""
        return list({id(hold): hold for hold in self._holds.values()}.values())


    @staticmethod
    def _said(hold: Hold) -> str:
        """What is held, for a log line or an error."""
        names = sorted(hold.names)

        return names[0] if len(names) == 1 else f"{names[0]} and {len(names) - 1} more"


    @staticmethod
    def _now() -> float:
        return asyncio.get_running_loop().time()


    @staticmethod
    def _enroll_key(doc_id: str) -> str:
        return f"enroll:{doc_id}"

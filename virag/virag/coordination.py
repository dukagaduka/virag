"""Coordination of virag processes through Valkey: who is alive, who enrolls which
document, who runs the revision, who leads reconcile.

Every process holds a lease, `procs:<token>` — the only key with a TTL. It renews it
every ttl/3 with SET XX (only while it still exists), so an expired lease never comes
back: a dead token stays dead. A process that finds its own lease gone — Valkey was
away, or the process stalled, longer than the TTL — goes on under a new token: what it
held under the old one is the others' to take, and it no longer counts it its own.

Whatever a process holds is one key: its name says what is held, its value is the
holder's token, and it has no TTL of its own. It is taken with SET NX; once the
holder's lease is gone it is free, and is taken over with SET IFEQ <dead token>, so of
two processes racing for it exactly one wins; it is released with DELIFEQ <own token>.

Keys (under VALKEY_PREFIX):

  procs:<token>       the lease: {host, pid, started_at}, TTL VIRAG_PROCESS_TTL_SEC
  enroll:<doc_id>     held by the process writing this document's points
  revision:on         held by the process running a revision or rollback
  reconcile:on        held by the reconcile leader
  revision:status     the job status, with its owner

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


class Coordinator:
    """This process's lease, and every cluster-wide rule built on leases."""

    # How often drain looks at the documents it waits for.
    DRAIN_POLL_SEC = 0.5


    def __init__(self, valkey: ValkeyStore, store: QdrantStore, *, process_ttl_sec: int):

        self.valkey = valkey
        self.store  = store
        self.ttl    = process_ttl_sec

        self.token = ""
        self.identity: dict = {}

        # What this process holds: name → the token it took it with. A process whose
        # lease expired has a new token; this is how it still knows which keys are its
        # own to let go of — it no longer holds them (`_holds`), but nobody else should
        # have to find them dead.
        self._taken: dict[str, str] = {}

        # What it is done with and could not release, Valkey being away, likewise.
        self._unreleased: dict[str, str] = {}

        self._new_token()


    # ------------------------------------------------------------------ #
    # this process's lease
    # ------------------------------------------------------------------ #
    async def register(self) -> None:
        """Take this process's lease (a fresh token, so it cannot exist yet)."""
        await self.valkey.set_ttl(self._lease_key(self.token), self.identity, self.ttl, nx=True)
        log.info("lease: %s (%s/%s)", self.token, self.identity["host"], self.identity["pid"])


    async def heartbeat(self) -> None:
        """Renew the lease every ttl/3 until cancelled.

        A lease found expired means the other processes already count this one dead and
        may have taken what it held. The process does not stop for that — an outage of
        Valkey longer than the TTL would stop every process at once, and none of them
        needs Valkey to answer a chat. It takes a lease under a new token instead: what
        it held under the old one it holds no more (`_holds`), so a job of its own fails
        at its next fencing check and a rollback of its own enroll deletes nothing.
        """
        expired = None                                          # the token found gone, until a new lease is taken

        while True:
            await asyncio.sleep(self.ttl / 3)

            try:
                # Valkey answers again: let go of what was done with while it did not.
                await self._release_late()

                if expired is None:
                    if await self.valkey.set_ttl(self._lease_key(self.token), self.identity, self.ttl, xx=True):
                        continue

                    expired = self.token
                    self._new_token()

                await self.register()

            except ApiError as e:
                metrics.LEASE_RENEW_FAILURES.inc()
                log.warning("lease: cannot renew (%s); retrying", e.message)
                continue

            metrics.LEASES_LOST.inc()
            log.warning(
                "lease: %s expired — Valkey was away, or this process stalled, for more than %ss. The other "
                "processes count it dead and may have taken what it held; going on under %s",
                expired, self.ttl, self.token,
            )
            expired = None


    async def close(self) -> None:
        """Hand back the reconcile lead and the lease, so the others need not wait out the TTL."""
        try:
            await self._release(RECONCILE_ON)
            await self.valkey.delete(self._lease_key(self.token))

        except ApiError as e:
            log.warning("lease: cannot release (%s); it expires in %ss", e.message, self.ttl)


    # ------------------------------------------------------------------ #
    # documents being enrolled
    # ------------------------------------------------------------------ #
    @asynccontextmanager
    async def enrolling(self, doc_id: str):
        """Hold a document for the whole write of its points, from `begin` to the commit
        or the rollback: nobody else writes or deletes them meanwhile, and a second
        enroll of it is refused (EnrollInProgress). Yields the collection the serving
        alias resolves to now, so every write and the rollback delete go there and the
        document lands in one collection whole.

        The document is held before the alias is resolved; an enroll that finds the alias
        moved when it is done indexes its document into the collection then serving."""
        name = self._enroll_key(doc_id)

        if await self._take(name) is not None:
            raise EnrollInProgress(doc_id)

        try:
            yield await self.store.serving_physical()

        finally:
            try:
                await self._release(name)

            except ApiError as e:  # never mask the write's own outcome
                log.error("enroll: cannot release doc_id=%s (%s); it is released once Valkey answers", doc_id, e.message)


    @asynccontextmanager
    async def holding(self, doc_ids: Iterable[str]):
        """Hold many documents at once, as `enrolling` holds one: for a reconcile pass,
        which writes or deletes the points of a whole batch of them. Yields the ones it
        took; a document a live process holds — its enroll is running — is left out, and
        is that enroll's to finish."""
        taken: set[str] = set()

        try:
            for doc_id in doc_ids:
                if await self._take(self._enroll_key(doc_id)) is None:
                    taken.add(doc_id)

            yield taken

        finally:
            for doc_id in taken:
                try:
                    await self._release(self._enroll_key(doc_id))

                except ApiError as e:  # never mask the pass's own outcome
                    log.error("reconcile: cannot release doc_id=%s (%s); it is released once Valkey answers", doc_id, e.message)


    async def holds_enroll(self, doc_id: str) -> bool:
        """Fencing before the rollback delete: the document is still this process's."""
        return await self._holds(self._enroll_key(doc_id))


    async def enrolling_now(self) -> dict[str, str]:
        """doc_id → the token of the live process enrolling it, across the cluster; what
        dead processes held is dropped on the way."""
        names = await self.valkey.names(self._enroll_key("*"))
        held = {name: holder for name, holder in zip(names, await self.valkey.get_each(names)) if holder is not None}
        alive = await self._alive(held.values())

        for name, holder in held.items():
            if not alive[holder]:
                await self.valkey.delete_ifeq(name, holder)

        return {name.removeprefix(self._enroll_key("")): holder for name, holder in held.items() if alive[holder]}


    async def drain(self, timeout: float) -> bool:
        """Wait for every enroll in flight right now to end — called after a rollback's
        repoint, before the abandoned collection is dropped: one of them may still be
        writing into it, while whoever takes a document from now on resolves the restored
        one. False if the timeout ran out first."""
        waited = await self.enrolling_now()

        def busy(now: dict[str, str]) -> bool:
            return any(now.get(doc_id) == holder for doc_id, holder in waited.items())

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
        """Take `revision:on` for a job of this process — free, or held by a dead process
        (taken over). None once taken; otherwise the status of the live job holding it."""
        if await self._take(REVISION_ON) is None:
            return None

        return await self.get_status()


    async def owns_revision(self) -> bool:
        """Fencing before an irreversible step: the job is still this process's."""
        return await self._holds(REVISION_ON)


    async def release_revision(self) -> None:
        """Release `revision:on` if this process still holds it."""
        await self._release(REVISION_ON)


    async def set_status(self, status: dict) -> None:
        """Publish the job status — only while this process still holds the job, so one
        that lost it never overwrites the status of the job that took over."""
        if await self.valkey.get(REVISION_ON) == self.token:
            await self.valkey.set_json(REVISION_STATUS, status)


    async def get_status(self) -> dict:
        """The current or last job's status, from any process. A running job whose
        owner's lease is gone ended with its process: failed if the alias had not moved
        — nothing changed; degraded if it had — the collection it was moving the alias
        to serves, and the reconcile pass indexes what it may lack."""
        status = await self.valkey.get_json(REVISION_STATUS) or {"state": "idle"}
        owner = status.get("owner") or {}

        if status.get("state") == "running" and owner.get("token") and await self._owner_dead(owner["token"]):
            lost = f"owner lost ({owner.get('host')}/{owner.get('pid')})"

            if status.get("collection") == await self.store.serving_physical():
                return {**status, "state": "degraded", "error": f"{lost} after the alias move"}

            return {**status, "state": "failed", "error": lost}

        return status


    # ------------------------------------------------------------------ #
    # reconcile
    # ------------------------------------------------------------------ #
    async def lead_reconcile(self) -> bool:
        """Whether this process runs the reconcile pass: it leads already, takes the free
        lead, or takes it over from a dead leader. The lead is held while the leader lives."""
        return await self._take(RECONCILE_ON) in (None, self.token)


    # ------------------------------------------------------------------ #
    # internals: what a process holds, and whether its holder is alive
    # ------------------------------------------------------------------ #
    async def _take(self, name: str) -> str | None:
        """Take `name` for this process — free, or held by a dead process (taken over).
        None once taken; otherwise the token of the live process holding it, which may
        be this one."""
        token = self.token

        while True:
            if await self.valkey.set_nx(name, token):
                self._taken[name] = token

                return None

            holder = await self.valkey.get(name)
            if holder is None:
                continue                                        # released meanwhile

            if not await self._owner_dead(holder):
                return holder

            if await self.valkey.set_ifeq(name, token, holder):
                self._taken[name] = token
                log.warning("%s: taken over from dead process %s", name, holder)

                return None
            # Another process took it over first: the next round reads its token.


    async def _holds(self, name: str) -> bool:
        """Fencing before an irreversible step: this process still holds `name` and its
        lease has not expired — nobody may have taken `name` over."""
        return (
            await self.valkey.get(name) == self.token
            and await self.valkey.exists(self._lease_key(self.token))
        )


    async def _release(self, name: str) -> None:
        """Release `name` if it is still held under the token this process took it with —
        which is not its token of today when its lease expired in between: the key is
        then let go of all the same, unless another process has taken it over. When
        Valkey cannot be told so right now, the heartbeat tells it as soon as it answers
        (`_release_late`): a process that goes on living must not go on holding what it
        is done with."""
        token = self._taken.pop(name, self.token)

        try:
            await self.valkey.delete_ifeq(name, token)

        except ApiError:
            self._unreleased[name] = token
            raise


    async def _release_late(self) -> None:
        """Release what could not be released when it was done with, each under the
        token it was taken with."""
        for name, token in list(self._unreleased.items()):
            await self.valkey.delete_ifeq(name, token)
            del self._unreleased[name]

            log.warning("%s: released late, Valkey was away when it was done with", name)


    async def _alive(self, tokens: Iterable[str]) -> dict[str, bool]:
        tokens = sorted(set(tokens))
        found = await self.valkey.exists_each(self._lease_key(token) for token in tokens)

        return dict(zip(tokens, found))


    async def _owner_dead(self, token: str) -> bool:
        return not (await self._alive([token]))[token]


    def _new_token(self) -> None:
        """A token nobody has seen: this process as the others are to know it from now on."""
        self.token = uuid.uuid4().hex
        self.identity = {
            "token": self.token,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": int(time.time()),
        }


    @staticmethod
    def _lease_key(token: str) -> str:
        return f"procs:{token}"


    @staticmethod
    def _enroll_key(doc_id: str) -> str:
        return f"enroll:{doc_id}"

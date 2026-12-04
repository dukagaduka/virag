"""Readiness: whether this process can answer a question right now — asked of its
backends, not assumed.

`GET /ready` used to say only that the clients had been made, which is true of every
process that has started. It asks now: each backend gets the cheapest call that proves
it is there and takes this process's requests — the alias in Qdrant, the tiler's
`/readyz`, `/models` of the retriever, the VLM and the reranker, a PING to Valkey.

A chat with RAG needs Qdrant, the tiler, the retriever and the VLM: one of them away,
and the process is not ready (503). The others are told, and do not decide: without
Valkey a process still answers chats (only enrolls and jobs need it), the reranker is
optional by design, and a collection another retriever built is a state to get out of
through this very process (`POST /revision`) — a balancer that stopped sending to it
could not.

Probes come often and from several places, so the backends are asked at most once in
`FRESH_SEC`, by whoever comes first; the rest get that answer. A backend that does not
answer within `CHECK_TIMEOUT_SEC` is away, whatever its own timeouts are.

The answer names states, not addresses — the route is open. What exactly a backend
said goes to the log, once per change.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from virag.binding import Binding
from virag.clients.qdrant_store import QdrantStore
from virag.clients.reranker_client import RerankerClient
from virag.clients.retriever_client import RetrieverClient
from virag.clients.tiler_client import TilerClient
from virag.clients.valkey_store import ValkeyStore
from virag.clients.vlm_client import VLMClient
from virag.errors import ApiError


log = logging.getLogger("virag.readiness")


class Readiness:
    """What this process's backends answer, looked at when asked and believed for a
    few seconds."""

    # Without any of these no chat with RAG is answered.
    REQUIRED = ("qdrant", "tiler", "retriever", "vlm")

    # How long a backend may take to answer the probe, and how long its answer is believed.
    CHECK_TIMEOUT_SEC = 2.0
    FRESH_SEC = 5.0


    def __init__(
        self,
        store: QdrantStore,
        valkey: ValkeyStore,
        tiler: TilerClient,
        retriever: RetrieverClient,
        vlm: VLMClient,
        reranker: RerankerClient | None,
        binding: Binding,
    ):

        self.store     = store
        self.valkey    = valkey
        self.tiler     = tiler
        self.retriever = retriever
        self.vlm       = vlm
        self.reranker  = reranker
        self.binding   = binding

        self._report: dict | None = None
        self._taken_at = 0.0
        self._looking = asyncio.Lock()

        # What each backend was last logged as: a change is logged, a state is not repeated.
        self._logged: dict[str, str] = {}


    async def report(self) -> dict:
        """`{"status": "ready" | "not ready", "backends": {name: state}, "collection": …}`.
        A state is `ok` or what is wrong, in a word; the reranker may be `off` or
        `resting`. Not older than `FRESH_SEC`."""
        async with self._looking:
            if self._report is None or time.monotonic() - self._taken_at >= self.FRESH_SEC:
                self._report = await self._look()
                self._taken_at = time.monotonic()

            return self._report


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    async def _look(self) -> dict:
        """Ask every backend, all at once."""
        probes: dict[str, Callable[[], Awaitable]] = {
            "qdrant": self.store.serving_physical,
            "tiler": self.tiler.ping,
            "retriever": self.retriever.ping,
            "vlm": self.vlm.ping,
            "valkey": self.valkey.ping,
        }

        if self.reranker is not None:
            probes["reranker"] = self.reranker.ping

        states = await asyncio.gather(*(self._ask(name, probe) for name, probe in probes.items()))
        backends = dict(zip(probes, states))

        if self.reranker is None:
            backends["reranker"] = "off"

        elif backends["reranker"] == "ok" and self.reranker.breaker.resting:
            backends["reranker"] = "resting"

        ready = all(backends[name] == "ok" for name in self.REQUIRED)

        return {
            "status": "ready" if ready else "not ready",
            "backends": backends,
            "collection": "ok" if self.binding.retriever_fits else self.binding.RETRIEVER_MISMATCH,
        }


    async def _ask(self, name: str, probe: Callable[[], Awaitable]) -> str:
        """One backend's state: `ok`, or what is wrong with it in a word."""
        said = ""

        try:
            async with asyncio.timeout(self.CHECK_TIMEOUT_SEC):
                await probe()

            state = "ok"

        except TimeoutError:
            state = "no answer"
            said = f"no answer in {self.CHECK_TIMEOUT_SEC:g} s"

        except ApiError as e:
            state = self._state_of(e)
            said = f"{e.message} | details={e.details}"

        except Exception as e:  # noqa: BLE001 - a probe never fails the route
            state = "failing"
            said = repr(e)

        if self._logged.get(name, "ok") != state:
            self._logged[name] = state

            if state == "ok":
                log.warning("ready: %s answers again", name)
            else:
                log.warning("ready: %s is away (%s): %s", name, state, said)

        return state


    @staticmethod
    def _state_of(e: ApiError) -> str:
        """An upstream's failure in a word: the status it answered with, or that it did not."""
        status = (e.details or {}).get("upstream_status")

        if status is not None:
            return f"answers {status}"

        return "no answer" if e.message.startswith("Timed out") else "unreachable"

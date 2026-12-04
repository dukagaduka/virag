"""Binding: what the serving collection was built from, and whether this process may go
on with it.

A collection carries in its metadata what its vectors came from:

  tiler_volume_id      the tiler volume its tiles were rendered on. The tiler gives each
                       volume a random id at init; a collection of another volume is
                       fatal at startup — a fresh or another volume behind TILER_BASE_URL
                       would make every point look orphaned to reconcile.
  render_version       the tiler's render its tiles were embedded from. A mismatch is
                       not fatal: chat answers RENDER_VERSION_MISMATCH until a revision
                       (RevisionManager.revise_if_stale).
  retriever_signature  the retriever that embedded them — the vectors it gave for a
                       fixed page and a fixed question (RetrieverClient.signature) —
                       and `retriever_model`, its name, for the messages only. The
                       vectors of another retriever do not compare with the stored
                       ones, so until a revision rebuilds the collection nothing is
                       embedded into it and nothing is searched in it: /enroll and a chat
                       with RAG answer 409 RETRIEVER_MISMATCH.

A collection that carries none of it yet is bound on the first start. A reconcile pass
asks again before it touches a collection (`check`): on another volume, another render
or another retriever it touches nothing.
"""

from __future__ import annotations

import base64
import logging

import numpy as np

from virag.clients.qdrant_store import QdrantStore
from virag.clients.retriever_client import RetrieverClient
from virag.clients.tiler_client import TilerClient
from virag.errors import conflict


log = logging.getLogger("virag.binding")


class BindingError(RuntimeError):
    """Fatal: the Qdrant collection belongs to another tiler volume than this tiler's."""


class Binding:
    """The serving collection's binding as this process sees it: enforced at startup,
    asked before anything is embedded into the collection or searched in it."""

    # The code of the 409 while the collection is another retriever's.
    RETRIEVER_MISMATCH = "RETRIEVER_MISMATCH"


    def __init__(
        self,
        store: QdrantStore,
        tiler: TilerClient,
        retriever: RetrieverClient,
        *,
        signature_threshold: float,
    ):

        self.store     = store
        self.tiler     = tiler
        self.retriever = retriever

        # Two signatures farther apart than this (cosine distance) are two retrievers.
        self.signature_threshold = signature_threshold

        # The signature of the retriever this process talks to, taken at startup.
        self.signature: dict[str, list[float]] = {}

        # Whether the serving collection was built by that retriever.
        self.retriever_fits = False


    async def enforce(self) -> str:
        """The startup check. Refuses to run (BindingError) unless the collection was
        embedded from this tiler's volume; binds what a collection does not carry yet;
        finds out whether the collection is this retriever's. Returns the tiler's
        render_version."""
        info = await self.tiler.get_info()
        volume_id = info.get("volume_id")
        tiler_rv = info.get("render_version")

        if not volume_id:
            message = "the tiler reports no volume_id; it is older than this virag"
            log.critical("FATAL: %s", message)

            raise BindingError(message)

        meta = await self.store.get_collection_metadata()
        bound_volume_id = meta.get("tiler_volume_id")

        if bound_volume_id is None:
            await self.store.set_collection_metadata({"tiler_volume_id": volume_id, "render_version": tiler_rv})
            log.info("bound qdrant collection to tiler volume %s, render_version=%s", volume_id, tiler_rv)

        elif bound_volume_id != volume_id:
            message = (
                f"qdrant collection was embedded from tiler volume {bound_volume_id}, but the "
                f"tiler at TILER_BASE_URL serves volume {volume_id}: restore that volume, or "
                f"drop the collection and re-enroll"
            )
            log.critical("FATAL: %s", message)

            raise BindingError(message)

        self.signature = await self.retriever.signature()

        if "retriever_signature" not in meta:
            await self.store.set_collection_metadata(self.stamp())
            log.info("bound qdrant collection to the retriever %s by its signature", self.retriever.model_name)

        self.retriever_fits = self.fits(meta)

        if self._distances(meta):
            log.info(
                "retriever signature: %s from the collection's (at most %g is the same retriever)",
                ", ".join(f"{kind} {distance:g}" for kind, distance in self._distances(meta).items()),
                self.signature_threshold,
            )

        if not self.retriever_fits:
            log.error("%s; /enroll and chat with RAG answer %s until then", self._mismatch(meta), self.RETRIEVER_MISMATCH)

        return tiler_rv


    async def require_retriever(self) -> None:
        """Raise 409 RETRIEVER_MISMATCH while the serving collection is another
        retriever's. Looked at again on every call until it fits: a revision, here or in
        another process, is what makes it fit."""
        if self.retriever_fits:
            return

        meta = await self.store.get_collection_metadata()

        if self.fits(meta):
            self.retriever_fits = True
            log.info("the serving collection is this retriever's now")

            return

        raise conflict(self._mismatch(meta), code=self.RETRIEVER_MISMATCH, **self._distances(meta))


    async def check(self, *, collection: str | None = None) -> str | None:
        """Why nothing may be written into the serving collection — or into `collection`
        — nor deleted from it right now: what it was built from is not what the tiler
        and the retriever are now. None when the binding holds. Asked before every
        reconcile pass, of the tiler and the retriever as they answer at that moment; it
        is also where a retriever changed under a running process is found."""
        info = await self.tiler.get_info()
        meta = await self.store.get_collection_metadata(collection=collection)

        if meta.get("tiler_volume_id") != info.get("volume_id"):
            return (
                f"the collection was embedded from tiler volume {meta.get('tiler_volume_id')}, "
                f"the tiler serves volume {info.get('volume_id')} now"
            )

        if meta.get("render_version") != info.get("render_version"):
            return (
                f"the collection was embedded from render_version {meta.get('render_version')}, "
                f"the tiler renders {info.get('render_version')} now (POST /revision)"
            )

        self.signature = await self.retriever.signature()

        if not self.fits(meta):
            if collection is None:
                self.retriever_fits = False

            return self._mismatch(meta)

        return None


    def stamp(self) -> dict:
        """What a collection built by this process's retriever carries in its metadata."""
        return {
            "retriever_signature": {kind: self._encode(vector) for kind, vector in self.signature.items()},
            "retriever_model": self.retriever.model_name,
        }


    def fits(self, metadata: dict) -> bool:
        """Whether a collection with this metadata was built by this process's retriever.
        One that carries no signature cannot be told, and is taken for its own."""
        return all(distance <= self.signature_threshold for distance in self._distances(metadata).values())


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _distances(self, metadata: dict) -> dict[str, float]:
        """Cosine distance between this retriever's signature and the collection's, per
        probe; a vector of another size is as far as a vector can be."""
        bound = metadata.get("retriever_signature") or {}
        distances = {}

        for kind, vector in self.signature.items():
            if kind not in bound:
                continue

            ours, theirs = np.asarray(vector, dtype=np.float32), self._decode(bound[kind])

            if ours.shape != theirs.shape:
                distances[kind] = 2.0
                continue

            cosine = float(ours @ theirs) / float(np.linalg.norm(ours) * np.linalg.norm(theirs))
            distances[kind] = round(1.0 - cosine, 6)

        return distances


    def _mismatch(self, metadata: dict) -> str:
        distances = ", ".join(f"{kind} {distance:g}" for kind, distance in self._distances(metadata).items())

        return (
            f"the collection was built by another retriever ({metadata.get('retriever_model')}) than the one "
            f"RETRIEVER_BASE_URL serves now ({self.retriever.model_name}): their signatures are {distances} apart, "
            f"at most {self.signature_threshold:g} is the same retriever (RETRIEVER_SIGNATURE_THRESHOLD). "
            f"Rebuild the collection with POST /revision"
        )


    @staticmethod
    def _encode(vector: list[float]) -> str:
        """A vector as it is kept in the metadata: its float32 bytes in base64."""
        return base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode("ascii")


    @staticmethod
    def _decode(text: str) -> np.ndarray:
        return np.frombuffer(base64.b64decode(text), dtype=np.float32)

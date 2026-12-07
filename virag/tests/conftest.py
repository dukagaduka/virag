"""Shared fixtures: in-memory fakes for the backends and a lifespan-free app.

The real `lifespan` builds network clients and runs dependency + binding checks, so
the tests build the app directly and populate `app.state` with fakes instead. Each
handler only ever reaches its backends through `request.app.state`, so this exercises
the real routing, RAG pipeline and error handling with no network. The Coordinator is
the real one, over an in-memory Valkey."""

from __future__ import annotations

import base64
import hashlib
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client.models import Distance

from virag.clients.qdrant_store import Hit, TilePoint
from virag.clients.reranker_client import RerankerClient
from virag.clients.tiler_client import Begin, Committed, TilerClient, TilerDoc
from virag.clients.tiler_client import Tile as TileEvent
from virag.coordination import Coordinator
from virag.enroll import Enroller
from virag.errors import ApiError, install_error_handlers
from virag.main import include_routers, install_middleware
from virag.rag import Rag
from virag.settings import (
    RetrieverSettings,
    EnrollSettings,
    HttpSettings,
    QdrantStoreSettings,
    RagSettings,
    ReconcileSettings,
    RerankerSettings,
    Settings,
    TilerSettings,
    ValkeySettings,
    VLMSettings,
)


def tile_bytes(doc_id: str, tile_num: int) -> bytes:
    """Deterministic JPEG-stand-in bytes for a tile, so hashes are reproducible."""
    return f"tile:{doc_id}:{tile_num}".encode()


def tile_hash(doc_id: str, tile_num: int) -> str:
    return hashlib.sha256(tile_bytes(doc_id, tile_num)).hexdigest()


def point_id(doc_id: str, tile_num: int) -> str:
    """The id of a tile's point."""
    return TilePoint(doc_id, tile_num, None, "").id


# ---------------------------------------------------------------------------
# Fake backends
# ---------------------------------------------------------------------------

class FakeRetriever:

    def __init__(self, dim: int = 4):
        self.dim = dim
        self.text_calls: list[list[str]] = []
        self.image_calls: list[list[str]] = []
        self.model_name = "retriever-model"
        self.signature_text = [1.0, 0.0, 0.0, 0.0]            # what `signature` answers; a test turns them
        self.signature_image = [0.0, 1.0, 0.0, 0.0]

    async def embed_texts(self, texts, *, bulk=False):
        self.text_calls.append(list(texts))
        return [[float(i)] * self.dim for i, _ in enumerate(texts)]

    async def embed_images(self, images, *, bulk=False):
        self.image_calls.append(list(images))
        return [[0.5] * self.dim for _ in images]

    async def signature(self):
        return {"text": self.signature_text, "image": self.signature_image}


class FakeBinding:
    """A binding whose collection is this retriever's unless told otherwise: `fits` is
    what `require_retriever` and the reconciler go by, `signature` what a build is stamped with."""

    RETRIEVER_MISMATCH = "RETRIEVER_MISMATCH"

    def __init__(self, fits: bool = True, signature: str = "sig-1"):
        self.retriever_fits = fits
        self.signature = signature
        self.refusal: str | None = None                       # what `check` answers: why a pass may touch nothing
        self.checked: list[str | None] = []                   # the collections `check` was asked of

    async def require_retriever(self) -> None:
        if not self.retriever_fits:
            raise ApiError(status_code=409, message="the collection was built by another retriever", code=self.RETRIEVER_MISMATCH)

    async def check(self, *, collection=None) -> str | None:
        self.checked.append(collection)

        return self.refusal

    def stamp(self) -> dict:
        return {"retriever_signature": self.signature, "retriever_model": "retriever-model"}

    def fits(self, metadata: dict) -> bool:
        return metadata.get("retriever_signature") in (None, self.signature)


class FakeReadiness:
    """Every backend answers."""

    async def report(self) -> dict:
        return {"status": "ready", "backends": {}, "collection": "ok"}


class FakeReranker:
    """Scores the i-th image of a call with `scores[i]`; `error` makes every call fail."""

    RESTING = RerankerClient.RESTING
    rejected = staticmethod(RerankerClient.rejected)

    def __init__(self, scores: list[float] | None = None, error: ApiError | None = None):
        self._scores = scores or []
        self._error = error
        self.calls: list[tuple[str, int]] = []

    async def score(self, query, base64_images, *, image_mime="image/jpeg"):
        self.calls.append((query, len(base64_images)))
        if self._error is not None:
            raise self._error
        return self._scores[:len(base64_images)]


class FakeStore:

    def __init__(self, hits: list[Hit] | None = None):
        self._hits = hits or []
        self.upserts: list[dict] = []
        self.metadata: dict | None = None                     # the serving collection's
        self.collection_metadata: dict[str, dict] = {}        # every other collection's
        # collection → doc_id → [points a search sees, points nobody marked yet]
        self.held: dict[str, dict[str, list[int]]] = {}
        self.deletes: list[str] = []
        self.delete_collections: list[str | None] = []
        self.completed: list[tuple[list[str], str | None]] = []  # (doc_ids, collection) per mark
        self.physical_name = "c__v1"                          # where the fake alias points
        self.previous_name: str | None = None
        self.dropped: list[str] = []
        self.on_build = None                                  # async hook, runs as a revision builds
        self.queries: list[dict] = []

    async def query(self, vector, *, top_k=5, score_threshold=None):
        self.queries.append({"top_k": top_k, "score_threshold": score_threshold})
        hits = [hit for hit in self._hits if score_threshold is None or hit.score >= score_threshold]

        return hits[:top_k]

    def _docs(self, collection) -> dict[str, list[int]]:
        return self.held.setdefault(collection or self.physical_name, {})

    def hold(self, doc_id: str, completed: int = 1, *, unmarked: int = 0, collection=None) -> None:
        """Test helper: the collection holds this many points of the document."""
        self._docs(collection)[doc_id] = [completed, unmarked]

    def indexed(self, collection=None) -> dict[str, int]:
        """Test helper: doc_id → points a search sees, for the documents that have any."""
        return {doc_id: seen for doc_id, (seen, _) in sorted(self._docs(collection).items()) if seen}

    async def upsert(self, vectors, points, *, collection=None):
        self.upserts.append({
            "vectors": vectors,
            "payloads": [point.payload() for point in points],
            "ids": [point.id for point in points],
            "collection": collection,
        })

        for point in points:                                  # written unseen
            self._docs(collection).setdefault(point.doc_id, [0, 0])[1] += 1

    async def mark_completed(self, doc_ids, *, collection=None) -> None:
        self.completed.append((list(doc_ids), collection))

        for doc_id in doc_ids:
            if doc_id in self._docs(collection):
                seen, unmarked = self._docs(collection)[doc_id]
                self._docs(collection)[doc_id] = [seen + unmarked, 0]

    async def completed_points(self, *, doc_ids=None, collection=None) -> dict[str, int]:
        return {
            doc_id: seen for doc_id, (seen, _) in self._docs(collection).items()
            if doc_ids is None or doc_id in doc_ids
        }

    async def ensure_collection(self, vector_size):
        pass

    async def serving_physical(self) -> str:
        return self.physical_name

    async def resolve(self):
        return self.physical_name, self.previous_name

    async def create_revision_collection(self, physical: str) -> str:
        self.revision_collection = f"c__v{int(physical.rsplit('__v', 1)[1]) + 1}"
        self.collection_metadata[self.revision_collection] = dict(self.metadata or {})  # binding carried
        if self.on_build is not None:
            await self.on_build()
        return self.revision_collection

    async def drop_collection(self, name: str) -> None:
        self.dropped.append(name)

    def _serve(self, physical: str) -> None:
        """Repoint the fake alias, moving the serving metadata along with it."""
        self.collection_metadata[self.physical_name] = self.metadata or {}
        self.metadata = self.collection_metadata.pop(physical, {})
        self.physical_name = physical

    async def swap_alias(self, new_physical: str, old_physical: str, stale_previous) -> None:
        assert old_physical == self.physical_name
        self.swapped_to = new_physical
        self.previous_name = self.physical_name
        self._serve(new_physical)

    async def rollback_alias(self, restored: str) -> None:
        self._serve(restored)
        self.previous_name = None

    async def get_collection_metadata(self, *, collection=None) -> dict:
        if collection not in (None, self.physical_name):
            return self.collection_metadata.get(collection, {})
        return self.metadata or {}

    async def set_collection_metadata(self, metadata: dict, *, collection=None) -> None:
        if collection not in (None, self.physical_name):
            self.collection_metadata[collection] = {**self.collection_metadata.get(collection, {}), **metadata}
        else:
            self.metadata = {**(self.metadata or {}), **metadata}             # Qdrant merges

    async def delete_by_doc(self, doc_id: str, *, collection=None) -> None:
        self.deletes.append(doc_id)
        self.delete_collections.append(collection)
        self._docs(collection).pop(doc_id, None)

    async def delete_by_docs(self, doc_ids, *, collection=None) -> None:
        for doc_id in doc_ids:
            await self.delete_by_doc(doc_id, collection=collection)

    async def close(self):
        pass


class FakeValkey:
    """In-memory ValkeyStore: the same primitives with the same semantics (NX and IFEQ
    with a TTL by the clock, DELIFEQ), so the real Coordinator runs on it. `down` makes
    every call fail as an unreachable Valkey does."""

    def __init__(self):
        self.values: dict[str, tuple[Any, float | None]] = {}  # name -> (value, expires_at)
        self.down = False

    def _check(self) -> None:
        if self.down:
            raise ApiError(status_code=503, message="Valkey is unavailable")

    def _value(self, name: str):
        value, expires_at = self.values.get(name, (None, None))
        if expires_at is not None and time.monotonic() >= expires_at:
            del self.values[name]
            return None
        return value

    async def check_connection(self) -> None:
        self._check()

    async def ping(self) -> None:
        self._check()

    async def get(self, name):
        self._check()
        return self._value(name)

    async def get_json(self, name):
        self._check()
        return self._value(name)

    async def set_json(self, name, value) -> None:
        self._check()
        self.values[name] = (value, None)

    async def set_nx_each(self, names, value, ttl_sec) -> list[bool]:
        self._check()
        free = [self._value(name) is None for name in names]
        for name, is_free in zip(names, free):
            if is_free:
                self.values[name] = (value, time.monotonic() + ttl_sec)
        return free

    async def set_ifeq_each(self, names, value, expected, ttl_sec) -> list[bool]:
        self._check()
        held = [self._value(name) == expected for name in names]
        for name, is_held in zip(names, held):
            if is_held:
                self.values[name] = (value, time.monotonic() + ttl_sec)
        return held

    async def delete_ifeq_each(self, names, expected) -> list[bool]:
        self._check()
        held = [self._value(name) == expected for name in names]
        for name, is_held in zip(names, held):
            if is_held:
                del self.values[name]
        return held

    async def get_each(self, names) -> list:
        return [await self.get(name) for name in names]

    async def names(self, pattern) -> list[str]:
        self._check()
        return [name for name in list(self.values) if fnmatchcase(name, pattern) and self._value(name) is not None]

    async def close(self) -> None:
        pass


def make_coordinator(store=None, valkey=None, ttl: float = 30) -> Coordinator:
    """A real Coordinator over FakeValkey. Nothing renews what it holds unless a test
    runs `keep()`; a test ends a lock with `ran_out` or `stalled`."""
    valkey = valkey if valkey is not None else FakeValkey()
    return Coordinator(valkey, store if store is not None else FakeStore(), lock_ttl_sec=ttl)


def ran_out(coordinator: Coordinator) -> None:
    """The TTL has passed with nothing renewed: what the process held is gone from
    Valkey. It died — or it lives and has not looked yet."""
    values = coordinator.valkey.values

    for name in [name for name, (value, _) in values.items() if value == coordinator.token]:
        del values[name]


def stalled(coordinator: Coordinator) -> None:
    """The process stalled past the TTL and is awake again: what it held is gone, and
    its own clock says so."""
    ran_out(coordinator)

    for hold in coordinator._all_holds():
        hold.until = float("-inf")


@dataclass(slots=True)
class Tile:
    tile_num: int
    width: int
    height: int
    image_hash: str
    data: str


@dataclass(slots=True)
class TileResult:
    """What FakeTiler.ingest_stream emits: one doc's identity and its tiles."""

    doc_id: str
    doc_type: str
    source_url: str | None
    render_version: str
    height: int
    tile_count: int
    tiles: list[Tile]


class FakeTiler:

    """In-memory TilerClient: `stored` is what it lists, `get_tile` serves the tiles of
    any document, `ingest_stream` streams `result`. The render_version virag may build
    from goes through the real client's method, over the fake's `get_info`."""

    RENDER_VERSION_MISMATCH = TilerClient.RENDER_VERSION_MISMATCH
    unavailable = staticmethod(TilerClient.unavailable)
    unknown_doc = staticmethod(TilerClient.unknown_doc)
    rejects_us = staticmethod(TilerClient.rejects_us)

    render_version = TilerClient.render_version

    def __init__(self, result: TileResult | None = None, info: dict | None = None):
        self._result = result
        self._info = info or {"volume_id": "vol-test", "render_version": "rv-test"}
        self.get_tile_calls: list[tuple] = []
        self.uploads: list[dict] = []                          # ingest forms relayed in full
        self.metadata_patches: list[tuple] = []
        self.doc_metadata: dict[str, dict] = {}
        self.metadata_calls: list[str] = []
        self.stored: list[TilerDoc] = []                       # what the tiler lists
        self.max_concurrency = 0
        self.fail_tiles: set[tuple] = set()

    async def ingest_stream(self, body, *, content_type, content_length=None):
        """Takes the relayed form in, as the tiler does before `begin`, then streams
        `_result`."""
        form = b"".join([chunk async for chunk in body])
        self.uploads.append({"body": form, "content_type": content_type, "content_length": content_length})

        res = self._result
        identity = {"doc_id": res.doc_id, "doc_type": res.doc_type,
                    "source_url": res.source_url, "render_version": res.render_version}

        yield Begin(**identity)
        for t in res.tiles:
            yield TileEvent(tile_num=t.tile_num, width=t.width, height=t.height, image_hash=t.image_hash, data=t.data)
        yield Committed(**identity, height=res.height, tile_count=res.tile_count, result="rendered")

    async def get_tile(self, doc_id, tile_num, *, render_version=None, bulk=False) -> bytes:
        self.get_tile_calls.append((doc_id, tile_num))
        if (doc_id, tile_num) in self.fail_tiles:
            raise RuntimeError(f"tile {doc_id}:{tile_num} unavailable")
        if render_version is not None and render_version != self._info["render_version"]:
            raise ApiError(status_code=409, message="render_version mismatch", code=self.RENDER_VERSION_MISMATCH)
        return tile_bytes(doc_id, tile_num)

    async def get_info(self) -> dict:
        return self._info

    async def get_metadata(self, doc_id: str) -> dict:
        self.metadata_calls.append(doc_id)
        if doc_id not in self.doc_metadata:
            raise ApiError(status_code=503, message="tiler has no such doc", details={"upstream_status": 404})
        return self.doc_metadata[doc_id]

    async def patch_metadata(self, doc_id: str, patch: dict) -> None:
        self.metadata_patches.append((doc_id, patch))

    async def docs(self) -> list[TilerDoc]:
        return list(self.stored)


class FakeVLMResponse:
    """Minimal stand-in for the buffered upstream response used by _complete_response."""

    def __init__(self, status_code=200, json_body=None, content=b"", content_type="application/json", headers=None):
        self.status_code = status_code
        self._json = json_body
        self.content = content if json_body is None else _json_bytes(json_body)
        self.headers = {"content-type": content_type, **(headers or {})}

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


class FakeStreamResponse:

    def __init__(self, chunks: list[bytes], status_code=200, content_type="text/event-stream", headers=None):
        self._chunks = chunks
        self.status_code = status_code
        self.headers = {"content-type": content_type, **(headers or {})}

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aread(self) -> bytes:
        return b"".join(self._chunks)


class FakeVLM:

    def __init__(self, complete_response=None, stream_chunks=None, stream_response=None):
        self._complete = complete_response or FakeVLMResponse(json_body={"choices": [{"index": 0}]})
        self._stream_chunks = stream_chunks or [b"data: {\"choices\":[]}\n\n", b"data: [DONE]\n\n"]
        self._stream = stream_response
        self.complete_bodies: list[dict] = []
        self.stream_bodies: list[dict] = []

    async def complete(self, body: dict):
        self.complete_bodies.append(body)
        return self._complete

    @asynccontextmanager
    async def stream(self, body: dict):
        self.stream_bodies.append(body)
        yield self._stream or FakeStreamResponse(self._stream_chunks)


def _json_bytes(obj) -> bytes:
    import json
    return json.dumps(obj).encode()


# ---------------------------------------------------------------------------
# Settings + app fixtures
# ---------------------------------------------------------------------------

def make_settings(**overrides) -> Settings:
    rag = overrides.pop("rag_settings", RagSettings(framing_text="FRAME"))
    return Settings(
        api_key=overrides.pop("api_key", ""),
        admin_api_key=overrides.pop("admin_api_key", ""),
        rag_settings=rag,
        http_settings=HttpSettings(backoff_base_sec=0, backoff_cap_sec=0),
        qdrant_settings=QdrantStoreSettings(
            base_url="http://qdrant", grpc_port=6334, timeout_sec=60, max_retries=0,
            collection_name="c", distance_type=Distance.COSINE,
            chunk_size=24, max_batch_chunks=1024,
        ),
        valkey_settings=ValkeySettings(url="redis://valkey:6379/0"),
        retriever_settings=RetrieverSettings(
            base_url="http://retriever/v1", model_name="retriever", api_key="k-retriever", batch_size=16,
            max_concurrency=0, bulk_priority=0, image_batching="auto", timeout_sec=60,
            connect_timeout_sec=10, max_connections=100, max_retries=0, top_k=5, threshold=None,
        ),
        reranker_settings=overrides.pop("reranker_settings", RerankerSettings(base_url=None)),
        tiler_settings=TilerSettings(
            base_url="http://tiler", max_concurrency=0, timeout_sec=120, connect_timeout_sec=10, max_connections=100, max_retries=0,
        ),
        vlm_settings=VLMSettings(
            base_url="http://vlm/v1", model_name="vlm", api_key="k-vlm", timeout_sec=120,
            connect_timeout_sec=10, max_connections=100, max_concurrency=0, max_retries=0,
        ),
        enroll_settings=overrides.pop("enroll_settings", EnrollSettings(batch_size=16)),
        reconcile_settings=ReconcileSettings(interval_sec=0),
    )


def make_store(settings: Settings | None = None):
    """A real QdrantStore (no network until used) configured like production, as it is
    once started against a retriever of 4-d vectors."""
    from virag.clients.qdrant_store import QdrantStore

    settings = settings or make_settings()

    store = QdrantStore.from_settings(settings.qdrant_settings, settings.http_settings)
    store.vector_size = 4

    return store


def build_app(*, settings=None, store=None, coordinator=None, retriever=None, reranker=None, tiler=None, vlm=None,
              binding=None) -> FastAPI:
    """The same routers as create_app(), but no lifespan — state is injected. A store
    without a coordinator gets one of its own; no reranker means it is off; without a
    binding the collection is this retriever's."""
    app = FastAPI()
    install_error_handlers(app)
    install_middleware(app)
    include_routers(app)

    settings = app.state.settings = settings if settings is not None else make_settings()
    app.state.binding = binding if binding is not None else FakeBinding()
    app.state.readiness = FakeReadiness()
    app.state.rag = Rag(
        store, tiler, retriever, reranker,
        settings.rag_settings, settings.retriever_settings, settings.reranker_settings,
    )
    if store is not None:
        app.state.store = store
        app.state.coordinator = coordinator if coordinator is not None else make_coordinator(store)
    if retriever is not None:
        app.state.retriever = retriever
    app.state.reranker = reranker
    if tiler is not None:
        app.state.tiler = tiler
    if vlm is not None:
        app.state.vlm = vlm
    if store is not None and tiler is not None and retriever is not None:
        app.state.enroller = Enroller(
            store, app.state.coordinator, tiler, retriever, app.state.settings.enroll_settings
        )
    return app


@pytest.fixture
def make_client():
    """Factory: build a TestClient over an app with the given fakes/state."""
    def _make(**kwargs) -> TestClient:
        app = build_app(**kwargs)
        return TestClient(app, raise_server_exceptions=False)
    return _make


def tiler_doc(doc_id, tile_count=1, *, complete=True, quarantined=False) -> TilerDoc:
    """A document as FakeTiler lists it."""
    return TilerDoc(
        doc_id=doc_id, doc_type="PDF", tile_count=tile_count, render_version="rv",
        complete=complete, quarantined=quarantined,
        metadata={"name": doc_id},
    )


def sample_tile_result(doc_id="doc-a", n_tiles=2, doc_type="PDF") -> TileResult:
    return TileResult(
        doc_id=doc_id,
        doc_type=doc_type,
        source_url=None,
        render_version="rv-test",
        height=n_tiles * 1024,
        tile_count=n_tiles,
        tiles=[
            Tile(tile_num=i, width=875, height=1024, image_hash=tile_hash(doc_id, i), data=f"b64-{i}")
            for i in range(n_tiles)
        ],
    )


def hit_for(doc_id, tile_num, score=0.9, *, image_hash: str | None = "", render_version: str = "") -> Hit:
    """A Qdrant hit; by default its image_hash matches what FakeTiler.get_tile will
    produce (None = a point that carries no hash)."""
    if image_hash == "":
        image_hash = tile_hash(doc_id, tile_num)

    return Hit(TilePoint(doc_id, tile_num, image_hash, render_version), score)

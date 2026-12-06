"""QdrantStore: gRPC transport (retry policy shape, unavailable → 503) and the alias
resolved from Qdrant rather than cached."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import grpc
import pytest
from qdrant_client.models import Distance

from virag.clients.qdrant_store import Hit, QdrantStore, TilePoint
from virag.errors import ApiError
from virag.settings import SettingsError

from conftest import make_store


class _RpcError(grpc.RpcError):

    def __init__(self, code: grpc.StatusCode):
        self._code = code

    def code(self):
        return self._code

    def details(self):
        return "boom"


def _store() -> QdrantStore:
    return make_store()


def test_service_config_retries_points_and_safe_collection_calls():
    config = json.loads(QdrantStore._service_config(3, 0.25, 8))
    method = config["methodConfig"][0]

    names = {(n["service"], n.get("method")) for n in method["name"]}
    assert ("qdrant.Points", None) in names                             # every point op
    assert ("qdrant.Collections", "Get") in names
    assert ("qdrant.Collections", "Update") in names
    assert not {("qdrant.Collections", m) for m in ("Create", "Delete", "UpdateAliases")} & names

    policy = method["retryPolicy"]
    assert policy["maxAttempts"] == 4
    assert policy["initialBackoff"] == "0.250s" and policy["maxBackoff"] == "8.000s"
    assert policy["retryableStatusCodes"] == ["UNAVAILABLE"]


def test_service_config_without_retries_has_no_policy():
    assert json.loads(QdrantStore._service_config(0, 0.25, 8)) == {}


def test_zero_backoff_is_made_positive_for_grpc():
    policy = json.loads(QdrantStore._service_config(1, 0, 0))["methodConfig"][0]["retryPolicy"]

    assert policy["initialBackoff"] == "0.010s" and policy["maxBackoff"] == "0.010s"


def test_a_point_id_is_deterministic_and_unique():
    assert TilePoint("doc-a", 0, "h", "rv").id == TilePoint("doc-a", 0, "other", "rv2").id   # the tile names it
    assert TilePoint("doc-a", 0, "h", "rv").id != TilePoint("doc-a", 1, "h", "rv").id
    assert TilePoint("doc-a", 0, "h", "rv").id != TilePoint("doc-b", 0, "h", "rv").id

    # Pinned: the points of every collection written so far carry these ids.
    assert TilePoint("doc-a", 0, "h", "rv").id == "ee92f9a0-fa84-5910-91c3-e6c1163cdc59"


def test_upsert_writes_the_points_ids_and_payloads_in_chunks(monkeypatch):
    store = _store()
    monkeypatch.setattr(store, "_chunk_size", lambda points: 2)
    calls = []

    async def upsert(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(store.qdrant, "upsert", upsert)
    points = [TilePoint("d", n, f"h{n}", "rv") for n in range(3)]

    asyncio.run(store.upsert([[0.0] * 4] * 3, points, collection="c__v2"))

    assert [(call["collection_name"], call["wait"]) for call in calls] == [("c__v2", True)] * 2
    assert [call["points"].ids for call in calls] == [[points[0].id, points[1].id], [points[2].id]]
    # No mark yet: a search does not see a point until its whole document is written.
    assert calls[1]["points"].payloads == [{"doc_id": "d", "tile_num": 2, "image_hash": "h2", "render_version": "rv"}]


def test_mark_completed_marks_every_point_of_the_docs_by_filter(monkeypatch):
    store = _store()
    monkeypatch.setattr(QdrantStore, "DOCS_PER_REQUEST", 2)
    calls = []

    async def set_payload(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(store.qdrant, "set_payload", set_payload)

    asyncio.run(store.mark_completed(["a", "b", "c"], collection="c__v2"))

    assert [(call["collection_name"], call["payload"], call["wait"]) for call in calls] == [("c__v2", {"completed": True}, True)] * 2
    assert [(call["points"].must[0].key, call["points"].must[0].match.any) for call in calls] == [("doc_id", ["a", "b"]), ("doc_id", ["c"])]


def test_mark_completed_of_no_docs_asks_nothing(monkeypatch):
    store = _store()

    async def set_payload(**kwargs):
        raise AssertionError("nothing to mark")

    monkeypatch.setattr(store.qdrant, "set_payload", set_payload)

    asyncio.run(store.mark_completed([]))


def _scrolling(store, monkeypatch, pages):
    """Answer `scroll` with these pages of payloads; return the calls made."""
    calls = []

    async def scroll(**kwargs):
        calls.append(kwargs)
        page = pages[len(calls) - 1]

        return [SimpleNamespace(payload=payload) for payload in page], (len(calls) if len(calls) < len(pages) else None)

    monkeypatch.setattr(store.qdrant, "scroll", scroll)

    return calls


def test_completed_points_counts_per_document_what_a_search_sees(monkeypatch):
    store = _store()
    calls = _scrolling(store, monkeypatch, [
        [{"doc_id": "whole", "completed": True}, {"doc_id": "whole", "completed": True}, {"doc_id": "partly", "completed": True}],
        [{"doc_id": "partly"}, {"doc_id": "unmarked"}, {"doc_id": "unmarked", "completed": False}],
    ])

    held = asyncio.run(store.completed_points(collection="c__v2"))

    assert held == {"whole": 2, "partly": 1, "unmarked": 0}             # a document with points nobody marked is there, with 0
    assert [(call["collection_name"], call["offset"], call["scroll_filter"]) for call in calls] == [("c__v2", None, None), ("c__v2", 1, None)]
    assert calls[0]["with_payload"] == ["doc_id", "completed"] and calls[0]["with_vectors"] is False


def test_completed_points_of_some_documents_asks_for_them_only(monkeypatch):
    store = _store()
    calls = _scrolling(store, monkeypatch, [[{"doc_id": "a", "completed": True}]])

    assert asyncio.run(store.completed_points(doc_ids=["a", "b"])) == {"a": 1}
    assert calls[0]["scroll_filter"].must[0].match.any == ["a", "b"]

    assert asyncio.run(store.completed_points(doc_ids=[])) == {} and len(calls) == 1   # nothing asked for nothing


def test_a_new_collection_is_indexed_by_doc_id_and_by_the_mark(monkeypatch):
    store = _store()
    calls = []

    async def create_payload_index(**kwargs):
        calls.append((kwargs["collection_name"], kwargs["field_name"], str(kwargs["field_schema"].value)))

    monkeypatch.setattr(store.qdrant, "create_payload_index", create_payload_index)

    asyncio.run(store._ensure_indexes("c__v2"))

    assert calls == [("c__v2", "doc_id", "keyword"), ("c__v2", "completed", "bool")]


def test_an_empty_qdrant_gets_a_collection_of_the_retrievers_vector_size(caplog):
    """Nothing says how long the vectors are but the retriever itself."""
    store = _store()
    store.vector_size = None                                            # not started yet
    mapping: dict = {}
    _aliases(store, mapping)
    made = []

    async def collection_exists(name):
        return False

    async def create_collection(**kwargs):
        made.append((kwargs["collection_name"], kwargs["vectors_config"].size, kwargs["vectors_config"].distance))

    async def alias_to(physical):
        mapping["c"] = physical

    async def get_collection(name):
        vectors = SimpleNamespace(size=made[0][1], distance=made[0][2])

        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    async def create_payload_index(**kwargs):
        pass

    store.qdrant.collection_exists = collection_exists
    store.qdrant.create_collection = create_collection
    store.qdrant.get_collection = get_collection
    store.qdrant.create_payload_index = create_payload_index
    store._alias_to = alias_to

    with caplog.at_level("INFO"):
        asyncio.run(store.ensure_collection(1024))

    assert made == [("c__v1", 1024, Distance.COSINE)] and store.vector_size == 1024
    assert "collection c__v1 created for 1024-d vectors, Cosine distance" in caplog.text


@pytest.mark.parametrize("size, distance, told", [
    (8, "Cosine", "holds 8-d vectors but the retriever returns 4-d ones"),
    (4, "Dot", "uses the Dot distance but QDRANT_DISTANCE_TYPE is Cosine"),
])
def test_startup_refuses_a_collection_of_another_size_or_distance(monkeypatch, caplog, size, distance, told):
    store = _store()
    _aliases(store, {"c": "c__v1"})

    async def get_collection(name):
        vectors = SimpleNamespace(size=size, distance=Distance(distance))

        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    monkeypatch.setattr(store.qdrant, "get_collection", get_collection)

    with pytest.raises(SettingsError, match=told):
        asyncio.run(store.ensure_collection(4))

    assert "FATAL: Qdrant collection `c__v1`" in caplog.text


def test_a_vector_of_another_size_is_refused_before_qdrant_is_asked(monkeypatch):
    store = _store()

    async def never(**kwargs):
        raise AssertionError("Qdrant must not be asked")

    monkeypatch.setattr(store.qdrant, "query_points", never)
    monkeypatch.setattr(store.qdrant, "upsert", never)

    with pytest.raises(ValueError, match="query vector's size is 3"):
        asyncio.run(store.query([0.0] * 3))

    with pytest.raises(ValueError, match="2 vectors for 1 points"):
        asyncio.run(store.upsert([[0.0] * 4] * 2, [TilePoint("d", 0, "h", "rv")]))

    with pytest.raises(ValueError, match="Every vector's size must equal 4"):
        asyncio.run(store.upsert([[0.0] * 3], [TilePoint("d", 0, "h", "rv")]))


def test_query_hands_top_k_and_threshold_to_qdrant(monkeypatch):
    store = _store()
    calls = []

    async def query_points(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(points=[
            SimpleNamespace(id=1, score=0.7, payload={"doc_id": "d", "tile_num": 2, "image_hash": "h", "render_version": "rv"}),
            SimpleNamespace(id=2, score=0.6, payload={"doc_id": "old", "tile_num": 0}),      # written before hashes
        ])

    monkeypatch.setattr(store.qdrant, "query_points", query_points)

    hits = asyncio.run(store.query([0.0] * 4, top_k=3, score_threshold=0.25))

    assert calls[0]["limit"] == 3 and calls[0]["score_threshold"] == 0.25

    # Filtered while searching, not after: the top_k are taken among the marked points.
    condition = calls[0]["query_filter"].must[0]
    assert (condition.key, condition.match.value) == ("completed", True)
    assert hits == [Hit(TilePoint("d", 2, "h", "rv"), 0.7), Hit(TilePoint("old", 0, None, ""), 0.6)]


@pytest.mark.parametrize("code", [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED])
def test_unreachable_qdrant_becomes_503(monkeypatch, code):
    store = _store()

    async def fail(**kwargs):
        raise _RpcError(code)

    monkeypatch.setattr(store.qdrant, "query_points", fail)

    with pytest.raises(ApiError) as exc:
        asyncio.run(store.query([0.0] * 4))

    assert exc.value.status_code == 503
    assert exc.value.details["grpc_status"] == code.name


def test_other_grpc_errors_pass_through(monkeypatch):
    store = _store()

    async def fail(**kwargs):
        raise _RpcError(grpc.StatusCode.INVALID_ARGUMENT)

    monkeypatch.setattr(store.qdrant, "delete", fail)

    with pytest.raises(grpc.RpcError):
        asyncio.run(store.delete_by_doc("doc"))


def _aliases(store, mapping: dict):
    """Stub get_aliases with the alias → collection `mapping` (mutable, read per call)."""
    async def get_aliases():
        return SimpleNamespace(aliases=[
            SimpleNamespace(alias_name=alias, collection_name=collection) for alias, collection in mapping.items()
        ])

    store.qdrant.get_aliases = get_aliases


def test_resolve_reads_the_alias_each_time():
    store = _store()
    mapping = {"c": "c__v1"}
    _aliases(store, mapping)

    async def get_collections():
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in ("c__v1", "c__v2", "other")])

    store.qdrant.get_collections = get_collections

    async def go():
        before = await store.resolve()
        mapping["c"] = "c__v2"                                          # another process swapped it
        return before, await store.resolve()

    assert asyncio.run(go()) == (("c__v1", None), ("c__v2", "c__v1"))


def test_first_start_race_adopts_the_collection_another_process_created():
    """The other process was first at both steps: the collection and the alias."""
    store = _store()
    mapping: dict = {}
    _aliases(store, mapping)
    exists = {"c__v1": False}

    async def collection_exists(name):
        return exists.get(name, False)

    async def create_collection(**kwargs):
        exists["c__v1"] = True                                          # the other process won
        mapping["c"] = "c__v1"
        raise _RpcError(grpc.StatusCode.ALREADY_EXISTS)

    async def alias_to(physical):
        raise _RpcError(grpc.StatusCode.ALREADY_EXISTS)

    store.qdrant.collection_exists = collection_exists
    store.qdrant.create_collection = create_collection
    store._alias_to = alias_to

    assert asyncio.run(store._resolve_or_create()) == "c__v1"


def test_first_start_race_lost_before_the_winner_made_the_alias():
    """The other process has created the collection and not yet pointed the alias at
    it: this one, having lost the collection, makes the alias itself."""
    store = _store()
    mapping: dict = {}
    _aliases(store, mapping)
    exists = {"c__v1": False}
    made = []

    async def collection_exists(name):
        return exists.get(name, False)

    async def create_collection(**kwargs):
        exists["c__v1"] = True                                          # the other process won this step…
        raise _RpcError(grpc.StatusCode.ALREADY_EXISTS)

    async def alias_to(physical):
        made.append(physical)                                           # …and has not come to this one
        mapping["c"] = physical

    store.qdrant.collection_exists = collection_exists
    store.qdrant.create_collection = create_collection
    store._alias_to = alias_to

    assert asyncio.run(store._resolve_or_create()) == "c__v1"
    assert made == ["c__v1"]


def test_first_start_race_lost_at_the_alias():
    """This one created the collection; the other pointed the alias at it first."""
    store = _store()
    mapping: dict = {}
    _aliases(store, mapping)

    async def collection_exists(name):
        return False

    async def create_collection(**kwargs):
        pass

    async def alias_to(physical):
        mapping["c"] = physical                                         # the other process made it a moment ago
        raise _RpcError(grpc.StatusCode.ALREADY_EXISTS)

    store.qdrant.collection_exists = collection_exists
    store.qdrant.create_collection = create_collection
    store._alias_to = alias_to

    assert asyncio.run(store._resolve_or_create()) == "c__v1"


def test_a_first_start_that_fails_for_another_reason_is_not_taken_for_a_lost_race():
    store = _store()
    _aliases(store, {})

    async def collection_exists(name):
        return False

    async def create_collection(**kwargs):
        raise _RpcError(grpc.StatusCode.RESOURCE_EXHAUSTED)

    store.qdrant.collection_exists = collection_exists
    store.qdrant.create_collection = create_collection

    with pytest.raises(grpc.RpcError):
        asyncio.run(store._resolve_or_create())


@pytest.mark.parametrize("code, message", [
    (grpc.StatusCode.UNAUTHENTICATED, "QDRANT_API_KEY"),
    (grpc.StatusCode.UNAVAILABLE, "unavailable"),
])
def test_startup_names_a_rejected_key_and_an_unreachable_qdrant(code, message):
    store = _store()

    async def get_aliases():
        raise _RpcError(code)

    store.qdrant.get_aliases = get_aliases

    with pytest.raises(ApiError, match=message) as error:
        asyncio.run(store.ensure_collection(4))
    assert error.value.status_code == 503

"""/metrics: what virag counts and times — requests, RAG stages, upstream calls, the
backends, enrolls, reconcile, revision jobs. Every test reads the difference it made."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager

import grpc
import httpx2
import pytest
from prometheus_client import REGISTRY

from virag.clients.http_service import HttpService
from virag.clients.tiler_client import Begin, TilerClient
from virag.clients.vlm_client import VLMClient
from virag.coordination import LockLost
from virag.enroll import Enroller
from virag.errors import ApiError
from virag.reconcile import Reconciler
from virag.revision import RevisionManager
from virag.settings import EnrollSettings, RerankerSettings, RevisionSettings

from conftest import (
    FakeBinding,
    FakeReranker,
    FakeRetriever,
    FakeStore,
    FakeTiler,
    FakeVLM,
    hit_for,
    make_coordinator,
    make_settings,
    make_store,
    sample_tile_result,
    tiler_doc,
)


_HTTP = dict(timeout=5, connect_timeout=5, max_connections=4, max_concurrency=0, backoff_base=0, backoff_cap=0)


def value(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@contextmanager
def grown(name: str, by: float = 1, **labels):
    """The sample grows by exactly `by` inside the block."""
    before = value(name, **labels)

    yield

    assert value(name, **labels) - before == by, f"{name}{labels}: grew by {value(name, **labels) - before}, not {by}"


def _mock(service: HttpService, handler) -> None:
    calls = []

    def record(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)

        return handler(request, len(calls))

    service.http = httpx2.AsyncClient(transport=httpx2.MockTransport(record), headers=service.http.headers)


def _chat(client, rag=None, stream=False):
    body = {"model": "m", "stream": stream, "messages": [{"role": "user", "content": "what is revenue"}]}

    if rag is not None:
        body["rag"] = rag

    return client.post("/v1/chat/completions", json=body)


# ---------------------------------------------------------------------------
# requests
# ---------------------------------------------------------------------------

def test_a_request_is_counted_by_its_declared_route_and_status(make_client):
    client = make_client()

    with grown("virag_requests_total", route="/health", status="200"), \
            grown("virag_request_seconds_count", route="/health"):
        assert client.get("/health").status_code == 200

    assert value("virag_inflight_requests", route="/health") == 0


def test_a_path_that_is_no_route_is_counted_as_unmatched(make_client):
    client = make_client()

    with grown("virag_requests_total", 2, route="unmatched", status="404"):
        client.get("/no/such/route")
        client.get("/v1/models/of-any-name")                               # never one label per path

    assert value("virag_requests_total", route="/no/such/route", status="404") == 0


def test_an_error_answer_is_counted_with_its_status(make_client):
    client = make_client(vlm=FakeVLM())

    with grown("virag_requests_total", route="/v1/chat/completions", status="422"):
        assert _chat(client, rag="yes").status_code == 422


def test_metrics_are_open_and_scraping_is_not_counted(make_client):
    client = make_client(settings=make_settings(api_key="user", admin_api_key="admin"))

    with grown("virag_requests_total", 0, route="/metrics", status="200"):
        r = client.get("/metrics")                                           # no key

    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "virag_requests_total" in r.text and "process_resident_memory_bytes" in r.text


# ---------------------------------------------------------------------------
# chat with RAG
# ---------------------------------------------------------------------------

def test_a_rag_query_times_its_stages_and_counts_its_tiles(make_client):
    store = FakeStore(hits=[hit_for("doc-a", 0), hit_for("doc-a", 1), hit_for("doc-a", 2, image_hash="deadbeef"),
                            hit_for("doc-a", 3, image_hash=None)])
    tiler = FakeTiler()
    tiler.doc_metadata = {"doc-a": {"name": "A"}}
    client = make_client(vlm=FakeVLM(), store=store, retriever=FakeRetriever(), tiler=tiler)

    with grown("virag_rag_stage_seconds_count", stage="embed"), \
            grown("virag_rag_stage_seconds_count", stage="search"), \
            grown("virag_rag_stage_seconds_count", stage="tiles"), \
            grown("virag_rag_stage_seconds_count", stage="names"), \
            grown("virag_rag_stage_seconds_count", 0, stage="rerank"), \
            grown("virag_rag_tiles_total", 2, outcome="injected"), \
            grown("virag_rag_tiles_total", outcome="mismatch"), \
            grown("virag_rag_tiles_total", outcome="unverified"):
        assert _chat(client, rag={"include_sources": True}).status_code == 200


def test_a_tile_the_tiler_refuses_is_counted(make_client):
    tiler = FakeTiler()

    async def gone(doc_id, tile_num, *, render_version=None, bulk=False):
        raise ApiError(status_code=503, message="quarantined", details={"upstream_status": 410})

    tiler.get_tile = gone
    client = make_client(vlm=FakeVLM(), store=FakeStore(hits=[hit_for("doc-a", 0)]), retriever=FakeRetriever(), tiler=tiler)

    with grown("virag_rag_tiles_total", outcome="refused"), grown("virag_rag_tiles_total", 0, outcome="injected"):
        assert _chat(client, rag=True).status_code == 200


def _reranked(make_client, reranker):
    settings = make_settings(reranker_settings=RerankerSettings(base_url="http://reranker", top_n=2))
    store = FakeStore(hits=[hit_for("doc-a", n, score=0.9 - n / 10) for n in range(4)])

    return make_client(settings=settings, vlm=FakeVLM(), store=store, retriever=FakeRetriever(), reranker=reranker, tiler=FakeTiler())


def test_tiles_the_reranker_leaves_out_are_counted(make_client):
    client = _reranked(make_client, FakeReranker(scores=[0.1, 0.7, 0.2, 0.9]))

    with grown("virag_rag_stage_seconds_count", stage="rerank"), \
            grown("virag_rag_tiles_total", 2, outcome="dropped"), \
            grown("virag_rag_tiles_total", 2, outcome="injected"):
        assert _chat(client, rag=True).status_code == 200


@pytest.mark.parametrize("error, reason", [
    (ApiError(status_code=503, message="Cannot reach http://reranker/score"), "outage"),
    (ApiError(status_code=503, message="rejected", details={"upstream_status": 400}), "refusal"),
    (ApiError(status_code=503, message="not called for a while", code="RERANKER_RESTING"), "resting"),
])
def test_a_rerank_fallback_is_counted_by_its_reason(make_client, error, reason):
    client = _reranked(make_client, FakeReranker(error=error))

    with grown("virag_rag_rerank_fallbacks_total", reason=reason):
        assert _chat(client, rag=True).status_code == 200


def test_a_streamed_answer_times_its_first_chunk(make_client):
    client = make_client(vlm=FakeVLM())

    with grown("virag_vlm_first_chunk_seconds_count"):
        assert _chat(client, stream=True).status_code == 200

    with grown("virag_vlm_first_chunk_seconds_count", 0):
        _chat(client)                                                       # not streamed


# ---------------------------------------------------------------------------
# upstream calls
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("answer, outcome", [
    (lambda req, n: httpx2.Response(200, json={}), "ok"),
    (lambda req, n: httpx2.Response(404, json={}), "client_error"),
    (lambda req, n: httpx2.Response(500, json={}), "server_error"),
])
def test_an_upstream_call_is_counted_by_its_outcome(answer, outcome):
    tiler = TilerClient("http://tiler", max_retries=0, **_HTTP)
    _mock(tiler, answer)

    with grown("virag_upstream_requests_total", upstream="tiler", outcome=outcome), \
            grown("virag_upstream_seconds_count", upstream="tiler"):
        asyncio.run(tiler.send("GET", "http://tiler/info"))

    assert value("virag_upstream_inflight", upstream="tiler") == 0


@pytest.mark.parametrize("error, outcome", [(httpx2.ReadTimeout, "timeout"), (httpx2.ConnectError, "unreachable")])
def test_an_upstream_that_does_not_answer_is_counted(error, outcome):
    vlm = VLMClient("http://vlm/v1", "vlm", "k", max_retries=0, **_HTTP)

    def handler(req, n):
        raise error("no answer", request=req)

    _mock(vlm, handler)

    with grown("virag_upstream_requests_total", upstream="vlm", outcome=outcome):
        with pytest.raises(ApiError):
            asyncio.run(vlm.complete({"messages": []}))

    assert value("virag_upstream_inflight", upstream="vlm") == 0


def test_a_call_given_up_from_this_side_is_aborted():
    tiler = TilerClient("http://tiler", max_retries=0, **_HTTP)
    _mock(tiler, lambda req, n: httpx2.Response(200, json={}))

    async def body():
        yield b"--b\r\n"
        raise ApiError(status_code=422, message="the upload is refused half-way")

    async def relay():
        return [event async for event in tiler.ingest_stream(body(), content_type="multipart/form-data; boundary=b")]

    with grown("virag_upstream_requests_total", upstream="tiler", outcome="aborted"):
        with pytest.raises(ApiError, match="refused half-way"):
            asyncio.run(relay())

    assert value("virag_upstream_inflight", upstream="tiler") == 0


def test_replays_are_counted_and_the_call_once():
    tiler = TilerClient("http://tiler", max_retries=3, **_HTTP)
    _mock(tiler, lambda req, n: httpx2.Response(503 if n < 3 else 200, json={}))

    with grown("virag_upstream_retries_total", 2, upstream="tiler"), \
            grown("virag_upstream_requests_total", upstream="tiler", outcome="ok"), \
            grown("virag_upstream_requests_total", 0, upstream="tiler", outcome="server_error"):
        asyncio.run(tiler.send("GET", "http://tiler/info"))


def test_the_wait_for_a_slot_is_timed():
    tiler = TilerClient("http://tiler", max_retries=0, **{**_HTTP, "max_concurrency": 1})
    waiting = []

    async def handler(req, n):
        await asyncio.sleep(0.01)                                           # the others reach the guard meanwhile
        waiting.append(value("virag_upstream_waiting", upstream="tiler"))

        return httpx2.Response(200, content=b"jpeg")

    _mock(tiler, handler)

    async def go():
        await asyncio.gather(*(tiler.get_tile("d", n, bulk=True) for n in range(3)))

    with grown("virag_upstream_wait_seconds_count", 3, upstream="tiler"):
        asyncio.run(go())

    assert waiting == [2, 1, 0]                                             # the queue behind each call in turn
    assert value("virag_upstream_waiting", upstream="tiler") == 0


# ---------------------------------------------------------------------------
# Qdrant and Valkey
# ---------------------------------------------------------------------------

class _RpcError(grpc.RpcError):

    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "down"


def test_a_backend_operation_is_timed_and_its_outage_counted(monkeypatch):
    store = make_store()

    async def fail(**kwargs):
        raise _RpcError()

    monkeypatch.setattr(store.qdrant, "query_points", fail)

    with grown("virag_backend_seconds_count", backend="qdrant", op="query"), \
            grown("virag_backend_unavailable_total", backend="qdrant", op="query"):
        with pytest.raises(ApiError):
            asyncio.run(store.query([0.0] * 4))


def test_a_round_of_renewals_valkey_does_not_answer_is_counted():
    coordinator = make_coordinator(ttl=0.08)

    async def go():
        assert await coordinator.lead_reconcile()
        coordinator.valkey.down = True
        task = asyncio.create_task(coordinator.keep())
        await asyncio.sleep(0.03)                                       # one round, at a quarter of the ttl
        task.cancel()

    with grown("virag_lock_renew_failures_total"):
        asyncio.run(go())


def test_work_stopped_because_its_lock_could_not_be_kept_is_counted():
    coordinator = make_coordinator(ttl=0.05)                            # nothing renews it

    async def go():
        async with coordinator.enrolling("doc"):
            await asyncio.sleep(1)

    with grown("virag_locks_lost_total"), pytest.raises(LockLost):
        asyncio.run(go())


# ---------------------------------------------------------------------------
# enroll
# ---------------------------------------------------------------------------

def _enroll_client(make_client):
    store, tiler = FakeStore(), FakeTiler(result=sample_tile_result("doc-a", n_tiles=2))
    client = make_client(store=store, retriever=FakeRetriever(), tiler=tiler)

    return client, tiler


def _enroll(client):
    return client.post(
        "/enroll",
        data={"doc_type": "PDF", "metadata": json.dumps({"name": "Report A"})},
        files={"document": ("f.pdf", b"%PDF-bytes", "application/pdf")},
    )


def test_an_enroll_is_counted_with_its_points(make_client):
    client, _ = _enroll_client(make_client)

    with grown("virag_enrolls_total", result="enrolled"), grown("virag_enroll_points_total", 2), \
            grown("virag_enroll_seconds_count"):
        assert _enroll(client).status_code == 200


def test_a_document_the_tiler_refuses_is_a_refused_enroll(make_client):
    client, tiler = _enroll_client(make_client)

    async def refusing(body, **_):
        raise ApiError(status_code=415, message="The tiler refused the document: not a PDF")
        yield  # pragma: no cover - makes this an async generator

    tiler.ingest_stream = refusing

    with grown("virag_enrolls_total", result="refused"), grown("virag_enroll_points_total", 0):
        assert _enroll(client).status_code == 415


def test_a_stream_the_tiler_fails_is_a_failed_enroll(make_client):
    client, tiler = _enroll_client(make_client)

    async def failing(body, **_):
        yield Begin(doc_id="doc-a", doc_type="PDF", render_version="rv-test")
        raise ApiError(status_code=502, message="tiler stream error: boom")

    tiler.ingest_stream = failing

    with grown("virag_enrolls_total", result="failed"):
        assert _enroll(client).status_code == 502


def test_a_document_held_by_another_enroll_is_counted_apart(make_client):
    client, _ = _enroll_client(make_client)
    other = make_coordinator(valkey=client.app.state.coordinator.valkey)
    held = {}

    async def hold():
        async with other.enrolling("doc-a"):
            held["status"] = await asyncio.to_thread(lambda: _enroll(client).status_code)

    with grown("virag_enrolls_total", result="in_progress"):
        asyncio.run(hold())

    assert held["status"] == 409


# ---------------------------------------------------------------------------
# reconcile and revision
# ---------------------------------------------------------------------------

def _parts(store, tiler, coordinator=None):
    coordinator = coordinator if coordinator is not None else make_coordinator(store)
    enroller = Enroller(store, coordinator, tiler, FakeRetriever(), EnrollSettings(batch_size=4))
    reconciler = Reconciler(store, coordinator, tiler, enroller, FakeBinding())

    return coordinator, enroller, reconciler


def test_a_reconcile_pass_is_timed_and_counts_what_it_did():
    store, tiler = FakeStore(), FakeTiler()
    store.hold("kept", 1)
    store.hold("gone", 1)
    tiler.stored = [tiler_doc("kept"), tiler_doc("missing", 2), tiler_doc("broken", 1)]
    tiler.fail_tiles = {("broken", 0)}
    _, _, reconciler = _parts(store, tiler)

    with grown("virag_reconcile_seconds_count"), \
            grown("virag_reconcile_docs_total", action="deleted"), \
            grown("virag_reconcile_docs_total", action="indexed"), \
            grown("virag_reconcile_docs_total", action="failed"), \
            grown("virag_reconcile_docs_total", 0, action="busy"):
        asyncio.run(reconciler.run())

    assert value("virag_reconcile_leader") == 1


def test_a_process_that_does_not_lead_reconcile_says_so():
    store, tiler = FakeStore(), FakeTiler()
    leader, _, leading = _parts(store, tiler)
    _, _, following = _parts(store, tiler, make_coordinator(store, valkey=leader.valkey))

    async def go():
        await leading.run()

        with grown("virag_reconcile_seconds_count", 0):
            await following.run()

    asyncio.run(go())

    assert value("virag_reconcile_leader") == 0                             # the last to run was the follower


def test_a_revision_job_is_counted_by_its_outcome():
    store, tiler = FakeStore(), FakeTiler()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-old"}
    tiler.stored = [tiler_doc("a", 2), tiler_doc("b", 1, complete=False)]
    coordinator, enroller, reconciler = _parts(store, tiler)
    manager = RevisionManager(store, coordinator, tiler, reconciler, FakeBinding(), RevisionSettings(revision_drain_timeout_sec=5))

    running = []

    async def while_it_builds():
        running.append(value("virag_revision_running", kind="revision"))

    store.on_build = while_it_builds

    async def go():
        await manager.start()
        await manager._task

    with grown("virag_revision_jobs_total", kind="revision", state="succeeded"), \
            grown("virag_revision_docs_total", result="reembedded"), \
            grown("virag_revision_docs_total", result="skipped"):
        asyncio.run(go())

    assert running == [1] and value("virag_revision_running", kind="revision") == 0

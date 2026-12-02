"""The request id: taken from the caller or made, returned with every answer, written
into every log line, sent on to the upstreams."""

from __future__ import annotations

import asyncio
import logging
import re

import httpx2
import pytest
from fastapi.testclient import TestClient

from virag.clients.tiler_client import TilerClient
from virag.request_id import RequestId, RequestIdLog

from conftest import FakeVLM, build_app


_HTTP = dict(timeout=5, connect_timeout=5, max_connections=4, max_concurrency=0, backoff_base=0, backoff_cap=0)


def _tiler(seen: list) -> TilerClient:
    """A real client whose every request is recorded and answered 200."""
    tiler = TilerClient("http://tiler", max_retries=0, **_HTTP)

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)

        return httpx2.Response(200, json={"render_version": "rv"})

    tiler.http = httpx2.AsyncClient(transport=httpx2.MockTransport(answer), headers=tiler.http.headers)

    return tiler


def test_a_request_without_an_id_gets_one(make_client):
    client = make_client()

    first, second = client.get("/health"), client.get("/health")

    assert re.fullmatch(r"[0-9a-f]{32}", first.headers["x-request-id"])
    assert first.headers["x-request-id"] != second.headers["x-request-id"]


def test_the_callers_id_is_kept(make_client):
    r = make_client().get("/health", headers={"X-Request-ID": "job-42.retry_1"})

    assert r.headers["x-request-id"] == "job-42.retry_1"


@pytest.mark.parametrize("given", ["", "two words", "a" * 65, "line\tbreak", "кириллица", "semi;colon"])
def test_an_id_that_is_not_a_plain_token_is_not_taken(make_client, given):
    r = make_client().get("/health", headers={"X-Request-ID": given.encode()})

    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["x-request-id"])


def test_every_error_answer_names_the_request(caplog):
    app = build_app(vlm=FakeVLM())

    @app.get("/crash")
    async def crash():
        raise RuntimeError("boom")

    client = TestClient(app, raise_server_exceptions=False)
    asked = {"X-Request-ID": "req-1"}

    refused = client.post("/v1/chat/completions", json={"messages": [], "rag": "yes"}, headers=asked)
    unknown = client.get("/no/such/route", headers=asked)

    with caplog.at_level(logging.ERROR, logger="virag.errors"):
        crashed = client.get("/crash", headers=asked)

    assert [(r.status_code, r.headers["x-request-id"]) for r in (refused, unknown, crashed)] == [
        (422, "req-1"), (404, "req-1"), (500, "req-1"),
    ]
    assert "unhandled error on GET /crash" in caplog.text               # logged where the line names the request


def test_the_upstreams_are_asked_under_the_same_id():
    seen: list[httpx2.Request] = []
    tiler = _tiler(seen)
    app = build_app()

    @app.get("/probe")
    async def probe():
        return await tiler.get_info()

    r = TestClient(app).get("/probe", headers={"X-Request-ID": "chat-7"})

    assert r.status_code == 200
    assert [request.headers["x-request-id"] for request in seen] == ["chat-7"]


def test_a_call_made_for_no_request_carries_no_id():
    seen: list[httpx2.Request] = []
    tiler = _tiler(seen)

    asyncio.run(tiler.get_info())

    assert "x-request-id" not in seen[0].headers


def test_named_work_names_its_calls_and_what_it_starts():
    seen: list[httpx2.Request] = []
    tiler = _tiler(seen)

    async def go():
        with RequestId.scope("upkeep") as name:
            await tiler.get_info()
            started = asyncio.create_task(tiler.get_info())             # e.g. a job the pass resumes

        await started
        await tiler.get_info()                                          # the pass is over

        return name

    name = asyncio.run(go())

    assert re.fullmatch(r"upkeep-[0-9a-f]{12}", name)
    assert [request.headers.get("x-request-id") for request in seen] == [name, name, None]


def test_a_log_line_names_the_request_it_was_written_for(make_client, caplog):
    caplog.handler.addFilter(RequestIdLog())

    try:
        with caplog.at_level(logging.INFO):
            make_client().get("/v1/models/none", headers={"X-Request-ID": "req-9"})
            logging.getLogger("virag").info("between requests")

    finally:
        caplog.handler.filters.clear()

    by_message = {record.getMessage(): record.request_id for record in caplog.records}

    assert by_message["between requests"] == "-"
    access = [record for record in caplog.records if record.name == "virag.access"]
    assert [(record.request_id, record.getMessage().rsplit(" ", 1)[0]) for record in access] == [
        ("req-9", "GET /v1/models/none 404"),
    ]


def test_probes_and_scrapes_are_logged_quietly(make_client, caplog):
    client = make_client()

    with caplog.at_level(logging.DEBUG, logger="virag.access"):
        client.get("/health")
        client.get("/metrics")
        client.get("/v1/models/none")

    assert [(record.levelname, record.getMessage().split(" ")[1]) for record in caplog.records] == [
        ("DEBUG", "/health"), ("DEBUG", "/metrics"), ("INFO", "/v1/models/none"),
    ]

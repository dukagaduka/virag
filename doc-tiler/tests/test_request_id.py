"""The request id: taken from the caller (virag sends its own) or made, returned with
every answer, written into every log line."""

from __future__ import annotations

import logging
import re

import pytest

from tiler.request_id import RequestId, RequestIdLog


async def test_a_request_without_an_id_gets_one(client):
    first, second = await client.get("/healthz"), await client.get("/healthz")

    assert re.fullmatch(r"[0-9a-f]{32}", first.headers["x-request-id"])
    assert first.headers["x-request-id"] != second.headers["x-request-id"]


async def test_the_callers_id_is_kept_and_returned_with_an_error_too(client):
    ok = await client.get("/info", headers={"X-Request-ID": "chat-7"})
    unknown = await client.get("/doc/" + "0" * 64, headers={"X-Request-ID": "chat-7"})

    assert (ok.status_code, ok.headers["x-request-id"]) == (200, "chat-7")
    assert (unknown.status_code, unknown.headers["x-request-id"]) == (404, "chat-7")


@pytest.mark.parametrize("given", ["two words", "a" * 65, "semi;colon"])
async def test_an_id_that_is_not_a_plain_token_is_not_taken(client, given):
    r = await client.get("/healthz", headers={"X-Request-ID": given})

    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["x-request-id"])


async def test_a_log_line_names_the_request_it_was_written_for(client, caplog):
    caplog.handler.addFilter(RequestIdLog())

    try:
        with caplog.at_level(logging.DEBUG, logger="tiler.access"):
            await client.get("/doc/" + "0" * 64 + "/tiles/0", headers={"X-Request-ID": "chat-7"})
            await client.get("/healthz")

    finally:
        caplog.handler.filters.clear()

    lines = [(r.levelname, r.request_id, r.getMessage().rsplit(" ", 1)[0]) for r in caplog.records if r.name == "tiler.access"]

    assert lines[0] == ("INFO", "chat-7", "GET /doc/" + "0" * 64 + "/tiles/0 404")
    assert lines[1][0] == "DEBUG" and lines[1][2] == "GET /healthz 200"       # a probe is quiet


def test_named_work_has_its_own_id():
    assert RequestId.current() is None

    with RequestId.scope("revision") as name:
        assert RequestId.current() == name and re.fullmatch(r"revision-[0-9a-f]{12}", name)

    assert RequestId.current() is None

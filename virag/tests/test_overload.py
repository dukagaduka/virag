"""Overload: a ceiling on what a process serves at once, 503 OVERLOADED above it, and
Retry-After on every 503."""

from __future__ import annotations

import asyncio
import json

import httpx2
import pytest
from prometheus_client import REGISTRY

from virag import errors
from virag.clients.http_service import HttpService
from virag.errors import ApiError
from virag.main import _require_descriptors
from virag.settings import LimitsSettings, RerankerSettings, Settings, SettingsError

from conftest import FakeRetriever, FakeStore, FakeTiler, FakeVLM, build_app, hit_for, make_settings, sample_tile_result


def _settings(**limits) -> Settings:
    settings = make_settings()

    return settings.model_copy(update={"limits_settings": LimitsSettings(**limits)})


def _shed(kind: str) -> float:
    return REGISTRY.get_sample_value("virag_shed_total", {"kind": kind}) or 0.0


class SlowVLM(FakeVLM):
    """Answers when told to, so requests stay in flight for as long as a test wants."""

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()
        self.arrived = 0

    async def complete(self, body: dict):
        self.arrived += 1
        await self.release.wait()

        return await super().complete(body)


async def _client(app) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://virag")


CHAT = {"model": "m", "messages": [{"role": "user", "content": "q"}]}


def test_one_chat_more_than_the_ceiling_is_turned_away_at_once():
    vlm = SlowVLM()
    app = build_app(settings=_settings(max_concurrent_chats=2), vlm=vlm)
    before = _shed("chat")

    async def go():
        async with await _client(app) as http:
            held = [asyncio.create_task(http.post("/v1/chat/completions", json=CHAT)) for _ in range(2)]

            while vlm.arrived < 2:
                await asyncio.sleep(0.005)

            third = await http.post("/v1/chat/completions", json=CHAT, headers={"X-Request-ID": "third"})
            status = await http.get("/health")                          # what has no ceiling still answers

            vlm.release.set()
            answered = await asyncio.gather(*held)
            after = await http.post("/v1/chat/completions", json=CHAT)   # the places are free again

            return third, status, answered, after

    third, status, answered, after = asyncio.run(asyncio.wait_for(go(), 10))

    assert (third.status_code, third.json()["error"]["code"]) == (503, "OVERLOADED")
    assert third.headers["retry-after"] == "1" and third.headers["x-request-id"] == "third"
    assert "2 chat requests at once" in third.json()["error"]["message"]
    assert status.status_code == 200
    assert [answer.status_code for answer in answered] == [200, 200] and after.status_code == 200
    assert _shed("chat") - before == 1


def test_a_request_turned_away_is_not_read():
    vlm = SlowVLM()
    app = build_app(settings=_settings(max_concurrent_chats=1), vlm=vlm)

    async def go():
        async with await _client(app) as http:
            held = asyncio.create_task(http.post("/v1/chat/completions", json=CHAT))

            while vlm.arrived < 1:
                await asyncio.sleep(0.005)

            refused = await http.post("/v1/chat/completions", content=b"this is not even JSON")
            vlm.release.set()
            await held

            return refused

    assert asyncio.run(asyncio.wait_for(go(), 10)).json()["error"]["code"] == "OVERLOADED"   # not 422: nobody looked at the body


def test_a_place_is_freed_whatever_ends_the_request():
    app = build_app(settings=_settings(max_concurrent_chats=1), vlm=FakeVLM())

    @app.post("/boom")
    async def boom():
        raise RuntimeError("never reached: no ceiling here")

    async def go():
        async with await _client(app) as http:
            statuses = []
            statuses.append((await http.post("/v1/chat/completions", content=b"not JSON")).status_code)       # 422
            statuses.append((await http.post("/v1/chat/completions", json={**CHAT, "rag": "yes"})).status_code)  # 422
            statuses.append((await http.post("/v1/chat/completions", json={**CHAT, "stream": True})).status_code)  # a stream, to its end
            statuses.append((await http.post("/v1/chat/completions", json=CHAT)).status_code)

            return statuses

    assert asyncio.run(asyncio.wait_for(go(), 10)) == [422, 422, 200, 200]


class HeldStream(FakeVLM):
    """A stream that sends one chunk and then waits to be told to end."""

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()

    def stream(self, body: dict):
        release = self.release

        class Upstream:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            async def aiter_bytes(self):
                yield b'data: {"choices":[]}\n\n'
                await release.wait()
                yield b"data: [DONE]\n\n"

        class Open:
            async def __aenter__(self):
                return Upstream()

            async def __aexit__(self, *exc):
                return False

        return Open()


class Caller:
    """One request driven over ASGI by hand, so a test can stand in the middle of its answer."""

    def __init__(self, app, path: str, body: dict):
        self.sent: asyncio.Queue = asyncio.Queue()
        self.gone = asyncio.Event()
        raw = json.dumps(body).encode()
        asked = [{"type": "http.request", "body": raw, "more_body": False}]

        async def receive():
            if asked:
                return asked.pop()

            await self.gone.wait()                              # connected and silent, until it hangs up

            return {"type": "http.disconnect"}

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"", "client": ("caller", 1), "server": ("virag", 80),
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())],
        }
        self.task = asyncio.create_task(app(scope, receive, self.sent.put))

    async def first_chunk(self) -> bytes:
        while True:
            message = await self.sent.get()

            if message["type"] == "http.response.body" and message.get("body"):
                return message["body"]


def test_a_stream_holds_its_place_to_its_end():
    vlm = HeldStream()
    app = build_app(settings=_settings(max_concurrent_chats=1), vlm=vlm)

    async def go():
        async with await _client(app) as http:
            streaming = Caller(app, "/v1/chat/completions", {**CHAT, "stream": True})
            first = await streaming.first_chunk()
            during = await http.post("/v1/chat/completions", json=CHAT)     # the stream is still open

            vlm.release.set()
            await streaming.task
            after = await http.post("/v1/chat/completions", json=CHAT)

            return first, during, after

    first, during, after = asyncio.run(asyncio.wait_for(go(), 10))

    assert first.startswith(b"data:")
    assert during.json()["error"]["code"] == "OVERLOADED" and after.status_code == 200


def test_a_caller_who_hangs_up_mid_stream_frees_the_place():
    vlm = HeldStream()                                           # never told to end
    app = build_app(settings=_settings(max_concurrent_chats=1), vlm=vlm)

    async def go():
        async with await _client(app) as http:
            streaming = Caller(app, "/v1/chat/completions", {**CHAT, "stream": True})
            await streaming.first_chunk()
            during = await http.post("/v1/chat/completions", json=CHAT)

            streaming.gone.set()                                 # the caller hangs up
            await asyncio.wait([streaming.task], timeout=5)
            vlm.release.set()                                    # the VLM of the next request answers
            after = await http.post("/v1/chat/completions", json=CHAT)

            return during, after

    during, after = asyncio.run(asyncio.wait_for(go(), 10))

    assert during.json()["error"]["code"] == "OVERLOADED" and after.status_code == 200


def test_enrolls_have_a_ceiling_of_their_own(make_client):
    tiler = FakeTiler(result=sample_tile_result("doc-a", n_tiles=1))
    gate, arrived = asyncio.Event(), []
    stream = tiler.ingest_stream

    async def slow(body, **kwargs):
        arrived.append(1)
        await gate.wait()

        async for event in stream(body, **kwargs):
            yield event

    tiler.ingest_stream = slow
    app = build_app(settings=_settings(max_concurrent_enrolls=1, max_concurrent_chats=1),
                    store=FakeStore(hits=[hit_for("doc-a", 0)]), retriever=FakeRetriever(), tiler=tiler, vlm=FakeVLM())
    form = dict(data={"doc_type": "PDF", "metadata": json.dumps({"name": "A"})}, files={"document": ("f.pdf", b"%PDF-1", "application/pdf")})

    async def go():
        async with await _client(app) as http:
            held = asyncio.create_task(http.post("/enroll", **form))

            while not arrived:
                await asyncio.sleep(0.005)

            second = await http.post("/enroll", **form)
            chat = await http.post("/v1/chat/completions", json=CHAT)     # another kind, another ceiling
            gate.set()

            return second, chat, await held

    second, chat, first = asyncio.run(asyncio.wait_for(go(), 10))

    assert (second.status_code, second.json()["error"]["code"]) == (503, "OVERLOADED")
    assert chat.status_code == 200 and first.status_code == 200


# ---------------------------------------------------------------------------
# Retry-After
# ---------------------------------------------------------------------------

def test_every_503_says_when_to_come_back():
    assert ApiError(status_code=503, message="x").headers == {"Retry-After": "5"}
    assert errors.not_ready("x").headers == {"Retry-After": "5"}
    assert errors.not_ready("x", retry_after=30).headers == {"Retry-After": "30"}
    assert errors.overloaded("x").headers == {"Retry-After": "1"} and errors.overloaded("x").code == "OVERLOADED"
    assert ApiError(status_code=502, message="x").headers is None       # only "not now" promises a later


class _Service(HttpService):

    async def check_connection(self) -> None:
        pass

    async def ping(self) -> None:
        pass


@pytest.mark.parametrize("named, passed_on", [("30", "30"), ("0", "1"), ("100000", "300"), (None, "5"), ("soon", "5")])
def test_an_upstream_that_says_how_long_it_is_away_is_passed_on(named, passed_on):
    svc = _Service("http://up", max_retries=0, timeout=5, connect_timeout=5, max_connections=4, max_concurrency=0, backoff_base=0, backoff_cap=0)
    headers = {"Retry-After": named} if named is not None else {}
    svc.http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: httpx2.Response(503, headers=headers, json={})))

    with pytest.raises(ApiError) as exc:
        asyncio.run(svc._request("GET", "http://up/x", action="the test"))

    assert exc.value.status_code == 503 and exc.value.headers == {"Retry-After": passed_on}


def test_a_503_reaches_the_client_with_its_retry_after(make_client):
    retriever = FakeRetriever()

    async def down(texts, *, bulk=False):
        raise errors.not_ready("Cannot reach http://retriever/v1/embeddings during embedding")

    retriever.embed_texts = down
    client = make_client(vlm=FakeVLM(), store=FakeStore(), retriever=retriever, tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={**CHAT, "rag": True})

    assert (r.status_code, r.headers["retry-after"]) == (503, "5")


# ---------------------------------------------------------------------------
# descriptors
# ---------------------------------------------------------------------------

def test_the_settings_say_how_many_descriptors_they_can_need():
    settings = make_settings()                                   # no reranker: three pools of 100, Valkey's 64

    assert settings.descriptors_needed == 64 + 8 + 300 + 64 + 64

    with_reranker = settings.model_copy(update={"reranker_settings": RerankerSettings(base_url="http://reranker", top_n=3)})

    assert with_reranker.descriptors_needed == settings.descriptors_needed + 100
    assert _settings(max_concurrent_chats=1000).descriptors_needed == settings.descriptors_needed + 936


def test_startup_is_refused_below_the_descriptors_the_settings_need(monkeypatch, caplog):
    settings = make_settings()
    monkeypatch.setattr("virag.main.resource.getrlimit", lambda which: (settings.descriptors_needed - 1, 4096))

    with pytest.raises(SettingsError, match="may open 499 files but its settings need up to 500"):
        _require_descriptors(settings)

    assert "FATAL" in caplog.text and "ulimits: nofile" in caplog.text

    monkeypatch.setattr("virag.main.resource.getrlimit", lambda which: (settings.descriptors_needed, 4096))
    _require_descriptors(settings)                               # exactly enough


def test_limits_come_from_the_environment(monkeypatch):
    for name, value in {
        "QDRANT_VECTOR_SIZE": "4", "VALKEY_URL": "redis://v:6379/0", "VLM_BASE_URL": "http://vlm/v1", "VLM_MODEL_NAME": "vlm",
        "VIRAG_MAX_CONCURRENT_CHATS": "200", "VIRAG_MAX_CONCURRENT_ENROLLS": "2",
    }.items():
        monkeypatch.setenv(name, value)

    limits = Settings.from_env().limits_settings

    assert (limits.max_concurrent_chats, limits.max_concurrent_enrolls) == (200, 2)

    monkeypatch.setenv("VIRAG_MAX_CONCURRENT_CHATS", "0")

    with pytest.raises(SettingsError, match="VIRAG_MAX_CONCURRENT_CHATS"):
        Settings.from_env()

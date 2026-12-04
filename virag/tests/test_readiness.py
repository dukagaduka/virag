"""/ready: what the backends answer right now — asked, not assumed."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import httpx2
import pytest

from virag.clients.tiler_client import TilerClient
from virag.clients.vlm_client import VLMClient
from virag.errors import ApiError
from virag.readiness import Readiness

from conftest import FakeBinding
from test_http_service import _HTTP, _mock, _run


class _Backend:
    """A backend as the probe sees it: it answers, or `away` says how it does not."""

    def __init__(self):
        self.asked = 0
        self.away: Exception | None = None
        self.delay = 0.0
        self.breaker = SimpleNamespace(resting=False)           # the reranker's

    async def ping(self) -> None:
        self.asked += 1
        await asyncio.sleep(self.delay)

        if self.away is not None:
            raise self.away

    serving_physical = ping                                     # what the store is asked


_UNREACHABLE = ApiError(status_code=503, message="Cannot reach http://backend:8000/v1/models during the ping", details={"error": "ConnectError()"})
_TIMED_OUT = ApiError(status_code=503, message="Timed out waiting for http://backend:8000/v1/models during the ping")
_FAILING = ApiError(status_code=503, message="Upstream failed", details={"upstream_status": 503})
_REFUSING = ApiError(status_code=502, message="Upstream refused the ping", details={"upstream_status": 401})

_NAMES = ("store", "valkey", "tiler", "retriever", "vlm", "reranker")


def _readiness(*, reranker: bool = True, binding=None) -> tuple[Readiness, SimpleNamespace]:
    backends = SimpleNamespace(**{name: _Backend() for name in _NAMES})

    readiness = Readiness(
        backends.store, backends.valkey, backends.tiler, backends.retriever, backends.vlm,
        backends.reranker if reranker else None,
        binding if binding is not None else FakeBinding(),
    )

    return readiness, backends


def _report(readiness: Readiness) -> dict:
    return asyncio.run(readiness.report())


def test_ready_when_every_backend_answers():
    readiness, backends = _readiness()

    assert _report(readiness) == {
        "status": "ready",
        "backends": {"qdrant": "ok", "tiler": "ok", "retriever": "ok", "vlm": "ok", "valkey": "ok", "reranker": "ok"},
        "collection": "ok",
    }
    assert [getattr(backends, name).asked for name in _NAMES] == [1] * 6


@pytest.mark.parametrize("backend, name", [("store", "qdrant"), ("tiler", "tiler"), ("retriever", "retriever"), ("vlm", "vlm")])
@pytest.mark.parametrize("away, state", [
    (_UNREACHABLE, "unreachable"),
    (_TIMED_OUT, "no answer"),
    (_FAILING, "answers 503"),
    (_REFUSING, "answers 401"),                                 # its key was changed under a running process
    (RuntimeError("Qdrant alias `c` is missing"), "failing"),
])
def test_not_ready_without_a_backend_a_chat_with_rag_needs(backend, name, away, state):
    readiness, backends = _readiness()
    getattr(backends, backend).away = away

    report = _report(readiness)

    assert report["status"] == "not ready" and report["backends"][name] == state
    assert [other for other, said in report["backends"].items() if said != "ok"] == [name]   # the others are named ok


def test_the_answer_names_states_not_addresses():
    """The route is open: what a backend said, with its URL, goes to the log only."""
    readiness, backends = _readiness()
    backends.vlm.away = _UNREACHABLE

    assert "http" not in str(_report(readiness))


@pytest.mark.parametrize("backend", ["valkey", "reranker"])
def test_valkey_and_the_reranker_are_told_and_do_not_decide(backend):
    """Without Valkey chats are still answered; the reranker is optional by design."""
    readiness, backends = _readiness()
    getattr(backends, backend).away = _UNREACHABLE

    report = _report(readiness)

    assert report["status"] == "ready" and report["backends"][backend] == "unreachable"


def test_the_reranker_is_off_or_resting():
    off, _ = _readiness(reranker=False)
    resting, backends = _readiness()
    backends.reranker.breaker.resting = True

    assert _report(off)["backends"]["reranker"] == "off"
    assert _report(resting)["backends"]["reranker"] == "resting" and _report(resting)["status"] == "ready"


def test_a_collection_another_retriever_built_is_told_and_does_not_take_the_process_out():
    """POST /revision is the way out, and it has to reach this very process."""
    readiness, _ = _readiness(binding=FakeBinding(fits=False))

    report = _report(readiness)

    assert report["status"] == "ready" and report["collection"] == "RETRIEVER_MISMATCH"


def test_a_backend_that_does_not_answer_in_time_is_away(monkeypatch):
    monkeypatch.setattr(Readiness, "CHECK_TIMEOUT_SEC", 0.02)
    readiness, backends = _readiness()
    backends.tiler.delay = 5                                    # alive and silent

    async def go():
        started = asyncio.get_running_loop().time()
        report = await readiness.report()

        return report, asyncio.get_running_loop().time() - started

    report, took = asyncio.run(go())

    assert report["status"] == "not ready" and report["backends"]["tiler"] == "no answer"
    assert took < 1                                             # the probe does not wait the backend out


def test_the_backends_are_asked_once_for_many_probes_and_again_when_the_answer_is_old():
    readiness, backends = _readiness()

    async def go():
        first = await asyncio.gather(*(readiness.report() for _ in range(10)))   # ten probes at once
        again = await readiness.report()                                         # and one right after
        asked_fresh = backends.vlm.asked

        readiness._taken_at -= Readiness.FRESH_SEC                               # the answer has aged
        backends.vlm.away = _UNREACHABLE
        aged = await readiness.report()

        return first, again, asked_fresh, aged

    first, again, asked_fresh, aged = asyncio.run(go())

    assert all(report is again for report in first) and asked_fresh == 1
    assert aged["status"] == "not ready" and backends.vlm.asked == 2


def test_a_change_is_logged_once_with_what_the_backend_said(caplog):
    readiness, backends = _readiness()

    async def look():
        readiness._taken_at -= Readiness.FRESH_SEC

        return await readiness.report()

    async def go():
        backends.tiler.away = _UNREACHABLE
        await look()
        await look()                                            # away, and still away
        backends.tiler.away = None
        await look()
        await look()                                            # back, and still there

    with caplog.at_level(logging.INFO):
        asyncio.run(go())

    messages = [record.message for record in caplog.records]

    assert len(messages) == 2
    assert messages[0].startswith("ready: tiler is away (unreachable): Cannot reach http://backend:8000")
    assert messages[1] == "ready: tiler answers again"


# ---------------------------------------------------------------------------
# the route, and what the real clients ask
# ---------------------------------------------------------------------------
def test_the_route_answers_200_or_503_with_the_report(make_client):
    client = make_client()
    readiness, backends = _readiness()
    client.app.state.readiness = readiness

    ok = client.get("/ready")
    assert ok.status_code == 200 and ok.json()["status"] == "ready"

    readiness._taken_at -= Readiness.FRESH_SEC
    backends.store.away = _UNREACHABLE

    away = client.get("/ready")
    assert away.status_code == 503 and away.json()["backends"]["qdrant"] == "unreachable"


def test_an_openai_upstream_is_pinged_at_models_once():
    vlm = VLMClient("http://vlm/v1", "m", "k", max_retries=3, **_HTTP)
    seen = _mock(vlm, lambda req, n: httpx2.Response(503, json={"error": "loading"}))

    with pytest.raises(ApiError):
        _run(vlm.ping())

    assert [(req.method, req.url.path) for req in seen] == [("GET", "/v1/models")]   # no replay: asked often
    assert seen[0].headers["authorization"] == "Bearer k"


def test_the_tiler_is_pinged_at_readyz_once():
    tiler = TilerClient("http://tiler", max_retries=3, **_HTTP)
    seen = _mock(tiler, lambda req, n: httpx2.Response(503, json={"status": "revising"}))

    with pytest.raises(ApiError) as exc:
        _run(tiler.ping())

    assert [(req.method, req.url.path) for req in seen] == [("GET", "/readyz")]
    assert exc.value.details["upstream_status"] == 503          # a tiler revising its corpus is away too

"""RetrieverClient: batching, single-item fallback, bulk concurrency/priority, startup probes."""

from __future__ import annotations

import asyncio
import json

import httpx2
import pytest

from virag.clients.retriever_client import RetrieverClient
from virag.errors import ApiError

from test_http_service import _HTTP, _RETRIEVER, _mock, _run


DIM = 3


def _retriever(**kwargs) -> RetrieverClient:
    options = {"max_retries": 0, **_RETRIEVER, **_HTTP, **kwargs}

    return RetrieverClient("http://retriever/v1", "retriever", "k", **options)


def _count(body: dict) -> int:
    """How many vectors a well-behaved upstream returns for this request body."""
    if "input" in body:
        return len(body["input"])

    messages = body["messages"]

    return len(messages) if isinstance(messages[0], list) else 1


def _ok(body: dict, dim: int = DIM) -> httpx2.Response:
    n = _count(body)

    return httpx2.Response(200, json={"data": [
        {"index": i, "embedding": [float(i)] * dim} for i in reversed(range(n))
    ]})


def _models(req) -> httpx2.Response | None:
    if req.url.path.endswith("/models"):
        return httpx2.Response(200, json={"data": [{"id": "retriever"}]})

    return None


def _bodies(seen) -> list[dict]:
    return [json.loads(req.content) for req in seen if req.url.path.endswith("/embeddings")]


# ---------------------------------------------------------------------------
# embedding requests
# ---------------------------------------------------------------------------

def test_texts_split_into_batches_in_order():
    retriever = _retriever(batch_size=2)
    seen = _mock(retriever, lambda req, n: _ok(json.loads(req.content)))

    vectors = _run(retriever.embed_texts(["a", "b", "c", "d", "e"]))

    assert [len(body["input"]) for body in _bodies(seen)] == [2, 2, 1]
    assert vectors == [[0.0] * DIM, [1.0] * DIM, [0.0] * DIM, [1.0] * DIM, [0.0] * DIM]


def test_images_batched_as_conversations_when_supported():
    retriever = _retriever(batch_size=2, image_batching="on")
    seen = _mock(retriever, lambda req, n: _ok(json.loads(req.content)))

    vectors = _run(retriever.embed_images(["x", "y", "z"]))

    bodies = _bodies(seen)
    assert len(vectors) == 3
    assert isinstance(bodies[0]["messages"][0], list) and len(bodies[0]["messages"]) == 2
    assert bodies[1]["messages"][0]["role"] == "user"                 # lone image: plain conversation


def test_images_one_per_request_when_batching_off():
    retriever = _retriever(batch_size=8, image_batching="off")
    seen = _mock(retriever, lambda req, n: _ok(json.loads(req.content)))

    _run(retriever.embed_images(["x", "y", "z"]))

    assert len(_bodies(seen)) == 3
    assert all(body["messages"][0]["role"] == "user" for body in _bodies(seen))


def test_rejected_batch_falls_back_to_single_items():
    retriever = _retriever(batch_size=4)

    def handler(req, n):
        body = json.loads(req.content)
        return httpx2.Response(400) if len(body["input"]) > 1 else _ok(body)

    seen = _mock(retriever, handler)

    vectors = _run(retriever.embed_texts(["a", "b", "c"]))

    assert len(vectors) == 3
    assert [len(body["input"]) for body in _bodies(seen)] == [3, 1, 1, 1]


def test_rejected_single_item_is_the_callers_to_change():
    retriever = _retriever(batch_size=4)
    said = {"error": {"message": "This model's maximum context length is 8192 tokens", "type": "BadRequestError", "code": 400}}

    def handler(req, n):
        body = json.loads(req.content)
        return httpx2.Response(400, json=said) if "bad" in body["input"] else _ok(body)

    _mock(retriever, handler)

    with pytest.raises(ApiError) as exc:
        _run(retriever.embed_texts(["a", "bad"]))

    # Not "come back later": the same input would be rejected again.
    assert (exc.value.status_code, exc.value.code) == (422, "UNPROCESSABLE")
    assert exc.value.message == "The retriever rejected an input: This model's maximum context length is 8192 tokens"
    assert exc.value.details["upstream_status"] == 400


@pytest.mark.parametrize("body, said", [
    (b'{"detail": "too long"}', "{'detail': 'too long'}"),
    (b"plain text from a proxy", "plain text from a proxy"),
    (b"", "status 413"),
])
def test_a_rejection_is_told_in_the_upstreams_words_whatever_its_shape(body, said):
    retriever = _retriever(batch_size=4)
    _mock(retriever, lambda req, n: httpx2.Response(413, content=body))

    with pytest.raises(ApiError) as exc:
        _run(retriever.embed_texts(["one"]))

    assert (exc.value.status_code, exc.value.message) == (422, f"The retriever rejected an input: {said}")


@pytest.mark.parametrize("upstream, status", [(401, 502), (404, 502), (500, 503)])
def test_a_retriever_that_refuses_us_or_fails_is_not_the_callers_fault(upstream, status):
    retriever = _retriever(batch_size=4, max_retries=0)
    _mock(retriever, lambda req, n: httpx2.Response(upstream, json={"error": "x"}))

    with pytest.raises(ApiError) as exc:
        _run(retriever.embed_texts(["one"]))

    assert exc.value.status_code == status and exc.value.details["upstream_status"] == upstream


def test_transient_failure_retries_the_batch_not_singles():
    retriever = _retriever(batch_size=4, max_retries=1)

    def handler(req, n):
        return httpx2.Response(503) if n == 1 else _ok(json.loads(req.content))

    seen = _mock(retriever, handler)

    _run(retriever.embed_texts(["a", "b"]))

    assert [len(body["input"]) for body in _bodies(seen)] == [2, 2]


def test_vector_count_mismatch_is_an_error():
    retriever = _retriever(batch_size=4)
    _mock(retriever, lambda req, n: httpx2.Response(200, json={"data": [{"index": 0, "embedding": [0.0]}]}))

    with pytest.raises(ApiError) as exc:
        _run(retriever.embed_texts(["a", "b"]))

    assert exc.value.status_code == 422


def test_priority_only_on_bulk_and_only_when_configured():
    retriever = _retriever(bulk_priority=10)
    seen = _mock(retriever, lambda req, n: _ok(json.loads(req.content)))

    _run(retriever.embed_texts(["query"]))
    _run(retriever.embed_texts(["ingest"], bulk=True))

    query, ingest = _bodies(seen)
    assert "priority" not in query
    assert ingest["priority"] == 10

    portable = _retriever(bulk_priority=0)
    seen = _mock(portable, lambda req, n: _ok(json.loads(req.content)))

    _run(portable.embed_texts(["ingest"], bulk=True))

    assert "priority" not in _bodies(seen)[0]


def test_bulk_calls_respect_max_concurrency_queries_bypass_it():
    retriever = _retriever(batch_size=1, max_concurrency=2, image_batching="off")
    in_flight = {"now": 0, "peak": 0}

    async def handler(req, n):
        in_flight["now"] += 1
        in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        await asyncio.sleep(0.01)
        in_flight["now"] -= 1

        return _ok(json.loads(req.content))

    _mock(retriever, handler)

    _run(retriever.embed_images(["i"] * 8, bulk=True))
    assert in_flight["peak"] == 2

    in_flight["peak"] = 0
    _run(retriever.embed_images(["i"] * 8))
    assert in_flight["peak"] > 2


# ---------------------------------------------------------------------------
# check_connection probes
# ---------------------------------------------------------------------------

def test_check_auto_detects_batching_and_dimension():
    retriever = _retriever()
    _mock(retriever, lambda req, n: _models(req) or _ok(json.loads(req.content)))

    _run(retriever.check_connection())

    assert retriever.dimension == DIM
    assert retriever.batch_images is True


def test_check_auto_falls_back_when_batch_rejected():
    retriever = _retriever()

    def handler(req, n):
        if _models(req):
            return _models(req)

        body = json.loads(req.content)
        return httpx2.Response(400) if _count(body) > 1 and "messages" in body else _ok(body)

    _mock(retriever, handler)

    _run(retriever.check_connection())

    assert retriever.batch_images is False


def test_check_on_requires_batch_support():
    retriever = _retriever(image_batching="on")

    def handler(req, n):
        if _models(req):
            return _models(req)

        body = json.loads(req.content)
        return httpx2.Response(400) if "messages" in body and _count(body) > 1 else _ok(body)

    _mock(retriever, handler)

    with pytest.raises(ApiError, match="batched image"):
        _run(retriever.check_connection())


def test_check_rejects_model_without_image_support():
    retriever = _retriever(image_batching="off")

    def handler(req, n):
        if _models(req):
            return _models(req)

        body = json.loads(req.content)
        return httpx2.Response(400) if "messages" in body else _ok(body)

    _mock(retriever, handler)

    with pytest.raises(ApiError, match="image inputs"):
        _run(retriever.check_connection())


def test_check_rejects_mismatched_image_dimension():
    retriever = _retriever()

    def handler(req, n):
        if _models(req):
            return _models(req)

        body = json.loads(req.content)
        return _ok(body, dim=DIM + 1) if "messages" in body else _ok(body)

    _mock(retriever, handler)

    with pytest.raises(ApiError, match="-d image vectors"):
        _run(retriever.check_connection())


def test_check_rejects_unsupported_priority():
    retriever = _retriever(bulk_priority=10)

    def handler(req, n):
        if _models(req):
            return _models(req)

        body = json.loads(req.content)
        return httpx2.Response(400) if "priority" in body else _ok(body)

    _mock(retriever, handler)

    with pytest.raises(ApiError, match="scheduling-policy priority"):
        _run(retriever.check_connection())


def test_bulk_rides_out_a_stalled_upstream_queries_do_not():
    def stall_once():
        state = {"stalled": False}

        def handler(req, n):
            if not state["stalled"]:
                state["stalled"] = True
                raise httpx2.ReadTimeout("stalled", request=req)
            return _ok(json.loads(req.content))

        return handler

    bulk = _retriever(max_retries=2)
    _mock(bulk, stall_once())
    assert len(_run(bulk.embed_texts(["a"], bulk=True))) == 1

    query = _retriever(max_retries=2)
    _mock(query, stall_once())
    with pytest.raises(ApiError, match="Timed out"):
        _run(query.embed_texts(["a"]))


# ---------------------------------------------------------------------------
# the signature
# ---------------------------------------------------------------------------
def test_signature_is_the_vectors_of_the_fixed_question_and_the_fixed_page():
    retriever = _retriever()

    def handle(req, n):
        body = json.loads(req.content)
        vector = [1.0, 0.0, 0.0] if "input" in body else [0.0, 1.0, 0.0]

        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": vector}]})

    seen = _mock(retriever, handle)

    assert _run(retriever.signature()) == {"text": [1.0, 0.0, 0.0], "image": [0.0, 1.0, 0.0]}

    bodies = [json.loads(req.content) for req in seen]
    text = next(body for body in bodies if "input" in body)
    image = next(body for body in bodies if "messages" in body)

    assert text["input"] == [RetrieverClient.SIGNATURE_TEXT]
    assert image["messages"][0]["content"][0]["image_url"]["url"] == f"data:image/jpeg;base64,{RetrieverClient.SIGNATURE_IMAGE}"
    assert "priority" not in text and "priority" not in image          # not bulk: asked as a chat asks


def test_the_probe_page_is_a_real_tile():
    """A JPEG of a tile's size ships with the package: what the signature is taken from
    must never change, or every bound collection reads as another retriever's."""
    import base64, hashlib

    tile = base64.b64decode(RetrieverClient.SIGNATURE_IMAGE)

    assert tile[:3] == b"\xff\xd8\xff" and len(tile) > 50_000
    assert hashlib.sha256(tile).hexdigest() == "182ca0ae56541980668f3eea05ab54e7e075827f9fce21349b60343b32e35565"
    assert hashlib.sha256(RetrieverClient.SIGNATURE_TEXT.encode()).hexdigest() == "48ad4f806ee83211cd2d99edafd1c153a514e7b72ad49dbbf088b75ce7f38f1b"

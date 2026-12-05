"""/v1/chat/completions end-to-end through the router with fake backends."""

from __future__ import annotations

import json

import pytest

from virag.errors import ApiError, bad_gateway, unprocessable

from conftest import FakeBinding, FakeRetriever, FakeStore, FakeStreamResponse, FakeTiler, FakeVLM, FakeVLMResponse, hit_for


def _rag_store():
    return FakeStore(hits=[hit_for("doc-a", 0), hit_for("doc-a", 1)])


def test_passthrough_without_rag(make_client):
    vlm = FakeVLM()
    client = make_client(vlm=vlm, store=FakeStore(), retriever=FakeRetriever(), tiler=FakeTiler())

    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    r = client.post("/v1/chat/completions", json=body)

    assert r.status_code == 200
    # forwarded untouched, no retrieval happened
    assert vlm.complete_bodies[0]["messages"] == body["messages"]
    assert "sources" not in r.json()


def test_rag_over_a_collection_another_retriever_built_is_409(make_client):
    """The query's vector would not compare with the stored ones: no search, no answer
    from whatever it would find. A chat without RAG does not touch the collection."""
    vlm, retriever, store = FakeVLM(), FakeRetriever(), _rag_store()
    client = make_client(vlm=vlm, store=store, retriever=retriever, tiler=FakeTiler(), binding=FakeBinding(fits=False))
    question = {"model": "m", "messages": [{"role": "user", "content": "what is revenue"}]}

    r = client.post("/v1/chat/completions", json={**question, "rag": True})

    assert r.status_code == 409 and r.json()["error"]["code"] == "RETRIEVER_MISMATCH"
    assert retriever.text_calls == [] and store.queries == [] and vlm.complete_bodies == []

    assert client.post("/v1/chat/completions", json=question).status_code == 200


def test_rag_injects_tiles(make_client):
    vlm, retriever, tiler = FakeVLM(), FakeRetriever(), FakeTiler()
    client = make_client(vlm=vlm, store=_rag_store(), retriever=retriever, tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "what is revenue"}], "rag": True,
    })

    assert r.status_code == 200
    assert retriever.text_calls == [["what is revenue"]]           # query embedded once
    assert tiler.get_tile_calls == [("doc-a", 0), ("doc-a", 1)]

    sent = vlm.complete_bodies[0]
    assert "rag" not in sent                                  # trigger stripped before upstream
    content = sent["messages"][-1]["content"]
    assert content[0] == {"type": "text", "text": "FRAME"}   # default framing_text
    assert [p for p in content if p.get("type") == "image_url"].__len__() == 2
    assert content[-1] == {"type": "text", "text": "what is revenue"}


def test_rag_sources_in_json(make_client):
    tiler = FakeTiler()
    tiler.doc_metadata = {"doc-a": {"name": "Doc A"}}
    client = make_client(vlm=FakeVLM(), store=_rag_store(), retriever=FakeRetriever(), tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    sources = r.json()["sources"]
    assert [s["tile_num"] for s in sources] == [0, 1]
    assert sources[0] == {"name": "Doc A", "doc_id": "doc-a", "tile_num": 0, "score": 0.9}
    assert tiler.metadata_calls == ["doc-a"]                 # the name comes from the tiler, once per doc


def test_rag_source_without_a_name_goes_by_its_doc_id(make_client):
    tiler = FakeTiler()
    tiler.doc_metadata = {"doc-a": {"project": "x"}}         # enrolled with allow_missing_name
    store = FakeStore(hits=[hit_for("doc-a", 0), hit_for("doc-b", 0)])   # doc-b: the tiler will not say
    client = make_client(vlm=FakeVLM(), store=store, retriever=FakeRetriever(), tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    assert [s["name"] for s in r.json()["sources"]] == ["doc-a", "doc-b"]


def test_rag_without_sources_asks_the_tiler_for_no_names(make_client):
    tiler = FakeTiler()
    client = make_client(vlm=FakeVLM(), store=_rag_store(), retriever=FakeRetriever(), tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}], "rag": True,
    })

    assert r.status_code == 200 and tiler.metadata_calls == []


def test_rag_retriever_defaults_reach_qdrant(make_client):
    store = _rag_store()
    client = make_client(vlm=FakeVLM(), store=store, retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}], "rag": True,
    })

    assert r.status_code == 200
    assert store.queries == [{"top_k": 5, "score_threshold": None}]   # RETRIEVER_TOP_K / RETRIEVER_THRESHOLD


def test_rag_overrides_reach_qdrant(make_client):
    store, tiler = _rag_store(), FakeTiler()
    client = make_client(vlm=FakeVLM(), store=store, retriever=FakeRetriever(), tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "rag": {"top_k": 1, "retriever_threshold": 0.5},
    })

    assert r.status_code == 200
    assert store.queries == [{"top_k": 1, "score_threshold": 0.5}]    # the threshold is Qdrant's, not ours
    assert tiler.get_tile_calls == [("doc-a", 0)]


def test_rag_integrity_mismatch_skips_tile(make_client):
    # a hit whose stored image_hash does NOT match what the tiler regenerates
    bad_hit = hit_for("doc-a", 0, image_hash="deadbeef")
    vlm = FakeVLM()
    client = make_client(vlm=vlm, store=FakeStore(hits=[bad_hit]),
                         retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    # the tile was dropped: nothing injected, no sources
    assert vlm.complete_bodies[0]["messages"][-1]["content"] == "q"
    assert r.json()["sources"] == []


def test_rag_tile_without_hash_is_skipped(make_client):
    # a point that carries no image_hash cannot be checked, so it is not trusted
    hashless = hit_for("doc-a", 0, image_hash=None)
    vlm = FakeVLM()
    client = make_client(vlm=vlm, store=FakeStore(hits=[hashless]),
                         retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    assert vlm.complete_bodies[0]["messages"][-1]["content"] == "q"
    assert r.json()["sources"] == []


def test_rag_render_version_mismatch_fails_the_request(make_client):
    # embedded from rv-old, while the tiler now renders rv-test
    stale = hit_for("doc-a", 0, render_version="rv-old")
    vlm = FakeVLM()
    client = make_client(vlm=vlm, store=FakeStore(hits=[hit_for("doc-a", 1), stale]),
                         retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}], "rag": {},
    })

    assert r.status_code == 409
    assert r.json()["error"]["code"] == "RENDER_VERSION_MISMATCH"
    assert vlm.complete_bodies == []                                    # never answered without tiles


class _RefusingTiler(FakeTiler):
    """get_tile fails as HttpService would map the tiler's `status` (None = unreachable)."""

    def __init__(self, status):
        super().__init__()
        self.status = status

    async def get_tile(self, doc_id, tile_num, *, render_version=None, bulk=False) -> bytes:
        details = {"error": "ConnectError()"} if self.status is None else {"upstream_status": self.status}
        raise ApiError(status_code=503, message="Upstream failed", details=details)


def _ask(make_client, tiler, vlm):
    client = make_client(vlm=vlm, store=_rag_store(), retriever=FakeRetriever(), tiler=tiler)

    return client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}], "rag": {},
    })


def test_rag_tiler_not_ready_fails_the_request(make_client):
    for status in (503, None):                                          # revising, unreachable
        vlm = FakeVLM()
        r = _ask(make_client, _RefusingTiler(status), vlm)

        assert r.status_code == 503, status
        assert r.json()["error"]["code"] == "NOT_READY"
        assert vlm.complete_bodies == []


def test_rag_tile_refused_by_the_tiler_is_skipped(make_client):
    vlm = FakeVLM()
    r = _ask(make_client, _RefusingTiler(410), vlm)                     # e.g. quarantined

    assert r.status_code == 200
    assert vlm.complete_bodies[0]["messages"][-1]["content"] == "q"


@pytest.mark.parametrize("status, named, told", [
    (503, None, "5"),                                                   # a 503 always says when to come back
    (503, "40", "40"),                                                  # the model's own word, when it has one
    (429, "7", "7"),
    (429, None, None),
    (400, None, None),
])
@pytest.mark.parametrize("stream", [False, True])
def test_an_error_of_the_vlm_is_passed_on_as_it_is_and_says_when_to_come_back(make_client, status, named, told, stream):
    said = b'{"error":{"message":"the model is loading","type":"upstream"}}'
    headers = {"retry-after": named} if named is not None else {}

    vlm = FakeVLM(
        complete_response=FakeVLMResponse(status_code=status, content=said, headers=headers),
        stream_response=FakeStreamResponse([said], status_code=status, content_type="application/json", headers=headers),
    )
    client = make_client(vlm=vlm, store=FakeStore(), retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": stream})

    assert r.status_code == status and r.content == said
    assert r.headers.get("retry-after") == told


def test_rag_without_query_text_is_422(make_client):
    client = make_client(vlm=FakeVLM(), store=_rag_store(), retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "system", "content": "only system"}], "rag": True,
    })

    assert r.status_code == 422
    assert r.json()["error"]["code"] == "UNPROCESSABLE"


def test_streaming_sources_spliced_before_done(make_client):
    vlm = FakeVLM(stream_chunks=[b"data: {\"choices\":[{}]}\n\n", b"data: [DONE]\n\n"])
    client = make_client(vlm=vlm, store=_rag_store(), retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "stream": True, "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    text = r.text
    assert '"sources"' in text
    assert text.index('"sources"') < text.index("[DONE]")     # spliced before the sentinel


@pytest.mark.parametrize("upstream", [401, 403])
def test_a_tiler_that_refuses_virag_fails_the_request_instead_of_answering_without_tiles(make_client, upstream):
    """The tiler's key was changed under a running virag: no tile will come for any hit."""
    tiler, vlm = FakeTiler(), FakeVLM()

    async def refused(doc_id, tile_num, *, render_version=None, bulk=False):
        raise bad_gateway("Upstream http://tiler/doc/x/tiles/0 refused the tile fetch", upstream_status=upstream)

    tiler.get_tile = refused
    client = make_client(vlm=vlm, store=_rag_store(), retriever=FakeRetriever(), tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}], "rag": {"include_sources": True},
    })

    assert (r.status_code, r.json()["error"]["code"]) == (502, "UPSTREAM_FAILURE")
    assert "TILER_API_KEY" in r.json()["error"]["message"] and r.json()["error"]["details"]["upstream_status"] == upstream
    assert vlm.complete_bodies == []                                   # never answered from the model's own knowledge


@pytest.mark.parametrize("upstream", [404, 409, 410])
def test_a_tile_the_tiler_will_not_give_is_only_that_tile(make_client, upstream):
    """Gone from the tiler, being ingested again, quarantined: the other tiles are good."""
    tiler, vlm = FakeTiler(), FakeVLM()
    fetch = tiler.get_tile

    async def one_refused(doc_id, tile_num, *, render_version=None, bulk=False):
        if tile_num == 0:
            raise bad_gateway("Upstream http://tiler/doc/x/tiles/0 refused the tile fetch", upstream_status=upstream)

        return await fetch(doc_id, tile_num, render_version=render_version, bulk=bulk)

    tiler.get_tile = one_refused
    client = make_client(vlm=vlm, store=_rag_store(), retriever=FakeRetriever(), tiler=tiler)

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}], "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    assert [source["tile_num"] for source in r.json()["sources"]] == [1]


def test_a_question_the_retriever_rejects_is_the_callers_422(make_client):
    retriever = FakeRetriever()

    async def too_long(texts, *, bulk=False):
        raise unprocessable("The retriever rejected an input: maximum context length is 8192 tokens", upstream_status=400)

    retriever.embed_texts = too_long
    vlm = FakeVLM()
    client = make_client(vlm=vlm, store=_rag_store(), retriever=retriever, tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "a very long question"}], "rag": True,
    })

    assert (r.status_code, r.json()["error"]["code"]) == (422, "UNPROCESSABLE")
    assert "maximum context length" in r.json()["error"]["message"]
    assert vlm.complete_bodies == []                                   # the VLM was never asked


def test_invalid_json_body_is_422(make_client):
    client = make_client(vlm=FakeVLM(), store=FakeStore(), retriever=FakeRetriever(), tiler=FakeTiler())
    r = client.post("/v1/chat/completions", content="not json",
                    headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_non_object_body_is_422(make_client):
    client = make_client(vlm=FakeVLM(), store=FakeStore(), retriever=FakeRetriever(), tiler=FakeTiler())
    r = client.post("/v1/chat/completions", content=json.dumps([1, 2, 3]),
                    headers={"content-type": "application/json"})
    assert r.status_code == 422

"""The relay of a streamed answer: the sources go in right before the `[DONE]` line,
however the upstream cut its stream into chunks."""

from __future__ import annotations

import asyncio

import pytest

from virag.api.chat_completions import DONE, _relay

from conftest import FakeRetriever, FakeStore, FakeStreamResponse, FakeTiler, FakeVLM, hit_for


SOURCES = [{"name": "Doc A", "doc_id": "doc-a", "tile_num": 0, "score": 0.9}]
EVENT = b'data: {"object":"chat.completion.chunk","choices":[],"sources":[{"name":"Doc A","doc_id":"doc-a","tile_num":0,"score":0.9}]}\n\n'

TOKENS = b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
STREAM = TOKENS + b"data: [DONE]\n\n"
SPLICED = TOKENS + EVENT + b"data: [DONE]\n\n"


def _relayed(chunks: list[bytes], sources=SOURCES) -> list[bytes]:
    async def go():
        return [chunk async for chunk in _relay(FakeStreamResponse(chunks), sources)]

    return asyncio.run(go())


@pytest.mark.parametrize("cut", range(len(STREAM) + 1))
def test_the_sources_go_before_done_wherever_the_stream_is_cut(cut):
    assert b"".join(_relayed([STREAM[:cut], STREAM[cut:]])) == SPLICED


def test_a_stream_that_comes_byte_by_byte_is_spliced_the_same():
    assert b"".join(_relayed([STREAM[i:i + 1] for i in range(len(STREAM))])) == SPLICED


@pytest.mark.parametrize("first, second", [(3, 7), (len(TOKENS) + 1, len(TOKENS) + 6), (len(TOKENS) - 1, len(TOKENS) + 11)])
def test_done_cut_in_three_is_still_found(first, second):
    assert b"".join(_relayed([STREAM[:first], STREAM[first:second], STREAM[second:]])) == SPLICED


def test_the_same_characters_inside_an_answer_are_not_the_end():
    """A model may well say `data: [DONE]` — explaining SSE, quoting a log."""
    told = b'data: {"choices":[{"delta":{"content":"the stream ends with data: [DONE] on a line"}}]}\n\n'
    stream = told + b"data: [DONE]\n\n"

    for cut in range(len(stream) + 1):
        assert b"".join(_relayed([stream[:cut], stream[cut:]])) == told + EVENT + b"data: [DONE]\n\n"


def test_a_stream_of_done_alone_gets_its_sources():
    assert b"".join(_relayed([b"data: [DONE]\n\n"])) == EVENT + b"data: [DONE]\n\n"


def test_a_stream_without_done_still_ends_with_the_sources():
    assert b"".join(_relayed([TOKENS[:20], TOKENS[20:]])) == TOKENS + EVENT
    assert b"".join(_relayed([TOKENS + b"dat"])) == TOKENS + b"dat" + EVENT        # what was held is not lost


def test_a_chunk_that_ends_an_event_is_passed_on_at_once():
    """Nothing of a whole event is held back for the next chunk: no token waits for the one after it."""
    events = [b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n']
    passed: list[bytes] = []

    class OneAtATime:

        async def aiter_bytes(self):
            for event in events:
                yield event
                assert b"".join(passed).endswith(event)                # out before the next one came

            yield b"data: [DONE]\n\n"

    async def go():
        async for chunk in _relay(OneAtATime(), SOURCES):
            passed.append(chunk)

    asyncio.run(go())

    assert b"".join(passed) == b"".join(events) + EVENT + b"data: [DONE]\n\n"


def test_only_what_may_begin_done_is_held():
    relayed = _relayed([TOKENS + DONE[:4], DONE[4:] + b"\n\n"])

    assert relayed[0] == TOKENS and b"".join(relayed) == SPLICED


def test_without_sources_the_stream_is_passed_untouched():
    chunks = [STREAM[:10], STREAM[10:40], STREAM[40:]]

    assert _relayed(chunks, sources=None) == chunks


def test_a_cut_done_reaches_the_client_after_its_sources(make_client):
    vlm = FakeVLM(stream_chunks=[TOKENS + b"data: [DO", b"NE]\n\n"])
    client = make_client(vlm=vlm, store=FakeStore(hits=[hit_for("doc-a", 0)]), retriever=FakeRetriever(), tiler=FakeTiler())

    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "q"}],
        "stream": True, "rag": {"include_sources": True},
    })

    assert r.status_code == 200
    assert r.text.count("[DONE]") == 1 and r.text.index('"sources"') < r.text.index("data: [DONE]")
    assert r.text.endswith("data: [DONE]\n\n")

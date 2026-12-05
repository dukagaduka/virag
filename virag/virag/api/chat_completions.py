"""POST /v1/chat/completions: the request goes to the VLM as it came, except for its
`rag` field — with it, the Rag puts the tiles the question is answered from into the last
user message, and the answer may carry their `sources`."""

from __future__ import annotations

import logging
import time
from contextlib import AsyncExitStack

import httpx2
import orjson
from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse

from virag import metrics
from virag.clients.http_service import HttpService
from virag.errors import ApiError, unprocessable
from virag.responses import OrjsonResponse


log = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/v1/chat/completions",
    summary="OpenAI-compatible chat completions; enables pixel-RAG when a `rag` field is present",
    operation_id="chatCompletions",
)
async def chat_completions(request: Request):

    body = await _read_body(request)
    rag = request.app.state.rag

    rag_config = rag.config(body.pop("rag", None))

    sources = None
    if rag_config is not None:
        # The query's vector must compare with the stored ones.
        await request.app.state.binding.require_retriever()

        sources = await rag.augment(body.get("messages", []), rag_config)

    vlm = request.app.state.vlm

    if body.get("stream"):
        return await _stream_response(vlm, body, sources)

    return await _complete_response(vlm, body, sources)


# ---------------------------------------------------------------------------
# Upstream passthrough
# ---------------------------------------------------------------------------

async def _complete_response(vlm, body: dict, sources: list[dict] | None) -> Response:
    response = await vlm.complete(body)
    media_type = response.headers.get("content-type", "application/json")

    if response.status_code == 200 and sources is not None:
        try:
            data = orjson.loads(response.content)
            data["sources"] = sources

            return OrjsonResponse(status_code=200, content=data)

        except ValueError:
            pass

    return _passed_on(response, response.content, media_type)


async def _stream_response(vlm, body: dict, sources: list[dict] | None) -> Response:
    stack = AsyncExitStack()
    started = time.monotonic()
    response = await stack.enter_async_context(vlm.stream(body))

    media_type = response.headers.get("content-type", "text/event-stream")

    if response.status_code >= 400:
        content = await response.aread()
        await stack.aclose()

        return _passed_on(response, content, media_type)

    async def generate():
        first = True

        try:
            async for chunk in _relay(response, sources):
                if first:
                    metrics.VLM_FIRST_CHUNK_SECONDS.observe(time.monotonic() - started)
                    first = False

                yield chunk

        except httpx2.RequestError as e:
            # The upstream VLM stalled past its read deadline or dropped the stream
            # mid-response. Whatever streamed so far has already reached the client;
            # log and end the SSE cleanly rather than letting the error surface as an
            # unhandled ASGI exception (which hard-closes the connection and cascades
            # into a client-side abort of the request).
            log.warning("upstream vlm stream interrupted mid-relay: %r", e)

        finally:
            await stack.aclose()

    return StreamingResponse(generate(), status_code=200, media_type=media_type)


def _passed_on(response, content: bytes, media_type: str) -> Response:
    """The upstream's answer as it is, an error too. It says when to come back if the
    upstream did — and a 503 always does, like every 503 of virag's own."""
    wait = HttpService.told_to_wait(response)

    if wait is None and response.status_code == 503:
        wait = ApiError.RETRY_AFTER_SEC

    headers = {"Retry-After": str(wait)} if wait is not None else None

    return Response(content=content, status_code=response.status_code, media_type=media_type, headers=headers)


# The line an OpenAI-compatible stream ends with.
DONE = b"data: [DONE]"


async def _relay(response, sources: list[dict] | None):
    """Relay upstream SSE chunks; when sources are requested, splice a final chunk
    carrying them just before the `[DONE]` line (as the `usage` chunk is).

    The upstream cuts its stream into chunks wherever it likes, so `[DONE]` may arrive
    in two of them: bytes that could be its beginning are held until the next chunk
    tells. A chunk that ends an event holds nothing back, so nothing is delayed. The
    line counts only at a line's start: the same characters inside an answer's text are
    the answer.
    """
    if sources is None:
        async for chunk in response.aiter_bytes():
            yield chunk

        return

    sources_event = (
        b"data: "
        + orjson.dumps({"object": "chat.completion.chunk", "choices": [], "sources": sources})
        + b"\n\n"
    )

    spliced = False
    held = b""                                              # a tail that may be the beginning of DONE
    before = b"\n"                                          # the byte before `held`: a stream begins at a line's start

    async for chunk in response.aiter_bytes():
        if spliced:
            yield chunk
            continue

        data = held + chunk
        at = _done_at(data, before)

        if at is not None:
            if at:
                yield data[:at]

            yield sources_event
            yield data[at:]

            spliced, held = True, b""
            continue

        keep = _done_begun(data)
        ready, held = data[:len(data) - keep], data[len(data) - keep:]

        if ready:
            before = ready[-1:]

            yield ready

    if not spliced:
        if held:
            yield held

        yield sources_event


def _done_at(data: bytes, before: bytes) -> int | None:
    """Where the DONE line starts in `data` — at a line's start only; `before` is the
    byte that precedes `data`."""
    at = data.find(DONE)

    while at >= 0:
        if (data[at - 1:at] if at else before) == b"\n":
            return at

        at = data.find(DONE, at + 1)

    return None


def _done_begun(data: bytes) -> int:
    """How many bytes at the end of `data` could be the beginning of DONE."""
    for length in range(min(len(DONE) - 1, len(data)), 0, -1):
        if data.endswith(DONE[:length]):
            return length

    return 0


# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------

async def _read_body(request: Request) -> dict:
    raw = await request.body()

    try:
        body = orjson.loads(raw)

    except ValueError as e:
        raise unprocessable("Request body must be valid JSON", base_message=str(e)) from e

    if not isinstance(body, dict):
        raise unprocessable("Request body must be a JSON object")

    return body

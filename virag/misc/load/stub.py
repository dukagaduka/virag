"""Stub upstreams for the load stand: the retriever, the reranker and the VLM in one
process, each with a capacity and a latency instead of a GPU.

virag sees three OpenAI-compatible services (`/v1/models`, `/v1/embeddings`, `/score`,
`/v1/chat/completions`) that take as long as they are told to and queue what does not
fit — so a load run measures virag, not a model. The answers are deterministic: a
vector and a score are derived from the content, a completion is a fixed line.

Each role holds `<ROLE>_CAPACITY` requests at once; the rest wait, as requests to a busy
vLLM do. `POST /_stub/faults` makes a role fail, hang or slow down while a run goes on;
`GET /_stub/stats` says what each role served and how many it held at its peak.

    retriever  /v1/embeddings         EMBED_CAPACITY, EMBED_ITEM_MS per text or image;
                                      a text longer than EMBED_MAX_CHARS is rejected (400),
                                      as a model rejects what does not fit its context
    reranker   /score                 SCORE_CAPACITY, SCORE_ITEM_MS per image
    vlm        /v1/chat/completions   VLM_CAPACITY, VLM_TTFB_MS, then VLM_TOKENS × VLM_TOKEN_MS
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import orjson
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse


DIM = int(os.environ.get("STUB_VECTOR_SIZE", "64"))
MODELS = ("stub-retriever", "stub-reranker", "stub-vlm")
ANSWER = "The load stand answers every question with this line."


@dataclass
class Role:
    """One upstream: how many requests it holds at once, and what it is told to do wrong."""

    capacity: int
    slots: asyncio.Semaphore = field(init=False)

    served: int = 0
    failed: int = 0
    held: int = 0
    peak: int = 0

    down: bool = False                  # every request answers 503
    hangs: bool = False                 # every request waits, unanswered, for as long as this is set
    refuses: int = 0                    # every request answers this status (401, 404 …)
    error_rate: float = 0.0             # this share of requests answers 500
    extra_ms: float = 0.0               # added to every request


    def __post_init__(self):
        self.slots = asyncio.Semaphore(self.capacity)


    async def serve(self, work_ms: float) -> Response | None:
        """Hold a slot for `work_ms`; a Response instead of None is the fault to answer with."""
        if self.down or self.refuses:
            self.failed += 1

            return _error(self.refuses or 503, "the stub refuses" if self.refuses else "the stub is down")

        # Alive and silent: whoever asked sits out its own read timeout.
        while self.hangs:
            await asyncio.sleep(0.2)

        async with self.slots:
            self.held += 1
            self.peak = max(self.peak, self.held)

            try:
                await asyncio.sleep((work_ms + self.extra_ms) / 1000)

            finally:
                self.held -= 1

        if random.random() < self.error_rate:
            self.failed += 1

            return _error(500, "the stub was told to fail")

        self.served += 1

        return None


def _env(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


ROLES = {
    "retriever": Role(int(_env("EMBED_CAPACITY", 8))),
    "reranker": Role(int(_env("SCORE_CAPACITY", 4))),
    "vlm": Role(int(_env("VLM_CAPACITY", 8))),
}
EMBED_ITEM_MS = _env("EMBED_ITEM_MS", 15)
EMBED_MAX_CHARS = int(_env("EMBED_MAX_CHARS", 4000))
SCORE_ITEM_MS = _env("SCORE_ITEM_MS", 30)
VLM_TTFB_MS = _env("VLM_TTFB_MS", 300)
VLM_TOKENS = int(_env("VLM_TOKENS", 48))
VLM_TOKEN_MS = _env("VLM_TOKEN_MS", 10)

app = FastAPI(title="virag load stub")


def _json(content, status: int = 200) -> Response:
    return Response(orjson.dumps(content), status_code=status, media_type="application/json")


def _error(status: int, message: str) -> Response:
    return _json({"error": {"message": message, "type": "stub"}}, status)


def _digest(value) -> bytes:
    return hashlib.sha256(orjson.dumps(value)).digest()


def _vector(unit) -> list[float]:
    """A unit vector that depends on the content and on nothing else."""
    seed = int.from_bytes(_digest(unit)[:8], "big")
    vector = np.random.default_rng(seed).standard_normal(DIM)

    return (vector / np.linalg.norm(vector)).tolist()


@app.get("/v1/models")
async def models():
    return _json({"object": "list", "data": [{"id": name, "object": "model"} for name in MODELS]})


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = orjson.loads(await request.body())

    if "input" in body:
        units = body["input"] if isinstance(body["input"], list) else [body["input"]]
    else:
        messages = body["messages"]
        # One conversation, or a batch of them (vLLM's extension).
        units = messages if messages and isinstance(messages[0], list) else [messages]

    if any(isinstance(unit, str) and len(unit) > EMBED_MAX_CHARS for unit in units):
        return _error(400, f"This model's maximum context length is {EMBED_MAX_CHARS} characters")

    fault = await ROLES["retriever"].serve(EMBED_ITEM_MS * len(units))
    if fault is not None:
        return fault

    return _json({"object": "list", "data": [
        {"object": "embedding", "index": index, "embedding": _vector(unit)} for index, unit in enumerate(units)
    ]})


@app.post("/score")
async def score(request: Request):
    body = orjson.loads(await request.body())
    documents = body["documents"]

    fault = await ROLES["reranker"].serve(SCORE_ITEM_MS * len(documents))
    if fault is not None:
        return fault

    return _json({"object": "list", "data": [
        {"index": index, "object": "score", "score": _digest([body["queries"], document])[0] / 255}
        for index, document in enumerate(documents)
    ]})


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = orjson.loads(await request.body())
    tokens = min(int(body.get("max_tokens") or VLM_TOKENS), VLM_TOKENS)
    role = ROLES["vlm"]

    if not body.get("stream"):
        fault = await role.serve(VLM_TTFB_MS + tokens * VLM_TOKEN_MS)
        if fault is not None:
            return fault

        return _json({
            "id": "chatcmpl-stub", "object": "chat.completion", "created": int(time.time()), "model": "stub-vlm",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ANSWER}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": tokens, "total_tokens": tokens},
        })

    # The slot is held for the prefill only; the tokens then come at their own pace.
    fault = await role.serve(VLM_TTFB_MS)
    if fault is not None:
        return fault

    words = ANSWER.split(" ")

    async def stream():
        for index in range(tokens):
            delta = {"content": words[index % len(words)] + " "}
            chunk = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]}

            yield b"data: " + orjson.dumps(chunk) + b"\n\n"
            await asyncio.sleep(VLM_TOKEN_MS / 1000)

        # Cut in two, as a network may cut it: whoever looks for the line must not count on one piece.
        yield b"data: [DO"
        await asyncio.sleep(0.005)
        yield b"NE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/_stub/faults")
async def faults(request: Request):
    """`{"vlm": {"down": true}, "reranker": {"error_rate": 0.2, "extra_ms": 500}, "retriever":
    {"refuses": 401}}`, `{"reranker": {"hangs": true}}`; a role left out stays as it is, `{}`
    for a role clears its faults."""
    for name, wanted in orjson.loads(await request.body()).items():
        role = ROLES[name]
        role.down = bool(wanted.get("down", False))
        role.hangs = bool(wanted.get("hangs", False))
        role.refuses = int(wanted.get("refuses", 0))
        role.error_rate = float(wanted.get("error_rate", 0.0))
        role.extra_ms = float(wanted.get("extra_ms", 0.0))

    return await stats()


@app.get("/_stub/stats")
async def stats():
    return _json({name: {
        "capacity": role.capacity, "served": role.served, "failed": role.failed, "held": role.held, "peak": role.peak,
        "down": role.down, "hangs": role.hangs, "refuses": role.refuses, "error_rate": role.error_rate, "extra_ms": role.extra_ms,
    } for name, role in ROLES.items()})

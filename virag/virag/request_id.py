"""The request id: one name for everything done for a request.

A caller may name its request itself (`X-Request-ID`); a name that is not a short plain
token is not taken, and the request gets a fresh one. The id is in every log line
written for the request, in every request virag makes to the tiler, the retriever, the reranker and the VLM for it, and
goes back to the caller with the answer — an error included.

Work nobody asked for by a request names itself (`RequestId.scope`): its log lines, and
what it asks of the others, carry that name.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import ClassVar, Iterator


log = logging.getLogger("virag.access")


class RequestId:
    """ASGI middleware: the request's id for as long as it is being answered, and the
    one line that says how it ended (the server's own access log cannot name it)."""

    HEADER = "X-Request-ID"

    # What a caller may name its request: anything else could be a log line of its own.
    VALID = re.compile(r"[A-Za-z0-9._-]{1,64}")

    # Asked every few seconds by the probes and Prometheus: their lines are DEBUG.
    QUIET = ("/health", "/ready", "/metrics")

    _current: ClassVar[ContextVar[str | None]] = ContextVar("request_id", default=None)


    def __init__(self, app):

        self.app = app


    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        given = dict(scope["headers"]).get(self.HEADER.lower().encode(), b"").decode("latin-1")
        request_id = given if self.VALID.fullmatch(given) else self.new()

        # Never reset: a request is answered in a task of its own, and what answers its
        # failure outside this middleware still names it.
        self._current.set(request_id)

        status = 500                                            # the app raised before answering
        started = time.monotonic()

        async def named(message):
            nonlocal status

            if message["type"] == "http.response.start":
                status = message["status"]
                name = self.HEADER.lower().encode()
                headers = [(key, value) for key, value in message.get("headers", ()) if key.lower() != name]
                message = {**message, "headers": [*headers, (name, request_id.encode())]}

            await send(message)

        try:
            await self.app(scope, receive, named)

        finally:
            level = logging.DEBUG if scope["path"] in self.QUIET else logging.INFO
            log.log(level, "%s %s %d %.3fs", scope["method"], scope["path"], status, time.monotonic() - started)


    @classmethod
    def current(cls) -> str | None:
        """The id of the request (or the named work) this code runs for, if any."""
        return cls._current.get()


    @classmethod
    @contextmanager
    def scope(cls, kind: str) -> Iterator[str]:
        """Name a piece of work no request asked for: `<kind>-<random>`."""
        token = cls._current.set(f"{kind}-{cls.new()[:12]}")

        try:
            yield cls._current.get()  # type: ignore[misc]

        finally:
            cls._current.reset(token)


    @staticmethod
    def new() -> str:
        return uuid.uuid4().hex


class RequestIdLog(logging.Filter):
    """Puts the id into every log record as `request_id` (`-` outside any request)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = RequestId.current() or "-"

        return True

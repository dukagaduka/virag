"""ASGI middleware: what wraps every request virag answers."""

from __future__ import annotations

import time

from virag import metrics
from virag.errors import overloaded
from virag.responses import OrjsonResponse


class RequestMetrics:
    """Counts a request and times it to the end of its response — a streamed answer to
    its last chunk. The label is the route's path as declared, never the path asked for:
    one that matched no route is `unmatched`."""

    # Scraping is not traffic.
    SILENT = ("/metrics",)


    def __init__(self, app):

        self.app = app


    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in self.SILENT:
            return await self.app(scope, receive, send)

        status = "500"                                          # the app raised before answering

        async def record(message):
            nonlocal status

            if message["type"] == "http.response.start":
                status = str(message["status"])

            await send(message)

        started = time.monotonic()
        # The route is known only once the router has matched it, so the gauge counts
        # under the asked path's own label only if it is a route.
        route_at_entry = self._known(scope)
        metrics.INFLIGHT.labels(route_at_entry).inc()

        try:
            await self.app(scope, receive, record)

        finally:
            route = self._route(scope)

            metrics.INFLIGHT.labels(route_at_entry).dec()
            metrics.REQUESTS.labels(route, status).inc()
            metrics.REQUEST_SECONDS.labels(route).observe(time.monotonic() - started)


    @classmethod
    def _route(cls, scope) -> str:
        """The matched route's declared path; a request answered before the router saw
        it goes by the path it asked for, if that is a route."""
        route = scope.get("route")

        return getattr(route, "path", None) or cls._known(scope)


    @staticmethod
    def _known(scope) -> str:
        """The asked path if it is one of the app's plain routes — what the in-flight
        gauge can know before the router has run."""
        app = scope.get("app")
        paths = {getattr(route, "path", None) for route in getattr(app, "routes", ())}

        return scope["path"] if scope["path"] in paths else "unmatched"


class Admission:
    """Serves at most so many requests of a kind at once and turns the next one away —
    503 OVERLOADED with Retry-After, before its body is read — instead of letting it wait.

    Whatever waits inside a process holds its body, its tiles and a connection, and is
    answered late; without a ceiling an overload fills the memory and uses up the
    descriptors, and then nothing is answered at all. The ceilings are the settings'
    (`VIRAG_MAX_CONCURRENT_CHATS`, `VIRAG_MAX_CONCURRENT_ENROLLS`), per process. A request
    counts from its first byte to the last of its answer — a stream to its end — and is
    counted out whatever ends it. Everything else is never turned away: the status of a
    revision, a rollback, the probes and the metrics answer under any load.
    """

    # The routes with a ceiling, and the setting that holds it.
    KINDS = {
        "/v1/chat/completions": ("chat", "max_concurrent_chats"),
        "/enroll": ("enroll", "max_concurrent_enrolls"),
    }


    def __init__(self, app):

        self.app = app
        self.serving = {kind: 0 for kind, _ in self.KINDS.values()}


    async def __call__(self, scope, receive, send):
        settings = getattr(scope["app"].state, "settings", None) if scope["type"] == "http" else None

        if settings is None or scope["path"] not in self.KINDS:
            return await self.app(scope, receive, send)

        kind, setting = self.KINDS[scope["path"]]
        ceiling = getattr(settings.limits_settings, setting)

        if self.serving[kind] >= ceiling:
            metrics.SHED.labels(kind).inc()
            error = overloaded(f"This virag process serves {ceiling} {kind} requests at once and all are taken")

            return await OrjsonResponse(error.body(), error.status_code, error.headers)(scope, receive, send)

        self.serving[kind] += 1

        try:
            await self.app(scope, receive, send)

        finally:
            self.serving[kind] -= 1

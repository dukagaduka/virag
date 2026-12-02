"""ASGI middleware: what wraps every request virag answers."""

from __future__ import annotations

import time

from virag import metrics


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
        entered = self._known(scope)
        metrics.INFLIGHT.labels(entered).inc()

        try:
            await self.app(scope, receive, record)

        finally:
            route = self._route(scope)

            metrics.INFLIGHT.labels(entered).dec()
            metrics.REQUESTS.labels(route, status).inc()
            metrics.REQUEST_SECONDS.labels(route).observe(time.monotonic() - started)


    @staticmethod
    def _route(scope) -> str:
        """The matched route's declared path."""
        route = scope.get("route")

        return getattr(route, "path", None) or "unmatched"


    @staticmethod
    def _known(scope) -> str:
        """The asked path if it is one of the app's plain routes — what the in-flight
        gauge can know before the router has run."""
        app = scope.get("app")
        paths = {getattr(route, "path", None) for route in getattr(app, "routes", ())}

        return scope["path"] if scope["path"] in paths else "unmatched"

"""Shared HTTP transport for every upstream service virag talks to.

One long-lived pooled client per upstream, retries with jittered backoff for
transient failures, and a single mapping of transport/status errors to ApiError.
Concrete clients never touch the HTTP library's exceptions directly.
"""

from __future__ import annotations

import asyncio
import random
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Collection
from contextlib import asynccontextmanager
from typing import Any, Callable, ClassVar

import httpx2
import orjson

from virag import metrics
from virag.request_id import RequestId
from virag.errors import ApiError, bad_gateway, not_found, not_ready, unprocessable
from virag.settings import HttpSettings, UpstreamSettings


class HttpService(ABC):
    """An upstream reached over one pooled, keep-alive HTTP client."""

    # What the upstream is called in the metrics.
    name: ClassVar[str] = "upstream"

    # Upstream replies that signal a transient overload/outage worth replaying.
    RETRY_STATUSES = frozenset({429, 502, 503, 504})

    # Transport failures where the request can be safely replayed. ReadTimeout and
    # PoolTimeout are deliberately absent: a slow upstream or our own exhausted pool
    # only gets worse under extra load.
    RETRY_ERRORS = (
        httpx2.ConnectError,
        httpx2.ConnectTimeout,
        httpx2.RemoteProtocolError,
        httpx2.ReadError,
        httpx2.WriteError,
    )

    # TCP keepalive on every connection. An upstream that vanished without closing it —
    # its host or the network went down — is found dead by the kernel after 10 s of
    # silence and 3 unanswered probes 5 s apart, and the pending read fails at once;
    # the read timeout, which must cover the upstream's longest silence, is left for
    # one that is alive and stuck.
    SOCKET_OPTIONS = (
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10),
        (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5),
        (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3),
    )


    def __init__(
        self,
        base_url: str,
        *,
        timeout: float,
        connect_timeout: float,
        max_connections: int,
        max_retries: int,
        backoff_base: float,
        backoff_cap: float,
        max_concurrency: int,
        headers: dict | None = None,
    ):

        self.base_url        = base_url
        self.max_retries     = max_retries
        self.max_concurrency = max_concurrency
        self.backoff_base    = backoff_base
        self.backoff_cap     = backoff_cap

        # 0 = unlimited; otherwise cap concurrent upstream calls made under `_guard`
        # so this process cannot bury the upstream under its own load.
        self._semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency > 0 else None

        # `timeout` bounds read/write/pool waits (a read deadline is the max silence
        # between bytes, not the whole request); connecting is held to its own,
        # shorter deadline. Keep-alive is sized to the pool so connections are reused.
        # The transport is our own for the sake of its socket options; with it the
        # client takes no proxy from the environment.
        self.http = httpx2.AsyncClient(
            timeout=httpx2.Timeout(timeout, connect=connect_timeout),
            transport=httpx2.AsyncHTTPTransport(
                limits=httpx2.Limits(
                    max_connections=max_connections,
                    max_keepalive_connections=max_connections,
                ),
                socket_options=self.SOCKET_OPTIONS,
            ),
            headers=headers,
        )


    @staticmethod
    def http_options(us: UpstreamSettings, hs: HttpSettings) -> dict:
        """The transport options of the constructor as an upstream's settings give them."""
        return {
            "timeout": us.timeout_sec,
            "connect_timeout": us.connect_timeout_sec,
            "max_connections": us.max_connections,
            "max_concurrency": us.max_concurrency,
            "max_retries": us.max_retries,
            "backoff_base": hs.backoff_base_sec,
            "backoff_cap": hs.backoff_cap_sec,
        }


    @abstractmethod
    async def check_connection(self) -> None:
        """Verify the upstream is reachable and usable; raise ApiError otherwise."""


    @abstractmethod
    async def ping(self) -> None:
        """The cheapest call that proves the upstream is there and takes this process's
        requests; raise ApiError otherwise. One attempt, no replay: the readiness probe
        asks often, and an upstream that is away must not be asked four times as often."""


    async def close(self) -> None:
        await self.http.aclose()


    @asynccontextmanager
    async def _guard(self):
        """Hold one concurrency slot when a ceiling is configured; a no-op otherwise.
        The slot is shared by every caller of this client, retries included."""
        if self._semaphore is None:
            yield

            return

        metrics.UPSTREAM_WAITING.labels(self.name).inc()
        started = time.monotonic()

        try:
            await self._semaphore.acquire()

        finally:
            metrics.UPSTREAM_WAITING.labels(self.name).dec()
            metrics.UPSTREAM_WAIT_SECONDS.labels(self.name).observe(time.monotonic() - started)

        try:
            yield

        finally:
            self._semaphore.release()


    async def send(
        self,
        method: str,
        url: str,
        *,
        retry: bool = True,
        retry_read_timeouts: bool = False,
        stream: bool = False,
        **kwargs,
    ) -> httpx2.Response:
        """Send one request, replaying it on a transient failure (RETRY_ERRORS or a
        RETRY_STATUSES reply) with jittered exponential backoff.

        A read timeout is replayed only with `retry_read_timeouts`: for interactive
        calls a slow upstream only gets slower under replays, but an idempotent bulk
        call (already capped in concurrency) should ride out an upstream that stalls
        now and then rather than fail its whole batch.

        The final response is returned whatever its status, so passthrough callers
        can relay it verbatim. A `stream=True` response must be closed by the caller.
        A `json=` body is serialized once, by orjson, and reused by every attempt.
        The request carries the id of the request it is made for (`X-Request-ID`).
        """
        attempts = self.max_retries + 1 if retry else 1
        attempt = 0

        kwargs = self._named(self._encode_json(kwargs))

        retryable = self.RETRY_ERRORS + (httpx2.ReadTimeout,) if retry_read_timeouts else self.RETRY_ERRORS

        outcome = "aborted"                                     # left as it is when this side gives the call up
        started = time.monotonic()
        metrics.UPSTREAM_INFLIGHT.labels(self.name).inc()

        try:
            while True:
                last = attempt >= attempts - 1

                try:
                    # Rebuilt on every attempt: a multipart body cannot be replayed.
                    request = self.http.build_request(method, url, **kwargs)
                    response = await self.http.send(request, stream=stream)

                except retryable:
                    if last:
                        raise

                    metrics.UPSTREAM_RETRIES.labels(self.name).inc()
                    await asyncio.sleep(self._backoff(attempt))

                    attempt += 1
                    continue

                if last or response.status_code not in self.RETRY_STATUSES:
                    outcome = self._outcome(response)

                    return response

                delay = self._retry_after(response) or self._backoff(attempt)

                metrics.UPSTREAM_RETRIES.labels(self.name).inc()
                await response.aclose()
                await asyncio.sleep(delay)

                attempt += 1

        except httpx2.TimeoutException:
            outcome = "timeout"
            raise

        except httpx2.RequestError:
            outcome = "unreachable"
            raise

        finally:
            metrics.UPSTREAM_INFLIGHT.labels(self.name).dec()
            metrics.UPSTREAM_SECONDS.labels(self.name).observe(time.monotonic() - started)
            metrics.UPSTREAM_REQUESTS.labels(self.name, outcome).inc()


    async def _request(
        self,
        method: str,
        url: str,
        *,
        action: str,
        retry: bool = True,
        retry_read_timeouts: bool = False,
        passthrough_statuses: Collection[int] = (),
        **kwargs,
    ) -> httpx2.Response:
        """`send` that requires a 2xx: an unreachable upstream becomes an ApiError(503)
        naming the `action`, an error status the error `_status_error` makes of it.
        Statuses listed in `passthrough_statuses` are returned instead, for the caller
        to handle."""
        try:
            response = await self.send(
                method,
                url,
                retry=retry,
                retry_read_timeouts=retry_read_timeouts,
                **kwargs,
            )

        except httpx2.RequestError as e:
            raise self._transport_error(url, action, e) from e

        if not response.is_success and response.status_code not in passthrough_statuses:
            raise self._status_error(url, action, response)

        return response


    @asynccontextmanager
    async def _stream(
        self,
        method: str,
        url: str,
        *,
        action: str,
        retry: bool = True,
        passthrough_statuses: Collection[int] = (),
        **kwargs,
    ):
        """Open a streaming request that must answer 2xx and yield the live response;
        it is always closed on exit. Statuses listed in `passthrough_statuses` are
        yielded instead, for the caller to handle. Errors while *reading* the body
        surface in the caller as the HTTP library's RequestError."""
        try:
            response = await self.send(method, url, retry=retry, stream=True, **kwargs)

        except httpx2.RequestError as e:
            raise self._transport_error(url, action, e) from e

        try:
            if not response.is_success and response.status_code not in passthrough_statuses:
                await response.aread()

                raise self._status_error(url, action, response)

            yield response

        finally:
            await response.aclose()


    def _json(
        self,
        response: httpx2.Response,
        *,
        action: str,
        parse: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Decode a JSON body, optionally reshaping it with `parse`; a malformed body or
        an unexpected structure becomes an ApiError(422)."""
        try:
            data = orjson.loads(response.content)

            return parse(data) if parse is not None else data

        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise unprocessable(
                f"Cannot decode {response.url} response or unexpected response structure during {action}",
                base_message=str(e),
            ) from e


    @staticmethod
    def _named(kwargs: dict) -> dict:
        """The request with the id of what it is made for, so the upstream's log names it too."""
        request_id = RequestId.current()

        if request_id is None:
            return kwargs

        return {**kwargs, "headers": {**(kwargs.get("headers") or {}), RequestId.HEADER: request_id}}


    @staticmethod
    def _outcome(response: httpx2.Response) -> str:
        """How a call that got an answer ended, for the metrics."""
        if response.status_code >= 500:
            return "server_error"

        return "client_error" if response.status_code >= 400 else "ok"


    @staticmethod
    def _encode_json(kwargs: dict) -> dict:
        """Swap a `json=` body for orjson-encoded `content=` (httpx2 would use stdlib json,
        far slower on tile- and vector-sized bodies, and on the event loop)."""
        if "json" not in kwargs:
            return kwargs

        body = kwargs.pop("json")
        headers = {**(kwargs.pop("headers", None) or {}), "Content-Type": "application/json"}

        return {**kwargs, "content": orjson.dumps(body), "headers": headers}


    @staticmethod
    def _transport_error(
        url: str,
        action: str,
        error: httpx2.RequestError,
        *,
        status_code: int = 503,
        **details,
    ) -> ApiError:
        """ApiError (503 unless told otherwise) for a transport failure — a timeout is
        told apart from an unreachable upstream, since a reachable-but-silent server
        needs other action. `details` are added to the error's."""
        if isinstance(error, httpx2.TimeoutException):
            message = f"Timed out waiting for {url} during {action}"
        else:
            message = f"Cannot reach {url} during {action}"

        return ApiError(
            status_code=status_code,
            message=message,
            details={"error": repr(error), **details},
        )


    @classmethod
    def _status_error(cls, url: str, action: str, response: httpx2.Response) -> ApiError:
        """The error for an upstream that answered with an error status: 503 while it may
        yet answer (its own 5xx, 408, 429 — worth coming back for), 502 when it refuses
        what virag sent (any other 4xx: a wrong key, model or route, a contract that
        does not fit — waiting changes nothing)."""
        if cls.transient(response.status_code):
            return not_ready(
                f"Upstream {url} failed during {action}",
                retry_after=cls._told_to_wait(response),
                **cls._upstream_details(response),
            )

        return bad_gateway(f"Upstream {url} refused {action}", **cls._upstream_details(response))


    @staticmethod
    def _told_to_wait(response: httpx2.Response) -> int | None:
        """The upstream's own Retry-After in whole seconds (at most five minutes), if it
        named one: it knows how long it will be away — the tiler during its revision, say."""
        try:
            seconds = float(response.headers.get("retry-after", ""))

        except ValueError:
            return None

        return int(min(max(seconds, 1), 300))


    @staticmethod
    def transient(status: int) -> bool:
        """An error status an upstream may get over by itself: its own failure, a timeout, a throttle."""
        return status >= 500 or status in (408, 429)


    @classmethod
    def _upstream_details(cls, response: httpx2.Response) -> dict:
        """What an upstream answered with, as an error's details."""
        return {"upstream_status": response.status_code, "upstream_error": cls._error_body(response)}


    @staticmethod
    def _error_body(response: httpx2.Response):
        """A response's body as parsed JSON if possible, else its raw text."""
        try:
            return orjson.loads(response.content)

        except ValueError:
            return response.text


    def _backoff(self, attempt: int) -> float:
        """Full-jitter exponential backoff: uniform over [0, min(cap, base * 2^attempt)]."""
        return random.uniform(0, min(self.backoff_cap, self.backoff_base * 2 ** attempt))


    def _retry_after(self, response: httpx2.Response) -> float | None:
        """A numeric `Retry-After` (seconds), capped at the backoff ceiling."""
        try:
            seconds = float(response.headers.get("retry-after", ""))

        except ValueError:
            return None

        return min(max(seconds, 0.0), self.backoff_cap)


class OpenAIService(HttpService):
    """An OpenAI-compatible upstream (vLLM or hosted): Bearer auth on every request
    and a `/models` check that the configured model is actually served."""

    # A 1x1 PNG (base64) — the smallest valid image to probe how a model takes image inputs.
    PROBE_IMAGE = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )


    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str,
        **http_options,
    ):

        super().__init__(
            base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            **http_options,
        )

        self.model_name = model_name


    @property
    def models_route(self) -> str:
        return f"{self.base_url}/models"


    @staticmethod
    def image_part(b64: str, image_mime: str = "image/jpeg") -> dict:
        """An image as a part of a chat message's content: a base64 data URL."""
        return {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}}


    async def ping(self) -> None:
        await self._request("GET", self.models_route, action="the ping", retry=False)


    async def check_connection(self) -> None:
        response = await self._request("GET", self.models_route, action="the check")
        models = self._json(response, action="the check", parse=self._model_ids)

        if self.model_name not in models:
            raise not_found(f"Model {self.model_name} is not established at {self.base_url}", models=models)


    @staticmethod
    def _model_ids(data: dict) -> list[str]:
        return [model["id"] for model in data["data"]]

"""Loopback HTTP proxy that pins Chromium's egress to SSRF-validated IPs.

Chromium resolves DNS itself, so validating a URL before navigation cannot stop
DNS rebinding, redirects to internal hosts, or a subresource pointing at
169.254.169.254. Routing the browser context through this in-process proxy moves
resolution to us: every connection Chromium makes — top-level, redirect, or
subresource — is resolved here, checked against the policy, and dialled by IP.

A connection lives as long as both of its ends do: the proxy holds its task (asyncio
keeps a task only weakly, so one waiting on a silent peer would otherwise be garbage),
and a tunnel is over the moment either end closes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Iterable

from tiler.ssrf import BlockedTarget, SsrfPolicy

log = logging.getLogger("tiler.ssrf_proxy")


class GuardProxy:
    """A one-request-per-connection forward proxy bound to 127.0.0.1."""

    MAX_HEADER_BYTES = 64 * 1024

    # Connection-scoped request headers that must not be forwarded upstream.
    HOP_BY_HOP = {
        b"proxy-connection",
        b"proxy-authorization",
        b"connection",
        b"keep-alive",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
    }


    def __init__(self, policy: SsrfPolicy, *, connect_timeout: float = 15.0):
        self._policy = policy
        self._connect_timeout = connect_timeout
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task] = set()
        self.port: int = 0
        self.blocked: list[str] = []


    @property
    def url(self) -> str:
        """The proxy's `http://127.0.0.1:<port>` address."""
        return f"http://127.0.0.1:{self.port}"


    async def start(self) -> None:
        """Bind the proxy to an ephemeral loopback port and start serving."""
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        log.info("SSRF guard proxy listening on %s", self.url)


    async def stop(self) -> None:
        """Close the listening socket, end the connections still open and wait for both."""
        if self._server is not None:
            self._server.close()                                # no new connection from here on

        connections = list(self._connections)

        for task in connections:
            task.cancel()

        await asyncio.gather(*connections, return_exceptions=True)

        # Last: the server waits for its connections to be gone (since Python 3.12), and
        # the open ones go only by being ended above.
        if self._server is not None:
            try:
                await self._server.wait_closed()

            except Exception:  # pragma: no cover - shutdown races
                pass

            self._server = None


    # ------------------------------------------------------------------ #
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One connection of the browser, held by the proxy from its request line to
        the end of its tunnel."""
        task = asyncio.current_task()
        self._connections.add(task)

        try:
            await self._serve(reader, writer)

        finally:
            self._connections.discard(task)

            with contextlib.suppress(Exception):
                writer.close()


    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Parse one request line and dispatch to CONNECT or plain forwarding."""
        try:
            head = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=self._connect_timeout
            )

        except Exception:
            await self._close(writer)
            return

        if len(head) > self.MAX_HEADER_BYTES:
            await self._respond(writer, 431, "Request Header Fields Too Large")
            return

        lines = head.split(b"\r\n")

        try:
            method, target, version = lines[0].split(b" ", 2)

        except ValueError:
            await self._respond(writer, 400, "Bad Request")
            return

        try:
            if method.upper() == b"CONNECT":
                await self._tunnel(target.decode("latin-1"), reader, writer)
            else:
                await self._forward(method, target, version, lines[1:], reader, writer)

        except BlockedTarget as exc:
            self.blocked.append(str(exc))
            log.warning("SSRF guard blocked a browser request: %s", exc)
            await self._respond(writer, 403, "Blocked by SSRF policy")

        except asyncio.TimeoutError:
            await self._respond(writer, 504, "Upstream timeout")

        except Exception as exc:  # pragma: no cover - transport noise
            log.debug("proxy connection failed: %s", exc)
            await self._close(writer)


    async def _dial(self, host: str, port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Resolve+validate `host`, then connect by IP (defeats DNS rebinding)."""
        ips = await self._policy.resolve(host, port)
        last: Exception | None = None

        for ip in ips:
            try:
                return await asyncio.wait_for(
                    asyncio.open_connection(ip, port), timeout=self._connect_timeout
                )

            except Exception as exc:  # try the next validated address
                last = exc

        raise BlockedTarget(f"cannot connect to {host}:{port}: {last}")


    async def _tunnel(
        self, authority: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Handle a CONNECT tunnel (HTTPS): validate the target, then splice."""
        host, _, raw_port = authority.rpartition(":")

        if not host:
            host, raw_port = authority, "443"

        host = host.strip("[]")

        try:
            port = int(raw_port)

        except ValueError:
            raise BlockedTarget(f"invalid CONNECT authority {authority!r}") from None

        up_reader, up_writer = await self._dial(host, port)
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()
        await self._splice(reader, writer, up_reader, up_writer)


    async def _forward(
        self,
        method: bytes,
        target: bytes,
        version: bytes,
        header_lines: Iterable[bytes],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Forward a plain (non-CONNECT) http request to a validated upstream."""
        uri = target.decode("latin-1")

        if not uri.lower().startswith("http://"):
            raise BlockedTarget(f"proxy only forwards absolute http URIs, got {uri!r}")

        rest = uri[len("http://") :]
        authority, slash, path = rest.partition("/")
        path = f"/{path}" if slash else "/"
        host, _, raw_port = authority.rpartition(":")

        if not host or not raw_port.isdigit():
            host, port = authority, 80
        else:
            port = int(raw_port)

        host = host.strip("[]")

        up_reader, up_writer = await self._dial(host, port)
        out = [b" ".join([method, path.encode("latin-1"), version])]

        for line in header_lines:
            if not line:
                continue

            name = line.split(b":", 1)[0].strip().lower()

            if name in self.HOP_BY_HOP:
                continue

            out.append(line)

        out.append(b"Connection: close")
        up_writer.write(b"\r\n".join(out) + b"\r\n\r\n")
        await up_writer.drain()
        await self._splice(reader, writer, up_reader, up_writer)


    @staticmethod
    async def _splice(
        c_reader: asyncio.StreamReader,
        c_writer: asyncio.StreamWriter,
        u_reader: asyncio.StreamReader,
        u_writer: asyncio.StreamWriter,
    ) -> None:
        """Splice client and upstream in both directions until either of them closes.

        A browser never half-closes, so once one direction has ended the tunnel is
        over: the other end is closed too, not waited for — an upstream that keeps its
        connection would otherwise keep the tunnel for good.
        """
        pumps = [
            asyncio.create_task(GuardProxy._pump(c_reader, u_writer)),
            asyncio.create_task(GuardProxy._pump(u_reader, c_writer)),
        ]

        try:
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)

        finally:
            for pump in pumps:
                pump.cancel()

            await asyncio.gather(*pumps, return_exceptions=True)
            await asyncio.gather(
                GuardProxy._close(c_writer),
                GuardProxy._close(u_writer),
                return_exceptions=True,
            )


    @staticmethod
    async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Copy bytes from `reader` to `writer` until EOF, or until either of them fails."""
        try:
            while chunk := await reader.read(65536):
                writer.write(chunk)
                await writer.drain()

        except Exception:
            pass


    @staticmethod
    async def _respond(writer: asyncio.StreamWriter, status: int, reason: str) -> None:
        """Send a minimal plaintext HTTP response and close the connection."""
        body = reason.encode()

        try:
            writer.write(
                f"HTTP/1.1 {status} {reason}\r\nContent-Length: {len(body)}\r\n"
                f"Content-Type: text/plain\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()

        except Exception:
            pass

        await GuardProxy._close(writer)


    @staticmethod
    async def _close(writer: asyncio.StreamWriter) -> None:
        """Close a writer, swallowing shutdown-race errors."""
        try:
            writer.close()
            await writer.wait_closed()

        except Exception:
            pass

"""Web pages into documents: a page is printed to PDF once, at its ingest.

A URL is fetched through the SSRF guard and printed; an MHTML upload is opened from its
file and printed. The PDF, not the page, is what gets stored and rendered, so ingest
and a tile request share one source of truth, and Chromium is not needed to serve a
tile.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import AsyncIterator

from tiler import metrics
from tiler.browser import BrowserPool, BrowserUnavailable, RenderFailure, RenderTimeout
from tiler.config import CaptureSettings
from tiler.errors import bad_gateway, forbidden, gateway_timeout
from tiler.ssrf import BlockedTarget, SsrfPolicy
from tiler.ssrf_proxy import GuardProxy

log = logging.getLogger("tiler.printer")


class PagePrinter:
    """Owns Chromium and the SSRF guard proxy it fetches through."""


    def __init__(self, settings: CaptureSettings, browser: BrowserPool):
        self.policy = SsrfPolicy.from_settings(settings)
        self.browser = browser
        self.guard_proxy: GuardProxy | None = None


    @property
    def proxied(self) -> bool:
        """Whether URLs are fetched through the guard proxy (Chromium needs per-context proxies)."""
        return self.guard_proxy is not None


    async def start(self, *, browser: bool) -> None:
        """Start the guard proxy when URLs may be fetched and private targets may not,
        then — when enabled — Chromium, which starts knowing whether it goes through one."""
        if self.policy.enabled and not self.policy.allow_private:
            self.guard_proxy = GuardProxy(self.policy)
            await self.guard_proxy.start()

        if browser:
            await self.browser.start(per_context_proxy=self.proxied)


    async def stop(self) -> None:
        """Tear down Chromium and the guard proxy."""
        await self.browser.stop()

        if self.guard_proxy is not None:
            await self.guard_proxy.stop()


    async def print_url(self, url: str) -> bytes:
        """Validate `url` against the SSRF policy and print its page to PDF."""
        try:
            target = await self.policy.check_url(url)

        except BlockedTarget as exc:
            metrics.SSRF_BLOCKS.inc()
            raise forbidden(str(exc), "SSRF_BLOCKED", url=url) from exc

        log.info("fetching %s (resolved to %s)", url, ",".join(target.ips))
        proxy = self.guard_proxy.url if self.guard_proxy is not None else None

        async with self.browser_errors():
            blob = await self.browser.print_url(url, proxy)

        if self.guard_proxy is not None and self.guard_proxy.blocked:
            # Subresources may have been blocked; surface it without failing the print.
            log.info("SSRF guard blocked %d subrequests", len(self.guard_proxy.blocked))
            self.guard_proxy.blocked.clear()

        return blob


    async def print_mhtml(self, path: str | Path) -> bytes:
        """Print the MHTML archive in the file at `path` to PDF."""
        async with self.browser_errors():
            return await self.browser.print_mhtml(str(path))


    @contextlib.asynccontextmanager
    async def browser_errors(self) -> AsyncIterator[None]:
        """Map Chromium failures to API errors, counting the print as in flight."""
        metrics.INFLIGHT.labels(layer="browser").inc()

        try:
            yield

        except BrowserUnavailable as exc:
            raise bad_gateway(f"Chromium is unavailable: {exc}", "BROWSER_UNAVAILABLE") from exc

        except RenderTimeout as exc:
            raise gateway_timeout(f"render timed out: {exc}", "RENDER_TIMEOUT") from exc

        except RenderFailure as exc:
            raise bad_gateway(f"render failed: {exc}") from exc

        finally:
            metrics.INFLIGHT.labels(layer="browser").dec()

"""Web pages into documents: a page is printed to PDF once, at its ingest.

A URL is fetched through the SSRF guard and printed; an MHTML upload is opened from its
file and printed. The PDF, not the page, is what gets stored and rendered, so ingest
and a tile request share one source of truth, and Chromium is not needed to serve a
tile.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tiler import metrics
from tiler.config import CaptureSettings
from tiler.errors import forbidden
from tiler.render.pool import RenderPool
from tiler.ssrf import BlockedTarget, SsrfPolicy
from tiler.ssrf_proxy import GuardProxy

log = logging.getLogger("tiler.capture")


class UrlCapture:
    """Owns the SSRF guard proxy the browser fetches through."""


    def __init__(self, settings: CaptureSettings, pool: RenderPool):
        self.policy = SsrfPolicy.from_settings(settings)
        self.pool = pool
        self.guard_proxy: GuardProxy | None = None


    @property
    def proxied(self) -> bool:
        """Whether captures go through the guard proxy (Chromium needs per-context proxies)."""
        return self.guard_proxy is not None


    async def start(self) -> None:
        """Start the guard proxy when URLs may be fetched and private targets may not."""
        if self.policy.enabled and not self.policy.allow_private:
            self.guard_proxy = GuardProxy(self.policy)
            await self.guard_proxy.start()


    async def stop(self) -> None:
        """Stop the guard proxy."""
        if self.guard_proxy is not None:
            await self.guard_proxy.stop()


    async def capture(self, url: str) -> bytes:
        """Validate `url` against the SSRF policy and print its page to PDF."""
        try:
            target = await self.policy.check_url(url)

        except BlockedTarget as exc:
            metrics.SSRF_BLOCKS.inc()
            raise forbidden(str(exc), "SSRF_BLOCKED", url=url) from exc

        log.info("fetching %s (resolved to %s)", url, ",".join(target.ips))
        proxy = self.guard_proxy.url if self.guard_proxy is not None else None
        blob = await self.pool.browser_call(self.pool.browser.print_url, url, proxy, bulk=True)

        if self.guard_proxy is not None and self.guard_proxy.blocked:
            # Subresources may have been blocked; surface it without failing the capture.
            log.info("SSRF guard blocked %d subrequests", len(self.guard_proxy.blocked))
            self.guard_proxy.blocked.clear()

        return blob


    async def convert(self, path: str | Path) -> bytes:
        """Print the MHTML archive in the file at `path` to PDF."""
        return await self.pool.browser_call(self.pool.browser.print_mhtml, str(path), bulk=True)

"""MHTML rendering: round-trip identity and re-render determinism.

Skipped automatically when the pinned Chromium is not installed.
"""

from __future__ import annotations

import hashlib

import anyio
import pytest
from conftest import base_env, ingest_tiles, mhtml_form, running_app

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>t</title>
<style>
 body { margin:0; font-family: 'Liberation Serif', 'DejaVu Serif', serif; }
 .row { height: 180px; border-bottom: 2px solid #223; padding: 12px; background:#fbfbfb; }
 h1 { background:#123; color:#fff; margin:0; padding:20px; }
</style></head><body>
<h1>Tiler MHTML fixture</h1>
%s
</body></html>"""


def _html(rows: int) -> str:
    return HTML % "\n".join(f'<div class="row">row {i}</div>' for i in range(rows))


def chromium_available() -> bool:
    """Actually launch: the binary being present says nothing about its system libs."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
            browser.close()
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not chromium_available(),
    reason="Chromium cannot launch here (missing system libs) — run these in the container",
)


async def capture_fixture(state, tmp_path, rows: int) -> bytes:
    """Snapshot a local HTML file to MHTML using the service's own browser pool."""
    path = tmp_path / f"fixture_{rows}.html"
    path.write_text(_html(rows))
    return await state.pool.browser.capture_url(f"file://{path}", None)


@pytest.fixture
def browser_env(tmp_path):
    return base_env(tmp_path, TILER_BROWSER_ENABLED="true", TILER_URL_FETCH_ENABLED="false")


async def test_mhtml_round_trip_identity(browser_env, tmp_path):
    async with running_app(browser_env) as (client, state):
        blob = await capture_fixture(state, tmp_path, rows=20)
        manifest = await ingest_tiles(client, mhtml_form(blob))

        assert manifest["doc_type"] == "MHTML"
        assert manifest["height"] > 1024
        assert manifest["tile_count"] >= 3

        for tile in manifest["tiles"]:
            assert tile["width"] == 875
            got = await client.get(
                f"/doc/{manifest['doc_id']}/tiles/{tile['tile_num']}"
            )
            assert got.status_code == 200, got.text
            # regeneration reproduces the ingest bytes exactly.
            assert hashlib.sha256(got.content).hexdigest() == tile["image_hash"]


async def test_mhtml_render_is_deterministic(browser_env, tmp_path):
    """Same archive, same pinned Chromium → identical hashes."""
    async with running_app(browser_env) as (client, state):
        blob = await capture_fixture(state, tmp_path, rows=12)
        first = await ingest_tiles(client, mhtml_form(blob))
        assert (await client.delete(f"/doc/{first['doc_id']}")).status_code == 204
        second = await ingest_tiles(client, mhtml_form(blob))
        assert second["result"] == "rendered"
        assert [t["image_hash"] for t in first["tiles"]] == [
            t["image_hash"] for t in second["tiles"]
        ]
        assert first["height"] == second["height"]


async def test_sequential_strips_reuse_one_full_page_render(browser_env, tmp_path):
    """The page cache means N strips cost one browser render."""
    async with running_app(browser_env) as (client, state):
        blob = await capture_fixture(state, tmp_path, rows=20)
        manifest = await ingest_tiles(client, mhtml_form(blob))
        await state.tiles.cache.invalidate(lambda key: True)
        await state.pool.page_cache.invalidate(lambda key: True)

        misses_before = state.pool.page_cache.misses
        for tile in manifest["tiles"]:
            await client.get(
                f"/doc/{manifest['doc_id']}/tiles/{tile['tile_num']}"
            )
        assert state.pool.page_cache.misses == misses_before + 1
        assert state.pool.page_cache.hits >= manifest["tile_count"] - 1


async def test_tall_page_uses_the_clip_path(tmp_path):
    """Force SAFE_FULLPAGE_PX below the fixture height so strips are clip-captured."""
    env = base_env(
        tmp_path,
        TILER_BROWSER_ENABLED="true",
        TILER_URL_FETCH_ENABLED="false",
        TILER_SAFE_FULLPAGE_PX="1024",
    )
    async with running_app(env) as (client, state):
        blob = await capture_fixture(state, tmp_path, rows=14)
        manifest = await ingest_tiles(client, mhtml_form(blob))
        assert manifest["height"] > 1024
        assert manifest["tile_count"] >= 2

        for tile in manifest["tiles"]:
            got = await client.get(
                f"/doc/{manifest['doc_id']}/tiles/{tile['tile_num']}"
            )
            assert got.status_code == 200, got.text
            assert hashlib.sha256(got.content).hexdigest() == tile["image_hash"]


async def test_readyz_reports_the_browser(browser_env, tmp_path):
    async with running_app(browser_env) as (client, _):
        body = (await client.get("/readyz")).json()
        assert body["status"] == "ready"
        assert body["checks"]["browser"] == "ok"


async def test_url_ingest_end_to_end(tmp_path):
    """A real fetch through the SSRF guard proxy, against a local origin.

    TILER_URL_ALLOW_PRIVATE=true is required because the origin is on loopback; the proxy
    still mediates every connection, which is what the pinning path exercises.
    """
    import asyncio

    html = _html(6).encode()

    async def handler(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
            + f"Content-Length: {len(html)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + html
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    env = base_env(
        tmp_path,
        TILER_BROWSER_ENABLED="true",
        TILER_URL_FETCH_ENABLED="true",
        TILER_URL_ALLOW_PRIVATE="true",
    )
    try:
        async with running_app(env) as (client, state):
            manifest = await ingest_tiles(
                client, {"data": {"doc_type": "URL", "url": f"http://127.0.0.1:{port}/page"}}
            )
            assert manifest["doc_type"] == "MHTML"  # URL is stored as MHTML
            assert manifest["source_url"] == f"http://127.0.0.1:{port}/page"
            assert manifest["tile_count"] >= 1

            got = await client.get(
                f"/doc/{manifest['doc_id']}/tiles/0"
            )
            assert got.status_code == 200
            assert (
                hashlib.sha256(got.content).hexdigest() == manifest["tiles"][0]["image_hash"]
            )

            original = await client.get(f"/doc/{manifest['doc_id']}")
            assert original.headers["content-type"].startswith("multipart/related")
    finally:
        server.close()


async def _cancel_while_holding_a_context(browser, *, kill_chromium: bool = False) -> None:
    """Take a Chromium context inside a scope and cancel the scope — the way Starlette
    cancels a stream its client dropped: every await after that is cancelled again."""
    entered = anyio.Event()

    async def hold() -> None:
        async with browser._context():
            entered.set()
            await anyio.sleep_forever()

    with anyio.fail_after(30):
        async with anyio.create_task_group() as group:
            group.start_soon(hold)
            await entered.wait()
            assert browser._inflight == 1

            if kill_chromium:
                await browser._browser.close()

            group.cancel_scope.cancel()


async def test_a_cancelled_request_releases_its_context(browser_env):
    """A context held by a cancelled request is closed and counted out: a count that
    stays up would keep the next recycle of Chromium waiting for ever."""
    async with running_app(browser_env) as (client, state):
        browser = state.pool.browser

        await _cancel_while_holding_a_context(browser)

        assert browser._inflight == 0
        assert browser._browser.contexts == []


async def test_a_cancelled_request_releases_its_context_of_a_dead_chromium(browser_env):
    """The same when Chromium is gone by then: closing the context must not hang."""
    async with running_app(browser_env) as (client, state):
        browser = state.pool.browser

        await _cancel_while_holding_a_context(browser, kill_chromium=True)

        assert browser._inflight == 0

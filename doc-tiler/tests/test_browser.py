"""Web pages: printed to PDF at their ingest, rendered from the PDF ever after.

Skipped automatically when the pinned Chromium is not installed.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import sqlite3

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


def _mhtml(html: str) -> bytes:
    """`html` as a one-part MHTML archive, laid out the way Chromium saves a page."""
    boundary = "----MultipartBoundary--tilerfixture----"
    body = base64.encodebytes(html.encode()).decode().replace("\n", "\r\n")

    return (
        "From: <Saved by Blink>\r\n"
        "Snapshot-Content-Location: http://fixture.test/\r\n"
        "Subject: fixture\r\n"
        "MIME-Version: 1.0\r\n"
        f'Content-Type: multipart/related;\r\n\ttype="text/html";\r\n\tboundary="{boundary}"\r\n'
        "\r\n\r\n"
        f"--{boundary}\r\n"
        "Content-Type: text/html\r\n"
        "Content-ID: <frame-0@mhtml.blink>\r\n"
        "Content-Transfer-Encoding: base64\r\n"
        "Content-Location: http://fixture.test/\r\n"
        "\r\n"
        f"{body}"
        f"--{boundary}--\r\n"
    ).encode()


def mhtml_fixture(rows: int) -> bytes:
    """The fixture page of `rows` rows as an MHTML archive."""
    return _mhtml(_html(rows))


@pytest.fixture
def browser_env(tmp_path):
    return base_env(tmp_path, TILER_BROWSER_ENABLED="true", TILER_URL_FETCH_ENABLED="false")


async def test_mhtml_round_trip_identity(browser_env, tmp_path):
    async with running_app(browser_env) as (client, state):
        blob = mhtml_fixture(rows=20)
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


async def test_a_page_printed_again_renders_the_same(browser_env, tmp_path):
    """Same archive, same pinned Chromium → identical hashes."""
    async with running_app(browser_env) as (client, state):
        blob = mhtml_fixture(rows=12)
        first = await ingest_tiles(client, mhtml_form(blob))
        assert (await client.delete(f"/doc/{first['doc_id']}")).status_code == 204
        second = await ingest_tiles(client, mhtml_form(blob))
        assert second["result"] == "rendered"
        assert [t["image_hash"] for t in first["tiles"]] == [
            t["image_hash"] for t in second["tiles"]
        ]
        assert first["height"] == second["height"]


async def test_an_mhtml_upload_is_stored_as_its_pdf(browser_env, tmp_path):
    """The store keeps the PDF the upload is printed to, under the upload's doc_id."""
    async with running_app(browser_env) as (client, state):
        blob = mhtml_fixture(rows=6)
        doc_id = (await client.post("/doc", **mhtml_form(blob))).json()["doc_id"]

        assert doc_id == hashlib.sha256(blob).hexdigest()
        assert state.blobs.exists(doc_id, state.blobs.PDF)
        assert not state.blobs.exists(doc_id) and not state.blobs.exists(doc_id, state.blobs.MHTML)

        stored = await client.get(f"/doc/{doc_id}")
        assert stored.headers["content-type"].startswith("application/pdf")
        assert stored.content.startswith(b"%PDF-")

        kept = await client.get(f"/doc/{doc_id}", params={"mhtml": "true"})
        assert kept.status_code == 404
        assert kept.json()["error"]["code"] == "MHTML_NOT_KEPT"

        assert (await client.delete(f"/doc/{doc_id}")).status_code == 204
        assert not state.blobs.exists(doc_id, state.blobs.PDF)


async def test_the_mhtml_upload_is_kept_when_told_to(tmp_path):
    env = base_env(
        tmp_path,
        TILER_BROWSER_ENABLED="true",
        TILER_URL_FETCH_ENABLED="false",
        TILER_KEEP_MHTML="true",
    )
    async with running_app(env) as (client, state):
        blob = mhtml_fixture(rows=6)
        doc_id = (await client.post("/doc", **mhtml_form(blob))).json()["doc_id"]

        kept = await client.get(f"/doc/{doc_id}", params={"mhtml": "true"})
        assert kept.status_code == 200
        assert kept.headers["content-type"].startswith("multipart/related")
        assert kept.content == blob

        assert (await client.get(f"/doc/{doc_id}")).content.startswith(b"%PDF-")  # the PDF by default

        assert (await client.delete(f"/doc/{doc_id}")).status_code == 204
        assert not state.blobs.exists(doc_id, state.blobs.PDF)
        assert not state.blobs.exists(doc_id, state.blobs.MHTML)


async def test_a_stored_page_is_not_printed_again(browser_env, tmp_path):
    """An upload of bytes the store serves is known by their hash, before any print."""
    async with running_app(browser_env) as (client, state):
        blob = mhtml_fixture(rows=6)
        first = (await client.post("/doc", **mhtml_form(blob))).json()
        pages_loaded = state.printer.browser._renders

        again = (await client.post("/doc", **mhtml_form(blob))).json()

        assert again["result"] == "idempotent"
        assert again["doc_id"] == first["doc_id"]
        assert state.printer.browser._renders == pages_loaded


async def test_tiles_of_a_web_page_need_no_chromium(browser_env, tmp_path):
    """Chromium prints the page at its ingest; its tiles are rendered from the PDF."""
    async with running_app(browser_env) as (client, state):
        blob = mhtml_fixture(rows=12)
        manifest = await ingest_tiles(client, mhtml_form(blob))
        await state.tiles.cache.invalidate(lambda key: True)
        await state.printer.browser.stop()

        for tile in manifest["tiles"]:
            got = await client.get(f"/doc/{manifest['doc_id']}/tiles/{tile['tile_num']}")
            assert got.status_code == 200, got.text
            assert hashlib.sha256(got.content).hexdigest() == tile["image_hash"]


async def test_pictures_that_did_not_load_are_said(browser_env, tmp_path, caplog):
    """Nothing can make sure a page has loaded all it shows; what it has not is logged."""
    async with running_app(browser_env) as (client, state):
        blob = _mhtml('<html><body><p>text</p><img src="nowhere.png" width="200" height="100"></body></html>')

        with caplog.at_level("WARNING", logger="tiler.browser"):
            response = await client.post("/doc", **mhtml_form(blob))

        assert response.status_code == 200, response.text
        assert any("1 of its 1 pictures not loaded" in record.message for record in caplog.records)


async def test_a_revision_renders_a_web_page_without_chromium(browser_env, tmp_path):
    """A stored page is its PDF: bringing it to another render_version is the workers' job."""
    async with running_app(browser_env) as (client, state):
        blob = mhtml_fixture(rows=6)
        doc_id = (await client.post("/doc", **mhtml_form(blob))).json()["doc_id"]

    with sqlite3.connect(browser_env["TILER_DB_PATH"]) as db:  # as if rendered by an older render_version
        db.execute("UPDATE docs SET render_version = 'old'")
        db.execute("UPDATE service_meta SET render_version = 'old'")

    async with running_app(base_env(tmp_path)) as (client, state):  # Chromium is off
        if state.revision._task is not None:
            await asyncio.wait_for(asyncio.shield(state.revision._task), 60)

        assert state.revision.status["quarantined"] == 0
        assert (await client.get(f"/doc/{doc_id}/tiles/0")).status_code == 200


async def test_a_web_page_of_an_older_volume_is_quarantined(browser_env, tmp_path):
    """A volume written before web pages were printed holds the archive itself and no PDF:
    such a page cannot be rendered, and has to be ingested again."""
    async with running_app(browser_env) as (client, state):
        doc_id = (await client.post("/doc", **mhtml_form(mhtml_fixture(rows=6)))).json()["doc_id"]
        os.replace(state.blobs.path(doc_id, state.blobs.PDF), state.blobs.path(doc_id))  # as it was kept then

    with sqlite3.connect(browser_env["TILER_DB_PATH"]) as db:
        db.execute("UPDATE docs SET render_version = 'old'")
        db.execute("UPDATE service_meta SET render_version = 'old'")

    async with running_app(base_env(tmp_path)) as (client, state):
        if state.revision._task is not None:
            await asyncio.wait_for(asyncio.shield(state.revision._task), 60)

        assert state.revision.status["quarantined"] == 1
        assert (await client.get(f"/doc/{doc_id}/tiles/0")).status_code == 410


async def test_readyz_reports_the_browser(browser_env, tmp_path):
    async with running_app(browser_env) as (client, _):
        body = (await client.get("/readyz")).json()
        assert body["status"] == "ready"
        assert body["checks"]["browser"] == "ok"


async def test_without_chromium_the_tiler_is_ready_and_only_web_ingests_fail(browser_env):
    """Chromium prints pages at their ingest and serves nothing: losing it does not make
    the tiler unready."""
    async with running_app(browser_env) as (client, state):
        doc_id = (await client.post("/doc", **mhtml_form(mhtml_fixture(rows=6)))).json()["doc_id"]
        await state.tiles.cache.invalidate(lambda key: True)
        await state.printer.browser.stop()

        ready = await client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["checks"]["browser"].startswith("unavailable")

        assert (await client.get(f"/doc/{doc_id}/tiles/0")).status_code == 200

        refused = await client.post("/doc", **mhtml_form(mhtml_fixture(rows=7)))
        assert refused.status_code == 502
        assert refused.json()["error"]["code"] == "BROWSER_UNAVAILABLE"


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
            assert manifest["doc_type"] == "PDF"  # the page of a URL is stored as its PDF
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
            assert original.headers["content-type"].startswith("application/pdf")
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
        browser = state.printer.browser

        await _cancel_while_holding_a_context(browser)

        assert browser._inflight == 0
        assert browser._browser.contexts == []


async def test_a_cancelled_request_releases_its_context_of_a_dead_chromium(browser_env):
    """The same when Chromium is gone by then: closing the context must not hang."""
    async with running_app(browser_env) as (client, state):
        browser = state.printer.browser

        await _cancel_while_holding_a_context(browser, kill_chromium=True)

        assert browser._inflight == 0

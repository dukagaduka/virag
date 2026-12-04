"""/readyz asked by several callers at once: each of them gets the truth."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from conftest import base_env, running_app

from tiler.store.blobs import BlobStore


def test_the_blob_root_check_holds_from_many_threads_at_once(tmp_path):
    """Probes that shared one probe file took it away from each other: the check failed
    on a directory that was writable all along."""
    blobs = BlobStore(tmp_path / "blobs")

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda _: blobs.ensure_root(), range(800)))    # raises on the first failed check

    assert [path.name for path in blobs.root.iterdir() if path.name.startswith(".writable")] == []


async def test_readyz_answers_ready_to_many_probes_at_once(tmp_path):
    async with running_app(base_env(tmp_path)) as (client, _):
        answers = await asyncio.gather(*(client.get("/readyz") for _ in range(64)))

    assert {answer.status_code for answer in answers} == {200}
    assert {answer.json()["checks"]["blobs"] for answer in answers} == {"ok"}

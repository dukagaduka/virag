"""Content-addressed blob storage on the local filesystem.

An upload is first spooled to `.incoming/` under the blob root — hashed as it is
written, never held in memory — and stays there while its document renders. Only a
finished ingest moves it into the store (`commit`), by an atomic rename on the same
file system; an abandoned one is dropped (`discard`), and whatever a killed process
left behind is purged at startup.

The layout `ab/cd/<hash>` is deliberately isomorphic to an S3 key, and everything
goes through this interface so the filesystem can be swapped for object storage.

A document is one file, named by the hash of its bytes — except an MHTML upload: it is
printed to PDF when it is ingested, and what the store keeps under its doc_id is that
PDF (`<hash>.pdf`, what its tiles are rendered from) and, when asked to, the upload
itself (`<hash>.mhtml`).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterable, AsyncIterator, BinaryIO

import anyio

from tiler.errors import not_found
from tiler.models import DocType


@dataclass(frozen=True)
class Incoming:
    """An upload spooled to disk and not in the store yet."""

    path: Path
    doc_id: str  # sha256 of the content
    size: int


class BlobStore:
    """Stores and retrieves blob bytes under a content-addressed directory tree."""

    INCOMING = ".incoming"
    CHUNK = 1 << 18  # bytes per read of a streamed blob

    # The files of an MHTML upload, by suffix.
    PDF   = ".pdf"    # the upload printed to PDF: what its tiles are rendered from
    MHTML = ".mhtml"  # the upload itself, kept on TILER_KEEP_MHTML


    def __init__(self, root: str | Path):
        self.root = Path(root)


    @property
    def incoming_dir(self) -> Path:
        """Where uploads wait while their documents render."""
        return self.root / self.INCOMING


    def ensure_root(self) -> None:
        """Create the blob root and verify it is writable. Every check writes a file of
        its own: readiness probes come from several callers at once, and two of them
        sharing one name took each other's file away."""
        self.incoming_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(dir=self.root, prefix=".writable-"):
            pass


    @staticmethod
    def rel_path(doc_id: str, suffix: str = "") -> str:
        """A file of the document relative to the root: `ab/cd/<hash>` — deliberately
        isomorphic to an S3 key — plus the file's suffix, when it has one."""
        return f"{doc_id[0:2]}/{doc_id[2:4]}/{doc_id}{suffix}"


    @staticmethod
    def source(doc_type: DocType) -> tuple[DocType, str]:
        """What a document's tiles are rendered from: the type its file is read as and
        the suffix of that file. An MHTML upload is rendered from the PDF it was printed
        to; any other document from itself."""
        if doc_type == DocType.MHTML:
            return DocType.PDF, BlobStore.PDF

        return doc_type, ""


    def path(self, doc_id: str, suffix: str = "") -> Path:
        """Return the absolute filesystem path of a file of the document."""
        return self.root / self.rel_path(doc_id, suffix)


    def exists(self, doc_id: str, suffix: str = "") -> bool:
        """Return whether this file of the document is stored."""
        return self.path(doc_id, suffix).exists()


    def require(self, doc_id: str, suffix: str = "") -> None:
        """Fail with 404 when a document's file is gone from storage."""
        if not self.exists(doc_id, suffix):
            raise not_found(f"blob for {doc_id!r} is missing from storage", "MISSING_BLOB")


    # ------------------------------------------------------------------ #
    # incoming
    # ------------------------------------------------------------------ #
    async def spool(self, chunks: AsyncIterable[bytes] | bytes) -> Incoming:
        """Write an upload to `.incoming/`, hashing it on the way; nothing is left
        behind when the source fails."""
        if isinstance(chunks, bytes):
            chunks = self._once(chunks)

        path = self.incoming_dir / uuid.uuid4().hex
        digest = hashlib.sha256()
        size = 0
        fh = await asyncio.to_thread(open, path, "wb")

        try:
            async for chunk in chunks:
                await asyncio.to_thread(self._write, fh, digest, chunk)
                size += len(chunk)

            await asyncio.to_thread(self._sync, fh)

        except BaseException:
            path.unlink(missing_ok=True)
            raise

        finally:
            fh.close()

        return Incoming(path=path, doc_id=digest.hexdigest(), size=size)


    async def head(self, incoming: Incoming, size: int = 4096) -> bytes:
        """The first bytes of a spooled upload (for content sniffing)."""
        return await asyncio.to_thread(self._head, incoming.path, size)


    async def commit(self, incoming: Incoming, doc_id: str | None = None, suffix: str = "") -> str:
        """Move a spooled file into the store and return its relative path: as the
        document its content names or, given `doc_id` and `suffix`, as that file of
        that document. A document's own bytes may be there already (identical content):
        the upload is then dropped. A file with a suffix replaces the one before it —
        a page printed again is not the same bytes."""
        doc_id = doc_id or incoming.doc_id

        await asyncio.to_thread(self._commit, incoming.path, self.path(doc_id, suffix), bool(suffix))

        return self.rel_path(doc_id, suffix)


    async def discard(self, incoming: Incoming) -> None:
        """Drop a spooled upload (a no-op once it is committed)."""
        await asyncio.to_thread(incoming.path.unlink, missing_ok=True)


    def purge_incoming(self) -> int:
        """Drop every spooled upload — at startup, when no ingest can be alive. Returns
        how many there were."""
        leftovers = [path for path in self.incoming_dir.iterdir() if path.is_file()]

        for path in leftovers:
            path.unlink(missing_ok=True)

        return len(leftovers)


    # ------------------------------------------------------------------ #
    # stored blobs
    # ------------------------------------------------------------------ #
    async def size(self, doc_id: str, suffix: str = "") -> int:
        """Return the size of a file of the document in bytes."""
        return (await asyncio.to_thread(self.path(doc_id, suffix).stat)).st_size


    async def stream(self, doc_id: str, start: int, end: int, suffix: str = "") -> AsyncIterator[bytes]:
        """The bytes of a file of the document from `start` to `end` inclusive, in chunks."""
        remaining = end - start + 1

        async with await anyio.open_file(self.path(doc_id, suffix), "rb") as fh:
            await fh.seek(start)

            while remaining > 0:
                chunk = await fh.read(min(self.CHUNK, remaining))

                if not chunk:
                    break

                remaining -= len(chunk)
                yield chunk


    async def delete(self, doc_id: str) -> bool:
        """Delete every file of the document; return whether there was any."""

        def _unlink() -> bool:
            """Unlink the files, returning whether one was present."""
            found = False

            for suffix in ("", self.PDF, self.MHTML):
                try:
                    self.path(doc_id, suffix).unlink()
                    found = True

                except FileNotFoundError:
                    pass

            return found

        return await asyncio.to_thread(_unlink)


    # ------------------------------------------------------------------ #
    @staticmethod
    async def _once(data: bytes) -> AsyncIterable[bytes]:
        """Bytes already in memory as a one-chunk upload."""
        yield data


    @staticmethod
    def _write(fh: BinaryIO, digest: hashlib._Hash, chunk: bytes) -> None:
        """Write and hash one chunk (off the event loop)."""
        fh.write(chunk)
        digest.update(chunk)


    @staticmethod
    def _sync(fh: BinaryIO) -> None:
        """Flush a spooled upload to disk."""
        fh.flush()
        os.fsync(fh.fileno())


    @staticmethod
    def _head(path: Path, size: int) -> bytes:
        with open(path, "rb") as fh:
            return fh.read(size)


    @staticmethod
    def _commit(source: Path, dest: Path, replace: bool) -> None:
        """Rename `source` to `dest` atomically; unless it is to `replace` it, drop it
        when `dest` exists."""
        if dest.exists() and not replace:  # dedup: identical content, identical path
            source.unlink(missing_ok=True)

            return

        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, dest)
        dir_fd = os.open(dest.parent, os.O_RDONLY)

        try:
            os.fsync(dir_fd)

        finally:
            os.close(dir_fd)

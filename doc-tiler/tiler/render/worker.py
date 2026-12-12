"""Worker: what runs inside a render worker process.

The RenderPool gives a process its tasks by name — `Worker.cut`, `Worker.render` — and
a task names a document by its type and path. The process has one Worker: it opens the
document and keeps it open (a PDF stays parsed between the tasks of one document),
dropping the per-task state after every task. The render params are the same
for every task, so the worker gets them once, at start. Its address space is capped
there too, so a document that needs more memory fails with RenderTooLarge instead of
drawing the kernel's OOM killer onto the whole container.
"""

from __future__ import annotations

import resource
from typing import Any, Callable, ClassVar

from tiler.models import DocType
from tiler.render.geometry import Tile
from tiler.render.params import RenderParams
from tiler.render.documents import DOCUMENTS, Document
from tiler.render.pixels import DecodeError, RenderTooLarge
from tiler.render.types import EncodedImage


class Worker:
    """One render worker process: its render params and the document it keeps open."""

    # This process's worker. A task reaches a process, not an object, so the process
    # keeps its one worker here (`start` puts it there).
    process: ClassVar[Worker | None] = None


    def __init__(self, params: RenderParams):
        self.params = params
        self.document: Document | None = None


    # ------------------------------------------------------------------ #
    # what the RenderPool runs in a worker process
    # ------------------------------------------------------------------ #
    @classmethod
    def start(cls, memory_bytes: int, params: RenderParams) -> None:
        """The process's initializer: cap its address space (0 = no cap) and make its
        worker, with the render params."""
        if memory_bytes > 0:
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))

        cls.process = cls(params)


    @classmethod
    def cut(cls, doc_type: DocType, path: str) -> tuple[int, list[Tile]]:
        """Task: the height of the document image and the tiles it is cut into."""
        return cls.process.run_on(doc_type, path, lambda document: document.cut())


    @classmethod
    def render(cls, doc_type: DocType, path: str, tiles: list[Tile]) -> list[EncodedImage]:
        """Task: render the given tiles of one document, in order."""
        return cls.process.run_on(doc_type, path, lambda document: [document.render(tile) for tile in tiles])


    # ------------------------------------------------------------------ #
    # the worker
    # ------------------------------------------------------------------ #
    def run_on(self, doc_type: DocType, path: str, work: Callable[[Document], Any]) -> Any:
        """Run `work` on this document — opened now, unless the last task left it open —
        mapping memory exhaustion. A failure never names the
        file: the library that could not read it puts its path into the message, and
        where the store keeps a document is nobody else's to know."""
        if type(self.document) is not DOCUMENTS[doc_type] or self.document.path != path:
            self.forget()
            self.document = DOCUMENTS[doc_type](path, self.params)

        document = self.document

        try:
            return work(document)

        except MemoryError as exc:
            self.forget()

            raise RenderTooLarge(self.unnamed(exc, path) or "out of memory") from None

        except DecodeError as exc:
            self.forget()

            raise type(exc)(self.unnamed(exc, path)) from None

        except BaseException:
            self.forget()
            raise

        finally:
            document.trim()


    def forget(self) -> None:
        """Close the document the worker holds: another one's turn, or a failure left
        its state untrustworthy."""
        if self.document is not None:
            try:
                self.document.close()

            except Exception:  # noqa: BLE001 - it is being thrown away
                pass

        self.document = None


    @staticmethod
    def unnamed(exc: Exception, path: str) -> str:
        """The failure's message with the document's path taken out of it."""
        return str(exc).replace(path, "the document")

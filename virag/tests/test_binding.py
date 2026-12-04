"""Binding: the collection is bound to the tiler volume it was embedded from and to the
retriever that embedded it, by its signature."""

from __future__ import annotations

import asyncio
import logging

import pytest

from virag.binding import Binding, BindingError
from virag.errors import ApiError

from conftest import FakeRetriever, FakeStore, FakeTiler


def _binding(store, tiler=None, retriever=None, threshold: float = 0.01) -> Binding:
    tiler = tiler if tiler is not None else FakeTiler(info={"volume_id": "vol-1", "render_version": "rv-9"})

    return Binding(store, tiler, retriever or FakeRetriever(), signature_threshold=threshold)


def _turned(vector: list[float], by: float) -> list[float]:
    """The vector with its first two coordinates turned by `by` radians: 1 - cos(by) away from it."""
    import math

    x, y, *rest = vector

    return [x * math.cos(by) - y * math.sin(by), x * math.sin(by) + y * math.cos(by), *rest]


def _bound(store) -> FakeStore:
    """`store` as an earlier start left it: bound to vol-1 and to the retriever the fakes default to."""
    asyncio.run(_binding(store).enforce())

    return store


# ---------------------------------------------------------------------------
# the tiler's volume
# ---------------------------------------------------------------------------
def test_fresh_collection_is_bound():
    store = FakeStore()                                     # metadata None → unbound
    binding = _binding(store)

    assert asyncio.run(binding.enforce()) == "rv-9"
    assert store.metadata["tiler_volume_id"] == "vol-1" and store.metadata["render_version"] == "rv-9"
    assert store.metadata["retriever_model"] == "retriever-model"
    assert set(store.metadata["retriever_signature"]) == {"text", "image"}
    assert binding.retriever_fits


def test_already_bound_same_volume_ok():
    store = _bound(FakeStore())
    before = dict(store.metadata)

    assert asyncio.run(_binding(store).enforce()) == "rv-9"
    assert store.metadata == before                         # nothing rewritten


def test_another_volume_is_fatal():
    # e.g. the tiler came back on a fresh, empty volume: reconcile would take every point for an orphan
    store = _bound(FakeStore())
    tiler = FakeTiler(info={"volume_id": "vol-2", "render_version": "rv-9"})

    with pytest.raises(BindingError, match="vol-1.*vol-2"):
        asyncio.run(_binding(store, tiler).enforce())


def test_tiler_without_volume_id_is_fatal():
    store = FakeStore()
    tiler = FakeTiler(info={"render_version": "rv"})

    with pytest.raises(BindingError):
        asyncio.run(_binding(store, tiler).enforce())

    assert store.metadata is None                           # nothing bound


def test_render_version_drift_is_not_fatal():
    store = _bound(FakeStore())
    tiler = FakeTiler(info={"volume_id": "vol-1", "render_version": "rv-NEW"})

    assert asyncio.run(_binding(store, tiler).enforce()) == "rv-NEW"   # chat answers RENDER_VERSION_MISMATCH until a revision
    assert store.metadata["render_version"] == "rv-9"       # binding never rewrites it


# ---------------------------------------------------------------------------
# the retriever, by its signature
# ---------------------------------------------------------------------------
def test_a_collection_bound_before_signatures_is_bound_to_this_retriever():
    store = FakeStore()
    store.metadata = {"tiler_volume_id": "vol-1", "render_version": "rv-9"}
    binding = _binding(store)

    asyncio.run(binding.enforce())

    assert "retriever_signature" in store.metadata and binding.retriever_fits


def test_the_same_retriever_answering_a_little_differently_fits():
    """One retriever's vectors move between calls (the upstream batches requests):
    within the threshold that is the same retriever."""
    store = _bound(FakeStore())
    retriever = FakeRetriever()
    retriever.signature_text = _turned(retriever.signature_text, 0.05)      # 1 - cos = 0.00125
    retriever.signature_image = _turned(retriever.signature_image, 0.05)
    binding = _binding(store, retriever=retriever)

    asyncio.run(binding.enforce())

    assert binding.retriever_fits
    asyncio.run(binding.require_retriever())                # does not raise


@pytest.mark.parametrize("probe", ["signature_text", "signature_image"])
def test_another_retriever_does_not_fit_and_is_named(probe, caplog):
    """Either probe is enough: a model that reads questions otherwise is another
    retriever even if it sees pages the same."""
    store = _bound(FakeStore())
    retriever = FakeRetriever()
    retriever.model_name = "retriever-tuned"
    setattr(retriever, probe, _turned(getattr(retriever, probe), 0.5))       # 1 - cos = 0.12
    binding = _binding(store, retriever=retriever)

    with caplog.at_level(logging.ERROR):
        asyncio.run(binding.enforce())                      # not fatal: the process must run to revise

    assert not binding.retriever_fits
    assert any("another retriever (retriever-model)" in record.message and "retriever-tuned" in record.message for record in caplog.records)
    assert store.metadata["retriever_model"] == "retriever-model"           # the binding is not rewritten

    with pytest.raises(ApiError) as exc:
        asyncio.run(binding.require_retriever())

    assert (exc.value.status_code, exc.value.code) == (409, "RETRIEVER_MISMATCH")
    assert "POST /revision" in exc.value.message and "RETRIEVER_SIGNATURE_THRESHOLD" in exc.value.message
    assert max(exc.value.details.values()) > 0.1


def test_the_threshold_decides():
    store = _bound(FakeStore())
    retriever = FakeRetriever()
    retriever.signature_image = _turned(retriever.signature_image, 0.2)      # 1 - cos = 0.0199

    strict, loose = _binding(store, retriever=retriever, threshold=0.01), _binding(store, retriever=retriever, threshold=0.05)
    asyncio.run(strict.enforce())
    asyncio.run(loose.enforce())

    assert not strict.retriever_fits and loose.retriever_fits


def test_vectors_of_another_size_are_another_retriever():
    store = _bound(FakeStore())
    binding = _binding(store, retriever=FakeRetriever(dim=8))
    binding.retriever.signature_text = [1.0] + [0.0] * 7
    binding.retriever.signature_image = [0.0, 1.0] + [0.0] * 6

    asyncio.run(binding.enforce())

    assert not binding.retriever_fits


def test_a_revision_elsewhere_makes_the_collection_fit_again():
    """A process that started against another retriever's collection asks again on
    every refused request: once the collection is rebuilt it goes on by itself."""
    store = _bound(FakeStore())
    retriever = FakeRetriever()
    retriever.signature_text = _turned(retriever.signature_text, 0.5)
    binding = _binding(store, retriever=retriever)
    asyncio.run(binding.enforce())

    with pytest.raises(ApiError):
        asyncio.run(binding.require_retriever())

    store.metadata = {**store.metadata, **binding.stamp()}  # a revision stamped its build and swapped it in

    asyncio.run(binding.require_retriever())                # does not raise
    assert binding.retriever_fits


def test_a_collection_without_a_signature_is_taken_for_its_own():
    binding = _binding(FakeStore())
    asyncio.run(binding.enforce())

    assert binding.fits({}) and binding.fits({"render_version": "rv"})


# ---------------------------------------------------------------------------
# before a reconcile pass
# ---------------------------------------------------------------------------
def test_check_passes_while_the_collection_is_what_it_was_built_from():
    store = _bound(FakeStore())

    assert asyncio.run(_binding(store).check()) is None


def test_check_refuses_another_tiler_volume():
    """Not fatal as at startup — the process is running — but nothing may be deleted:
    on another volume every point would look orphaned."""
    store = _bound(FakeStore())
    tiler = FakeTiler(info={"volume_id": "vol-2", "render_version": "rv-9"})

    assert "vol-1" in asyncio.run(_binding(store, tiler).check()) and "vol-2" in asyncio.run(_binding(store, tiler).check())


def test_check_refuses_a_collection_of_another_render():
    store = _bound(FakeStore())
    tiler = FakeTiler(info={"volume_id": "vol-1", "render_version": "rv-NEW"})

    refused = asyncio.run(_binding(store, tiler).check())

    assert "rv-9" in refused and "rv-NEW" in refused and "POST /revision" in refused


def test_check_finds_a_retriever_changed_under_a_running_process():
    """The signature is taken again at every check: a process that started with the
    collection's retriever stops enrolling and searching once the retriever is another."""
    store = _bound(FakeStore())
    retriever = FakeRetriever()
    binding = _binding(store, retriever=retriever)
    asyncio.run(binding.enforce())
    assert binding.retriever_fits

    retriever.signature_image = _turned(retriever.signature_image, 0.5)       # the server now runs another model

    assert "another retriever" in asyncio.run(binding.check())
    assert not binding.retriever_fits

    with pytest.raises(ApiError):
        asyncio.run(binding.require_retriever())


def test_check_of_a_build_goes_by_the_builds_own_metadata():
    store = _bound(FakeStore())
    binding = _binding(store)
    asyncio.run(binding.enforce())
    store.collection_metadata["c__v2"] = {"tiler_volume_id": "vol-1", "render_version": "rv-OLD", **binding.stamp()}

    assert "rv-OLD" in asyncio.run(binding.check(collection="c__v2"))
    assert asyncio.run(binding.check()) is None and binding.retriever_fits   # the serving collection is another matter

"""reconcile: one pass makes a collection hold exactly what the tiler holds — whatever
left the difference."""

from __future__ import annotations

import asyncio

import pytest

from virag.enroll import Enroller
from virag.errors import ApiError
from virag.reconcile import Reconciler
from virag.settings import EnrollSettings

from conftest import FakeBinding, FakeRetriever, FakeStore, FakeTiler, tiler_doc as _doc, lease_key, make_coordinator


def _reconciler(store, tiler, coordinator=None, *, binding=None) -> Reconciler:
    coordinator = coordinator if coordinator is not None else make_coordinator(store)
    enroller = Enroller(store, coordinator, tiler, FakeRetriever(), EnrollSettings(batch_size=16))

    return Reconciler(store, coordinator, tiler, enroller, binding if binding is not None else FakeBinding())


def _pass(store, tiler, coordinator=None, **kwargs):
    """One pass over the serving collection; what it reports."""
    return asyncio.run(_reconciler(store, tiler, coordinator, **kwargs).reconcile())


# ---------------------------------------------------------------------------
# what the tiler no longer serves goes
# ---------------------------------------------------------------------------
def test_points_of_docs_the_tiler_no_longer_serves_are_deleted():
    store, tiler = FakeStore(), FakeTiler()
    store.hold("kept", 1)
    store.hold("gone", 2)                                               # deleted in the tiler
    store.hold("quarantined", 1)                                        # its tiles answer 410
    store.hold("unfinished", 0, unmarked=3)                             # points of an ingest the tiler dropped
    tiler.stored = [_doc("kept", 1), _doc("quarantined", 1, quarantined=True)]

    done = _pass(store, tiler)

    assert store.indexed() == {"kept": 1}
    assert sorted(store.deletes) == ["gone", "quarantined", "unfinished"]
    assert set(store.delete_collections) == {"c__v1"}                   # the serving collection, by its own name
    assert (done.deleted, done.indexed, done.listed, done.wanted) == (3, 0, 2, 1)
    assert store.upserts == []


def test_a_doc_that_came_back_before_it_was_held_keeps_its_points():
    """Gone from the tiler when the pass looked, enrolled again by the time the pass
    held it: the points are the new enroll's."""
    store, tiler = FakeStore(), FakeTiler()
    store.hold("back", 2)
    listing = tiler.docs
    looks = []

    async def docs():
        looks.append(len(looks))

        if len(looks) == 2:                                             # the look taken with the document held
            tiler.stored = [_doc("back", 2)]

        return await listing()

    tiler.docs = docs

    done = _pass(store, tiler)

    assert store.deletes == [] and store.indexed() == {"back": 2}
    assert done.deleted == 0 and len(looks) == 2


def test_the_points_of_a_doc_being_enrolled_are_not_deleted():
    store, tiler = FakeStore(), FakeTiler()
    store.hold("coming-back", 0, unmarked=1)                            # its ingest has begun: the tiler lists it incomplete
    tiler.stored = [_doc("coming-back", 3, complete=False)]
    coordinator = make_coordinator(store)
    other = make_coordinator(store, valkey=coordinator.valkey)

    async def go():
        async with other.enrolling("coming-back"):
            return await _reconciler(store, tiler, coordinator).reconcile()

    done = asyncio.run(go())

    assert store.deletes == [] and done.deleted == 0


# ---------------------------------------------------------------------------
# what the collection does not hold whole is indexed from scratch
# ---------------------------------------------------------------------------
def test_a_doc_the_collection_lacks_is_indexed_from_the_stored_tiles():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("new", 3)]

    done = _pass(store, tiler)

    assert store.indexed() == {"new": 3}
    assert tiler.get_tile_calls == [("new", 0), ("new", 1), ("new", 2)]
    assert all(upsert["collection"] == "c__v1" for upsert in store.upserts)
    assert tiler.metadata_patches == []                                 # nothing is noted in the tiler
    assert (done.indexed, done.failed, done.settled) == (1, frozenset(), False)


@pytest.mark.parametrize("seen, unmarked", [
    (1, 0),                                                             # an enroll cut short after a batch
    (0, 3),                                                             # all written, never marked: its process died
    (2, 1),                                                             # marked in part
    (5, 0),                                                             # more than the document has tiles
])
def test_a_doc_not_held_whole_is_indexed_from_scratch(seen, unmarked):
    store, tiler = FakeStore(), FakeTiler()
    store.hold("doc", seen, unmarked=unmarked)
    tiler.stored = [_doc("doc", 3)]

    done = _pass(store, tiler)

    assert store.deletes == ["doc"]                                     # what was left of it goes first
    assert store.indexed() == {"doc": 3} and done.indexed == 1


def test_a_collection_that_holds_what_the_tiler_holds_is_left_alone():
    store, tiler = FakeStore(), FakeTiler()
    store.hold("a", 2)
    tiler.stored = [_doc("a", 2), _doc("no-tiles", 0), _doc("rendering", 4, complete=False)]

    done = _pass(store, tiler)

    assert done.settled and (done.listed, done.wanted) == (3, 2)
    assert store.deletes == [] and store.upserts == [] and tiler.get_tile_calls == []


def test_a_doc_being_enrolled_is_left_to_its_enroll():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("busy", 2), _doc("free", 1)]                   # both stored, neither indexed yet
    coordinator = make_coordinator(store)
    other = make_coordinator(store, valkey=coordinator.valkey)

    async def go():
        async with other.enrolling("busy"):
            return await _reconciler(store, tiler, coordinator).reconcile()

    done = asyncio.run(go())

    assert store.indexed() == {"free": 1}
    assert (done.indexed, done.busy, done.settled) == (1, 1, False)
    assert ("busy", 0) not in tiler.get_tile_calls


def test_a_doc_an_enroll_finished_before_it_was_held_is_not_written_again():
    """Missing when the pass looked, whole by the time the pass held it: nothing of it
    is dropped — a search goes on finding it."""
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("raced", 3)]
    listing = tiler.docs

    async def docs():
        seen = await listing()
        store.hold("raced", 3)                                          # its enroll ends right after the look

        return seen

    tiler.docs = docs

    done = _pass(store, tiler)

    assert store.deletes == [] and store.upserts == []
    assert store.indexed() == {"raced": 3} and done.indexed == 0


def test_a_doc_of_a_dead_process_is_indexed():
    store, tiler = FakeStore(), FakeTiler()
    store.hold("orphan", 0, unmarked=1)
    tiler.stored = [_doc("orphan", 2)]
    coordinator = make_coordinator(store)
    dead = make_coordinator(store, valkey=coordinator.valkey)
    coordinator.valkey.values["enroll:orphan"] = (dead.token, None)
    coordinator.valkey.expire(lease_key(dead))                          # it died mid-enroll

    done = _pass(store, tiler, coordinator)

    assert store.indexed() == {"orphan": 2} and done.busy == 0


def test_a_doc_that_cannot_be_indexed_stays_out_of_the_search_and_the_rest_go_on():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("bad", 2), _doc("good", 1)]
    tiler.fail_tiles = {("bad", 1)}

    done = _pass(store, tiler)

    assert store.indexed() == {"good": 1}                               # no point of "bad" is seen
    assert (done.indexed, done.failed) == (1, frozenset({"bad"}))


def test_the_documents_are_held_a_batch_at_a_time_and_released(monkeypatch):
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc(f"doc-{n}", 1) for n in range(5)]
    reconciler = _reconciler(store, tiler)
    monkeypatch.setattr(Reconciler, "BATCH", 2)
    held = []
    holding = reconciler.coordinator.holding

    def watching(doc_ids):
        held.append(sorted(doc_ids))

        return holding(held[-1])

    reconciler.coordinator.holding = watching

    done = asyncio.run(reconciler.reconcile())

    assert [len(batch) for batch in held] == [2, 2, 1]
    assert store.indexed() == {f"doc-{n}": 1 for n in range(5)} and done.indexed == 5
    assert asyncio.run(reconciler.coordinator.enrolling_now()) == {}


# ---------------------------------------------------------------------------
# the binding, the lead, another collection
# ---------------------------------------------------------------------------
def test_a_pass_touches_nothing_when_the_binding_does_not_hold(caplog):
    """On another tiler volume every point would look orphaned; by another retriever's
    vectors nothing may be added."""
    store, tiler = FakeStore(), FakeTiler()
    store.hold("would-be-deleted", 2)
    tiler.stored = [_doc("would-be-indexed", 1)]
    binding = FakeBinding()
    binding.refusal = "the tiler serves volume vol-2 now"

    done = _pass(store, tiler, binding=binding)

    assert done.refused == "the tiler serves volume vol-2 now" and not done.settled
    assert store.deletes == [] and store.upserts == []
    assert any("nothing is touched" in record.message for record in caplog.records)


def test_the_periodic_pass_runs_only_in_the_leading_process_and_every_process_checks_the_binding():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("new", 1)]
    a = make_coordinator(store)
    b = make_coordinator(store, valkey=a.valkey)
    binding_a, binding_b = FakeBinding(), FakeBinding()

    async def go():
        await _reconciler(store, tiler, a, binding=binding_a).run()     # takes the lead and indexes
        await _reconciler(store, tiler, b, binding=binding_b).run()     # led by another process

    asyncio.run(go())

    assert store.indexed() == {"new": 1} and len(store.upserts) == 1
    assert binding_a.checked == [None] and binding_b.checked == [None]


def test_a_build_is_filled_without_holding_anything():
    """A collection nobody else reads or writes: every document is indexed into it,
    those being enrolled elsewhere too — their tiles are in the tiler all the same."""
    store, tiler = FakeStore(), FakeTiler()
    store.hold("serving-only", 1)                                       # the serving collection is not looked at
    tiler.stored = [_doc("a", 2), _doc("b", 1)]
    coordinator = make_coordinator(store)
    other = make_coordinator(store, valkey=coordinator.valkey)
    binding = FakeBinding()

    async def go():
        async with other.enrolling("a"):
            done = await _reconciler(store, tiler, coordinator, binding=binding).reconcile(collection="c__v2")

            return done, await coordinator.enrolling_now()

    done, held = asyncio.run(go())

    assert store.indexed("c__v2") == {"a": 2, "b": 1} and store.indexed() == {"serving-only": 1}
    assert (done.indexed, done.busy) == (2, 0)
    assert held == {"a": other.token}                                   # nothing taken by the pass
    assert binding.checked == ["c__v2"]


def test_a_tiler_that_cannot_be_listed_fails_the_pass_before_anything_is_deleted():
    store, tiler = FakeStore(), FakeTiler()
    store.hold("a", 1)

    async def down():
        raise ApiError(status_code=503, message="Cannot reach the tiler")

    tiler.docs = down

    with pytest.raises(ApiError):
        _pass(store, tiler)

    assert store.deletes == [] and store.indexed() == {"a": 1}

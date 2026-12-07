"""Revision job: a build filled by reconcile passes, the pass after the swap, abort
without swap, rollback, and the job's lock and status shared across processes."""

from __future__ import annotations

import asyncio

import pytest

from virag.api import revision as revision_api
from virag.coordination import REVISION_ON, REVISION_STATUS
from virag.enroll import Enroller
from virag.errors import ApiError
from virag.reconcile import Reconciler
from virag.revision import RevisionManager
from virag.settings import EnrollSettings, RevisionSettings

from fastapi.testclient import TestClient

from conftest import FakeBinding, FakeRetriever, FakeStore, FakeTiler, tiler_doc as _doc, build_app, make_coordinator, ran_out, stalled


def _manager(store, tiler, coordinator=None, binding=None):
    coordinator = coordinator if coordinator is not None else make_coordinator(store)
    binding = binding if binding is not None else FakeBinding()
    enroller = Enroller(store, coordinator, tiler, FakeRetriever(), EnrollSettings(batch_size=4))
    reconciler = Reconciler(store, coordinator, tiler, enroller, binding)

    return RevisionManager(store, coordinator, tiler, reconciler, binding, RevisionSettings(revision_drain_timeout_sec=5))


def _run_job(manager, start) -> dict:
    async def go():
        await start()
        await manager._task

        return manager.status

    return asyncio.run(go())


def test_revision_builds_swaps_and_indexes_what_was_enrolled_into_the_old_collection():
    store, tiler = FakeStore(), FakeTiler()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-old"}
    store.hold("a", 2)                                                  # the serving collection, c__v1
    tiler.stored = [_doc("a", 2), _doc("b", 1, complete=False), _doc("q", 1, quarantined=True)]
    manager = _manager(store, tiler)
    swap = store.swap_alias

    async def swapping(new_physical, old_physical, stale_previous):
        # An enroll finishes into the collection being replaced, after the build's last look.
        tiler.stored.append(_doc("fresh", 1))
        store.hold("fresh", 1, collection=old_physical)

        await swap(new_physical, old_physical, stale_previous)

    store.swap_alias = swapping

    status = _run_job(manager, manager.start)

    assert status["state"] == "succeeded"
    assert status["total"] == 3 and status["skipped"] == 2 and status["reembedded"] == 1
    assert status["synced"] == 1
    assert store.swapped_to == "c__v2"
    assert store.previous_name == "c__v1"                               # retained for rollback
    assert store.metadata == {                                          # bound to the tiler's render and to this retriever
        "tiler_volume_id": "vol-test", "render_version": "rv-test",
        "retriever_signature": "sig-1", "retriever_model": "retriever-model",
    }
    assert store.indexed() == {"a": 2, "fresh": 1}                      # the collection now serving holds both
    assert all(u["collection"] == "c__v2" for u in store.upserts)
    assert tiler.metadata_patches == []                                 # nothing is noted in the tiler


def test_what_is_enrolled_while_the_build_is_filled_is_found_by_its_second_pass():
    store, tiler = FakeStore(), FakeTiler()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-test"}
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)
    listing = tiler.docs
    looks = []

    async def docs():
        seen = await listing()
        looks.append(len(seen))

        if len(looks) == 1:
            tiler.stored.append(_doc("during", 2))                      # taken by the tiler while the first pass runs

        return seen

    tiler.docs = docs

    status = _run_job(manager, manager.start)

    assert status["state"] == "succeeded"
    assert status["reembedded"] == 2 and status["synced"] == 0          # both in before the swap
    assert store.indexed() == {"a": 1, "during": 2}


def test_revision_releases_the_job_and_publishes_its_outcome():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)
    valkey = manager.coordinator.valkey

    _run_job(manager, manager.start)

    assert REVISION_ON not in valkey.values
    assert valkey.values[REVISION_STATUS][0]["state"] == "succeeded"


def test_revision_is_refused_while_the_tiler_is_not_serving():
    tiler = FakeTiler(info={"volume_id": "vol-test", "render_version": "rv-test",
                            "revision": {"state": "running", "serving": False}})
    manager = _manager(FakeStore(), tiler)

    with pytest.raises(ApiError) as exc:
        asyncio.run(manager.start())

    assert exc.value.status_code == 409
    assert manager._task is None
    assert REVISION_ON not in manager.coordinator.valkey.values             # the job handed back


def test_startup_mismatch_is_only_logged_by_default(caplog):
    store = FakeStore()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-old"}
    manager = _manager(store, FakeTiler())

    asyncio.run(manager.revise_if_stale(auto=False))

    assert manager._task is None
    assert "render_version mismatch" in caplog.text


def test_startup_mismatch_starts_the_revision_when_enabled():
    store, tiler = FakeStore(), FakeTiler()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-old"}
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)

    status = _run_job(manager, lambda: manager.revise_if_stale(auto=True))

    assert status["state"] == "succeeded"
    assert store.metadata["render_version"] == "rv-test"


def test_startup_mismatch_leaves_a_revision_running_elsewhere_alone():
    store, tiler = FakeStore(), FakeTiler()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-old"}
    other = make_coordinator(store)
    manager = _manager(store, tiler, make_coordinator(store, valkey=other.valkey))

    async def go():
        await other.acquire_revision()
        await manager.revise_if_stale(auto=True)                        # no raise: it runs there

    asyncio.run(go())

    assert manager._task is None


def test_startup_without_mismatch_starts_nothing():
    store = FakeStore()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-test"}
    manager = _manager(store, FakeTiler())

    asyncio.run(manager.revise_if_stale(auto=True))

    assert manager._task is None


def test_revision_aborts_when_the_tiler_render_version_changes_mid_build():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)

    async def go():
        await manager.start()
        tiler._info = {**tiler._info, "render_version": "rv-newer"}    # tiler redeployed meanwhile
        await manager._task

        return manager.status

    status = asyncio.run(go())

    assert status["state"] == "failed" and "changed during the build" in status["error"]
    assert not hasattr(store, "swapped_to")
    assert store.dropped == ["c__v2"]


def test_revision_with_failed_docs_does_not_swap():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1), _doc("bad", 1)]
    tiler.fail_tiles = {("bad", 0)}
    manager = _manager(store, tiler)

    status = _run_job(manager, manager.start)

    assert status["state"] == "failed"
    assert status["failed_doc_ids"] == ["bad"]
    assert not hasattr(store, "swapped_to")
    assert store.dropped == ["c__v2"]                                   # aborted build removed


def test_revision_that_lost_its_job_does_not_swap_and_leaves_the_build_alone():
    """Its process stalled past the lock: another job may have come after by then, and
    it builds under the same name — a job that is nobody's must not drop that build."""
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)

    async def the_lock_runs_out():
        stalled(manager.coordinator)

    store.on_build = the_lock_runs_out

    status = _run_job(manager, manager.start)

    assert status["state"] == "failed" and "lost" in status["error"]
    assert not hasattr(store, "swapped_to")
    assert store.dropped == []                                          # the next revision drops what is left


def test_a_revision_that_cannot_keep_its_job_is_stopped_and_drops_its_build():
    """Valkey has not answered for too long: the job stops while it is still this
    process's — so the build is its own to drop."""
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    coordinator = make_coordinator(store, ttl=0.2)                      # nothing renews it: Valkey is away
    manager = _manager(store, tiler, coordinator)

    async def valkey_goes_away():
        coordinator.valkey.down = True
        await asyncio.sleep(5)

    tiler.docs = valkey_goes_away                                       # while the build's first pass lists the tiler

    status = _run_job(manager, manager.start)

    assert status["state"] == "failed" and "Valkey has not answered" in status["error"]
    assert not hasattr(store, "swapped_to")
    assert store.dropped == ["c__v2"]
    assert coordinator._holds == {}                                      # and the job is let go of


def test_second_job_is_rejected_while_running():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)

    async def go():
        await manager.start()

        with pytest.raises(ApiError) as exc:
            await manager.start()

        await manager._task

        return exc.value.status_code

    assert asyncio.run(go()) == 409


def test_job_of_another_live_process_is_reported_not_repeated():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    first = _manager(store, tiler)
    second = _manager(store, tiler, make_coordinator(store, valkey=first.coordinator.valkey))

    async def go():
        await first.start()

        with pytest.raises(ApiError) as exc:
            await second.start()

        status = await second.get_status()                              # any process answers
        await first._task

        return exc.value, status

    error, status = asyncio.run(go())

    assert error.status_code == 409
    assert error.details["status"]["owner"]["token"] == first.coordinator.token
    assert status["kind"] == "revision" and status["owner"]["token"] == first.coordinator.token


def test_job_of_a_dead_process_is_reported_lost_and_a_new_one_starts():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    dead = make_coordinator(store)
    manager = _manager(store, tiler, make_coordinator(store, valkey=dead.valkey))

    async def go():
        await dead.acquire_revision()
        await dead.set_status({"kind": "revision", "state": "running", "owner": dead.identity})
        ran_out(dead)                                                   # its process was killed, a ttl ago

        lost = await manager.get_status()

        await manager.start()
        await manager._task

        return lost, manager.status

    lost, status = asyncio.run(go())

    assert lost["state"] == "failed" and "owner lost" in lost["error"]
    assert status["state"] == "succeeded"
    assert status["owner"]["token"] == manager.coordinator.token


def test_rollback_requires_a_previous_collection():
    manager = _manager(FakeStore(), FakeTiler())

    with pytest.raises(ApiError) as exc:
        asyncio.run(manager.start_rollback())

    assert exc.value.status_code == 409
    assert REVISION_ON not in manager.coordinator.valkey.values


def test_rollback_is_refused_across_render_versions():
    store, tiler = FakeStore(), FakeTiler()
    store.physical_name, store.previous_name = "c__v2", "c__v1"
    store.collection_metadata = {"c__v1": {"render_version": "rv-before-the-tiler-upgrade"}}
    manager = _manager(store, tiler)

    with pytest.raises(ApiError) as exc:
        asyncio.run(manager.start_rollback())

    assert exc.value.status_code == 409 and "render_version" in exc.value.message
    assert manager._task is None


def test_rollback_is_refused_to_a_collection_another_retriever_built():
    store, tiler = FakeStore(), FakeTiler()
    store.physical_name, store.previous_name = "c__v2", "c__v1"
    store.collection_metadata = {"c__v1": {"render_version": "rv-test", "retriever_signature": "sig-of-the-old-model"}}
    manager = _manager(store, tiler)

    with pytest.raises(ApiError) as exc:
        asyncio.run(manager.start_rollback())

    assert exc.value.status_code == 409 and "another retriever" in exc.value.message
    assert manager._task is None


def test_a_revision_replaces_a_collection_another_retriever_built():
    """The remedy for RETRIEVER_MISMATCH: the build is this retriever's, whatever the
    collection it replaces was."""
    store, tiler = FakeStore(), FakeTiler()
    store.metadata = {"tiler_volume_id": "vol-test", "render_version": "rv-test", "retriever_signature": "sig-of-the-old-model"}
    tiler.stored = [_doc("a", 1)]
    binding = FakeBinding(fits=False)
    manager = _manager(store, tiler, binding=binding)

    status = _run_job(manager, manager.start)

    assert status["state"] == "succeeded" and store.swapped_to == "c__v2"
    assert store.metadata["retriever_signature"] == "sig-1"
    assert binding.fits(store.metadata)


def test_rollback_brings_the_restored_collection_to_what_the_tiler_holds_now():
    store, tiler = FakeStore(), FakeTiler()
    store.physical_name, store.previous_name = "c__v2", "c__v1"
    store.collection_metadata = {"c__v1": {"render_version": "rv-test"}}
    store.hold("old", 1, collection="c__v1")
    store.hold("deleted-since", 1, collection="c__v1")                  # gone from the tiler after c__v1 stopped serving
    tiler.stored = [_doc("old", 1), _doc("new", 1)]                     # "new" was enrolled into c__v2 only
    manager = _manager(store, tiler)

    status = _run_job(manager, manager.start_rollback)

    assert status["state"] == "succeeded" and status["synced"] == 1
    assert status["collection"] == "c__v1" and status["abandoned"] == "c__v2"
    assert store.dropped == ["c__v2"]                                   # once the enrolls in flight ended
    assert store.indexed() == {"old": 1, "new": 1}
    assert [p["doc_id"] for u in store.upserts for p in u["payloads"]] == ["new"]
    assert {u["collection"] for u in store.upserts} == {"c__v1"}


def test_revision_api_starts_in_background_and_reports_status():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]

    app = build_app(store=store, tiler=tiler, retriever=FakeRetriever())
    app.include_router(revision_api.router)
    app.state.revision = _manager(store, tiler, app.state.coordinator)

    with TestClient(app) as client:
        started = client.post("/revision")
        assert started.status_code == 202
        assert started.json()["state"] == "running"

        status = client.get("/revision").json()
        assert status["kind"] == "revision"


# ---------------------------------------------------------------------------
# a job that stops: failed before its alias move, degraded after
# ---------------------------------------------------------------------------

def test_the_build_takes_passes_until_one_finds_nothing_to_do_and_no_more_than_its_bound():
    """Under a steady stream of enrolls no pass finds the build settled: it is swapped
    in after BUILD_PASSES, and the pass after the swap indexes the rest."""
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("doc-0", 1)]
    manager = _manager(store, tiler)
    listing = tiler.docs
    looks = []

    async def docs():
        seen = await listing()
        looks.append(len(seen))

        if not hasattr(store, "swapped_to"):
            tiler.stored.append(_doc(f"doc-{len(looks)}", 1))           # another one comes in during every pass

        return seen

    tiler.docs = docs

    status = _run_job(manager, manager.start)

    assert status["state"] == "succeeded"
    assert looks == [1, 2, 3, 4, 5, 6]                                  # five passes over the build, one after the swap
    assert status["reembedded"] == RevisionManager.BUILD_PASSES and status["synced"] == 1
    assert store.indexed() == {f"doc-{n}": 1 for n in range(6)}


def test_a_job_failed_by_a_backend_after_its_swap_is_degraded_and_the_swap_stands():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)
    listing = tiler.docs
    swap = store.swap_alias

    async def swap_then_the_tiler_goes_away(*args):
        await swap(*args)
        tiler.stored.append(_doc("late", 1))                           # enrolled into the old collection at the swap

        async def unavailable():
            raise ApiError(status_code=503, message="tiler is unavailable")

        tiler.docs = unavailable

    store.swap_alias = swap_then_the_tiler_goes_away

    status = dict(_run_job(manager, manager.start))

    assert status["state"] == "degraded" and "tiler is unavailable" in status["error"]
    assert store.swapped_to == "c__v2" and store.dropped == []          # the swap stands, the build is not dropped
    assert REVISION_ON not in manager.coordinator.valkey.values         # the job is over

    tiler.docs = listing                                                # the tiler is back
    done = asyncio.run(manager.reconciler.reconcile())                  # the pass every process runs anyway

    assert done.indexed == 1 and store.indexed() == {"a": 1, "late": 1}


def test_a_job_shut_down_after_its_swap_is_degraded():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)
    reconcile = manager.reconciler.reconcile

    async def never_ending_after_the_swap(*, collection=None):
        if collection is None:
            await asyncio.Event().wait()                                # the pass over the collection now serving

        return await reconcile(collection=collection)

    manager.reconciler.reconcile = never_ending_after_the_swap

    async def go():
        await manager.start()

        while manager.status.get("phase") != "syncing":
            await asyncio.sleep(0.001)

        await manager.close()                                           # shutdown

        return dict(manager.coordinator.valkey.values[REVISION_STATUS][0])

    left = asyncio.run(go())

    assert left["state"] == "degraded" and "cancelled" in left["error"]
    assert store.swapped_to == "c__v2"


def _left_running(store, tiler, **status):
    """A job its process left `running` and died; returns the manager of another, live process."""
    dead = make_coordinator(store)
    valkey = dead.valkey
    valkey.values[REVISION_STATUS] = ({"state": "running", "owner": dead.identity, **status}, None)

    return _manager(store, tiler, make_coordinator(store, valkey=valkey))


def test_a_job_whose_process_died_reads_by_whether_its_alias_had_moved():
    store, tiler = FakeStore(), FakeTiler()                             # serving c__v1

    before = _left_running(store, tiler, kind="revision", collection="c__v2", phase="building")
    after = _left_running(store, tiler, kind="rollback", collection="c__v1", abandoned="c__v2", phase="syncing")

    assert asyncio.run(before.get_status())["state"] == "failed"        # POST /revision starts anew
    assert asyncio.run(after.get_status())["state"] == "degraded"       # served already; a pass indexes the rest


def test_a_new_job_starts_after_a_dead_one():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _left_running(store, tiler, kind="revision", collection="c__v2", phase="building")

    status = _run_job(manager, manager.start)

    assert status["state"] == "succeeded" and status["owner"]["token"] == manager.coordinator.token


def test_rollback_waits_for_the_enrolls_in_flight_before_it_drops_the_abandoned_collection():
    """An enroll that resolved the abandoned collection before the repoint may still be
    writing into it: it is not dropped under the enroll."""
    store, tiler = FakeStore(), FakeTiler()
    store.physical_name, store.previous_name = "c__v2", "c__v1"
    store.collection_metadata = {"c__v1": {"render_version": "rv-test"}}
    manager = _manager(store, tiler)
    manager.coordinator.DRAIN_POLL_SEC = 0.005
    elsewhere = make_coordinator(store, valkey=manager.coordinator.valkey)
    seen = {}

    async def go():
        async with elsewhere.enrolling("long"):
            await manager.start_rollback()

            while manager.status.get("phase") != "syncing":
                await asyncio.sleep(0.001)

            await asyncio.sleep(0.05)
            seen["dropped while the enroll runs"] = list(store.dropped)

        await manager._task

    asyncio.run(go())

    assert seen == {"dropped while the enroll runs": []}
    assert store.dropped == ["c__v2"] and manager.status["state"] == "succeeded"


def test_a_job_shut_down_while_building_is_failed():
    store, tiler = FakeStore(), FakeTiler()
    tiler.stored = [_doc("a", 1)]
    manager = _manager(store, tiler)
    reached = asyncio.Event()

    async def stall():
        reached.set()
        await asyncio.sleep(60)

    store.on_build = stall

    async def go():
        await manager.start()
        await reached.wait()
        await manager.close()

        return manager.status

    status = asyncio.run(go())

    assert status["state"] == "failed" and "cancelled" in status["error"]
    assert not hasattr(store, "swapped_to")

"""Coordinator over an in-memory Valkey: locks that run out by themselves, the work
that is stopped when its lock cannot be kept, documents being enrolled or held by a
reconcile pass, drain, the revision job, the reconcile lead."""

from __future__ import annotations

import asyncio
import time

import pytest

from virag.coordination import RECONCILE_ON, REVISION_ON, EnrollInProgress, LockLost
from virag.errors import ApiError

from conftest import FakeStore, make_coordinator, ran_out, stalled


# Short enough for a test to wait out, long enough for a busy machine: renewed every
# 0.1 s, the work stopped 0.32 s after the last renewal.
TTL = 0.4


def _pair(ttl: float = 30):
    """Two processes sharing one Valkey and one Qdrant."""
    store = FakeStore()
    a = make_coordinator(store, ttl=ttl)
    b = make_coordinator(store, valkey=a.valkey, ttl=ttl)

    return store, a, b


async def _kept(coordinator, work):
    """Run `work()` while the coordinator renews what it holds, as a process does."""
    keeper = asyncio.create_task(coordinator.keep())

    try:
        return await work()

    finally:
        keeper.cancel()


# ---------------------------------------------------------------------------
# locks: taken, renewed, run out
# ---------------------------------------------------------------------------

def test_a_lock_is_a_key_with_the_holders_token_and_a_ttl():
    _, a, _ = _pair()

    async def go():
        async with a.enrolling("doc") as physical:
            held = dict(a.valkey.values)

        return physical, held

    physical, held = asyncio.run(go())
    value, expires_at = held["enroll:doc"]

    assert physical == "c__v1"                                          # pinned to the serving collection
    assert value == a.token                                             # the name: what, the value: who
    assert 0 < expires_at - time.monotonic() <= 30
    assert "enroll:doc" not in a.valkey.values                          # released


def test_what_is_held_is_renewed_for_as_long_as_the_work_runs():
    _, a, b = _pair(TTL)

    async def work():
        async with a.enrolling("doc"):
            await asyncio.sleep(TTL * 2.5)                              # far past the ttl

            with pytest.raises(EnrollInProgress):
                async with b.enrolling("doc"):
                    pass

            return a.holds_enroll("doc")

    assert asyncio.run(_kept(a, work)) is True


def test_everything_held_is_renewed_in_one_round_trip():
    _, a, _ = _pair(TTL)
    asked = []
    renew = a.valkey.set_ifeq_each

    async def counted(names, value, expected, ttl_sec):
        asked.append(sorted(names))

        return await renew(names, value, expected, ttl_sec)

    a.valkey.set_ifeq_each = counted

    async def work():
        assert await a.lead_reconcile()

        async with a.enrolling("doc"):
            async with a.holding(["x", "y"]):
                await asyncio.sleep(TTL * 0.3)                          # one renewal

    asyncio.run(_kept(a, work))

    assert asked == [["enroll:doc", "enroll:x", "enroll:y", RECONCILE_ON]]


def test_the_locks_of_a_process_that_died_run_out_by_themselves():
    """Nobody takes anything over: once the ttl has passed, the name is free."""
    _, dead, b = _pair(0.05)

    async def go():
        await dead._take(["enroll:doc"])                                # and its process is killed
        await dead.acquire_revision()

        with pytest.raises(EnrollInProgress):
            async with b.enrolling("doc"):
                pass

        held = await b.acquire_revision()
        await asyncio.sleep(0.08)

        async with b.enrolling("doc"):
            return held, await b.acquire_revision()

    held, taken = asyncio.run(go())

    assert held is not None and taken is None


# ---------------------------------------------------------------------------
# the work is stopped when its lock cannot be kept
# ---------------------------------------------------------------------------

def test_work_is_stopped_while_its_lock_still_holds_when_valkey_does_not_answer():
    """Three renewals went unanswered: the work is told to stop before the lock runs
    out, and what it cleans up on the way out is still done under it."""
    _, a, _ = _pair(TTL)
    seen = {}

    async def work():
        began = time.monotonic()

        try:
            async with a.enrolling("doc"):
                a.valkey.down = True

                try:
                    await asyncio.sleep(TTL * 5)

                finally:
                    seen["its own while it cleans up"] = a.holds_enroll("doc")

        except LockLost as e:
            return e, time.monotonic() - began

    lost, took = asyncio.run(_kept(a, work))

    assert lost.status_code == 503 and "Retry-After" in lost.headers
    assert "Valkey has not answered" in lost.message and "enroll:doc" in lost.message
    assert TTL * 0.7 < took < TTL                                       # at four fifths of the ttl
    assert seen == {"its own while it cleans up": True}
    assert a._holds == {}                                                # and it holds nothing any more


def test_an_outage_shorter_than_that_stops_nothing():
    _, a, _ = _pair(TTL)

    async def work():
        async with a.enrolling("doc"):
            a.valkey.down = True
            await asyncio.sleep(TTL * 0.5)                              # two renewals unanswered
            a.valkey.down = False
            await asyncio.sleep(TTL * 1.5)                              # renewed again, past the first deadline

            return a.holds_enroll("doc")

    assert asyncio.run(_kept(a, work)) is True


def test_work_whose_lock_is_found_gone_is_stopped_at_once_and_cleans_nothing_up():
    """The process stalled for longer than the ttl, or the key was removed: the name may
    be another's by now, and the work finds that out at the next renewal."""
    _, a, b = _pair(TTL)
    seen = {}

    async def work():
        began = time.monotonic()

        try:
            async with a.enrolling("doc"):
                ran_out(a)
                await b._take(["enroll:doc"])                           # another enrolls the document meanwhile

                try:
                    await asyncio.sleep(TTL * 5)

                finally:
                    seen["its own while it cleans up"] = a.holds_enroll("doc")

        except LockLost as e:
            return e, time.monotonic() - began

    lost, took = asyncio.run(_kept(a, work))

    assert "ran out" in lost.message
    assert took < TTL * 0.5                                             # at the next renewal, not at the deadline
    assert seen == {"its own while it cleans up": False}
    assert a.valkey.values["enroll:doc"][0] == b.token                  # the other's lock is left alone


def test_a_process_awake_after_a_stall_knows_by_its_own_clock_and_releases_nothing():
    _, a, b = _pair()

    async def go():
        async with a.enrolling("doc"):
            stalled(a)
            await b._take(["enroll:doc"])

            return a.holds_enroll("doc")

    assert asyncio.run(go()) is False
    assert a.valkey.values["enroll:doc"][0] == b.token


def test_a_deadline_or_a_cancellation_of_the_works_own_is_not_a_lost_lock():
    _, a, _ = _pair()

    async def go():
        with pytest.raises(TimeoutError):
            async with a.enrolling("doc"):
                async with asyncio.timeout(0.01):
                    await asyncio.sleep(1)

        async def enroll():
            async with a.enrolling("doc"):
                await asyncio.sleep(1)

        task = asyncio.create_task(enroll())
        await asyncio.sleep(0.01)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        return dict(a.valkey.values), dict(a._holds)

    assert asyncio.run(go()) == ({}, {})                                # released both times


def test_a_lock_valkey_cannot_be_told_to_drop_runs_out_by_itself():
    _, a, b = _pair(0.05)

    async def go():
        async with a.enrolling("doc"):
            a.valkey.down = True                                        # Valkey goes away while the enroll runs

        a.valkey.down = False
        left = "enroll:doc" in a.valkey.values
        await asyncio.sleep(0.08)

        async with b.enrolling("doc"):                                  # free again, without anybody doing anything
            return left, dict(a._holds)

    assert asyncio.run(go()) == (True, {})


def test_nothing_is_taken_while_valkey_is_unreachable():
    _, a, _ = _pair()
    a.valkey.down = True

    async def go():
        async with a.enrolling("doc"):
            pass

    with pytest.raises(ApiError) as exc:
        asyncio.run(go())

    assert exc.value.status_code == 503 and a._holds == {}


def test_close_releases_what_is_still_held():
    _, a, _ = _pair()

    async def go():
        assert await a.lead_reconcile()
        await a.close()

    asyncio.run(go())

    assert a.valkey.values == {} and a._holds == {}


# ---------------------------------------------------------------------------
# documents being enrolled or held, drain
# ---------------------------------------------------------------------------

def test_a_document_is_enrolled_by_one_request_at_a_time():
    _, a, b = _pair()

    async def go():
        refused = []

        async with a.enrolling("doc"):
            for coordinator in (a, b):                                  # the same process, and another
                with pytest.raises(EnrollInProgress) as exc:
                    async with coordinator.enrolling("doc"):
                        pass

                refused.append((exc.value.status_code, exc.value.code))

            still = a.holds_enroll("doc")                               # a refused enroll releases nothing

            async with b.enrolling("other"):                            # another document is free
                pass

        async with b.enrolling("doc"):                                  # and this one, once released
            pass

        return refused, still

    refused, still = asyncio.run(go())

    assert refused == [(409, "ENROLL_IN_PROGRESS")] * 2
    assert still is True


def test_enrolling_now_spans_processes():
    _, a, b = _pair()

    async def go():
        async with a.enrolling("from-a"):
            async with b.enrolling("from-b"):
                both = await a.enrolling_now()
                ran_out(b)                                              # b's process died, and its ttl passed

                return both, await a.enrolling_now()

    both, alive = asyncio.run(go())

    assert both == {"from-a": a.token, "from-b": b.token}
    assert alive == {"from-a": a.token}


def test_holding_takes_the_free_documents_and_leaves_the_ones_being_enrolled():
    _, a, b = _pair()

    async def go():
        async with b.enrolling("busy"):                                 # an enroll elsewhere
            async with a.holding(["free-1", "busy", "free-2"]) as taken:
                inside = await a.enrolling_now()

        return taken, inside, await a.enrolling_now()

    taken, inside, after = asyncio.run(go())

    assert taken == {"free-1", "free-2"}
    assert inside == {"free-1": a.token, "free-2": a.token, "busy": b.token}
    assert after == {}                                                  # released, and the other's left alone


def test_a_held_document_refuses_an_enroll_until_it_is_released():
    _, a, b = _pair()

    async def go():
        async with a.holding(["doc"]):
            try:
                async with b.enrolling("doc"):
                    return "enrolled under the hold"

            except EnrollInProgress:
                pass

        async with b.enrolling("doc"):
            return "refused, then enrolled"

    assert asyncio.run(go()) == "refused, then enrolled"


def test_holding_leaves_a_document_this_process_is_enrolling_itself():
    _, a, _ = _pair()

    async def go():
        async with a.enrolling("mine"):
            async with a.holding(["mine", "other"]) as taken:
                pass

            return taken, await a.enrolling_now()                       # the enroll still holds its own

    assert asyncio.run(go()) == ({"other"}, {"mine": a.token})


def test_holding_releases_what_it_took_when_the_work_fails():
    _, a, _ = _pair()

    async def go():
        try:
            async with a.holding(["x", "y"]):
                raise RuntimeError("the pass failed")

        except RuntimeError:
            return await a.enrolling_now()

    assert asyncio.run(go()) == {}


def test_a_batch_that_cannot_be_kept_is_stopped_like_an_enroll():
    _, a, _ = _pair(TTL)

    async def work():
        async with a.holding(["x", "y"]):
            a.valkey.down = True
            await asyncio.sleep(TTL * 5)

    with pytest.raises(LockLost) as exc:
        asyncio.run(_kept(a, work))

    assert "enroll:x and 1 more" in exc.value.message


def test_drain_waits_for_the_enrolls_in_flight_and_no_later_one():
    _, a, b = _pair()
    a.DRAIN_POLL_SEC = 0.005

    async def go():
        release = asyncio.Event()

        async def slow_enroll():
            async with b.enrolling("long"):                             # may write the old collection
                await release.wait()

        task = asyncio.create_task(slow_enroll())
        await asyncio.sleep(0)

        assert await a.drain(timeout=0.02) is False                     # still enrolling

        draining = asyncio.create_task(a.drain(timeout=1))
        await asyncio.sleep(0)                                          # it has seen who is in flight

        async with a.enrolling("late"):                                 # taken after the swap
            release.set()
            assert await draining is True                               # not waited for

        await task

    asyncio.run(go())


def test_drain_does_not_wait_for_a_process_that_died():
    _, a, b = _pair(0.05)
    a.DRAIN_POLL_SEC = 0.005

    async def go():
        await b._take(["enroll:orphan"])                                # and b is killed

        return await a.drain(timeout=1)                                 # its lock runs out by itself

    assert asyncio.run(go()) is True


# ---------------------------------------------------------------------------
# revision job
# ---------------------------------------------------------------------------

def test_acquire_refuses_while_the_job_is_held_with_its_status():
    _, a, b = _pair()

    async def go():
        assert await a.acquire_revision() is None
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity})

        return await b.acquire_revision(), await a.acquire_revision()   # another process, and the same

    other, same = asyncio.run(go())

    assert other["owner"]["token"] == a.token and same["state"] == "running"
    assert a.valkey.values[REVISION_ON][0] == a.token


def test_the_job_is_stopped_when_it_cannot_be_kept():
    _, a, _ = _pair(TTL)
    seen = {}

    async def work():
        await a.acquire_revision()

        try:
            async with a.revising():
                a.valkey.down = True

                try:
                    await asyncio.sleep(TTL * 5)

                finally:
                    seen["its own while it drops the build"] = a.owns_revision()

        finally:
            await a.release_revision()

    with pytest.raises(LockLost):
        asyncio.run(_kept(a, work))

    assert seen == {"its own while it drops the build": True} and a._holds == {}


def test_a_job_that_was_never_taken_does_not_run():
    _, a, _ = _pair()

    async def go():
        async with a.revising():
            pass

    with pytest.raises(LockLost):
        asyncio.run(go())


def test_a_process_that_lost_the_job_neither_owns_nor_publishes_it():
    _, a, b = _pair()

    async def go():
        await a.acquire_revision()
        stalled(a)
        await b.acquire_revision()                                      # the job after
        await b.set_status({"state": "running", "owner": b.identity})

        owns = a.owns_revision()
        await a.set_status({"state": "succeeded", "owner": a.identity})
        await a.release_revision()

        return owns, await b.get_status()

    owns, status = asyncio.run(go())

    assert owns is False
    assert status["owner"]["token"] == b.token and status["state"] == "running"
    assert a.valkey.values[REVISION_ON][0] == b.token


def test_status_of_a_job_whose_owner_died_is_failed():
    _, a, b = _pair()

    async def go():
        await a.acquire_revision()
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity})
        ran_out(a)

        return await b.get_status()

    status = asyncio.run(go())

    assert status["state"] == "failed" and "owner lost" in status["error"]


def test_status_of_a_job_another_has_taken_the_place_of_is_failed():
    """The next job holds `revision:on` and has not published yet: the status still
    names the one before, which no longer holds it."""
    _, a, b = _pair()

    async def go():
        await a.acquire_revision()
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity})
        ran_out(a)
        await b.acquire_revision()

        return await b.get_status()

    assert asyncio.run(go())["state"] == "failed"


def test_status_of_a_job_whose_owner_died_after_its_alias_move_is_degraded():
    """The collection the job was moving the alias to serves: nothing to redo, and what
    it may lack is the reconcile pass's to index."""
    store, a, b = _pair()

    async def go():
        await a.acquire_revision()
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity, "collection": store.physical_name})
        ran_out(a)

        return await b.get_status()

    status = asyncio.run(go())

    assert status["state"] == "degraded" and "owner lost" in status["error"] and "after the alias move" in status["error"]


def test_status_of_a_job_whose_owner_died_while_building_is_failed():
    _, a, b = _pair()

    async def go():
        await a.acquire_revision()
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity, "collection": "c__v2"})   # the build
        ran_out(a)

        return await b.get_status()

    status = asyncio.run(go())

    assert status["state"] == "failed" and status["error"].startswith("owner lost") and "alias" not in status["error"]


def test_status_without_any_job_is_idle():
    _, a, _ = _pair()

    assert asyncio.run(a.get_status()) == {"state": "idle"}


# ---------------------------------------------------------------------------
# reconcile lead
# ---------------------------------------------------------------------------

def test_the_reconcile_lead_is_held_by_one_process_and_free_once_it_died():
    _, a, b = _pair()

    async def go():
        first = (await a.lead_reconcile(), await b.lead_reconcile())
        again = await a.lead_reconcile()
        ran_out(a)                                                      # a died, and its ttl passed
        after = await b.lead_reconcile()

        return first, again, after

    assert asyncio.run(go()) == ((True, False), True, True)


def test_the_lead_is_kept_while_the_leader_lives():
    _, a, b = _pair(TTL)

    async def work():
        assert await a.lead_reconcile()
        await asyncio.sleep(TTL * 2.5)

        return await a.lead_reconcile(), await b.lead_reconcile()

    assert asyncio.run(_kept(a, work)) == (True, False)


def test_a_lead_that_ran_out_is_taken_anew_by_whoever_comes_first():
    _, a, b = _pair()

    async def go():
        assert await a.lead_reconcile()
        stalled(a)                                                      # Valkey was away for longer than the ttl

        back = await a.lead_reconcile()                                 # free: a is the first to ask
        stalled(a)
        lost = (await b.lead_reconcile(), await a.lead_reconcile())     # this time b is

        return back, lost

    assert asyncio.run(go()) == (True, (True, False))

"""Coordinator over an in-memory Valkey: leases, documents being enrolled or held by a
reconcile pass, drain, the revision job, the reconcile lead."""

from __future__ import annotations

import asyncio

import pytest

from virag.coordination import RECONCILE_ON, REVISION_ON, EnrollInProgress
from virag.errors import ApiError

from conftest import FakeStore, FakeValkey, lease_key, make_coordinator


def _pair():
    """Two processes sharing one Valkey and one Qdrant."""
    store = FakeStore()
    a = make_coordinator(store)
    b = make_coordinator(store, valkey=a.valkey)

    return store, a, b


# ---------------------------------------------------------------------------
# lease
# ---------------------------------------------------------------------------

def test_register_takes_a_lease_with_the_ttl():
    valkey = FakeValkey()
    coordinator = make_coordinator(valkey=valkey)
    valkey.values.clear()

    asyncio.run(coordinator.register())

    value, expires_at = valkey.values[lease_key(coordinator)]
    assert value["token"] == coordinator.token and expires_at is not None


def test_heartbeat_renews_the_lease():
    coordinator = make_coordinator(ttl=0.03)

    async def go():
        await coordinator.register()
        task = asyncio.create_task(coordinator.heartbeat())
        await asyncio.sleep(0.1)                                        # past the ttl: renewed
        alive = await coordinator.valkey.exists(lease_key(coordinator))
        task.cancel()

        return alive

    assert asyncio.run(go()) is True


def _never_killed(monkeypatch) -> list:
    killed = []
    monkeypatch.setattr("virag.coordination.os.kill", lambda pid, sig: killed.append(sig), raising=False)

    return killed


def test_a_process_that_finds_its_lease_expired_goes_on_under_a_new_one(monkeypatch, caplog):
    """It does not stop: after an outage of Valkey every process would, all at once —
    and none of them needs Valkey to answer a chat."""
    coordinator = make_coordinator(ttl=0.03)
    killed = _never_killed(monkeypatch)
    old = coordinator.token

    async def go():
        coordinator.valkey.expire(lease_key(coordinator))               # the loop stalled past the ttl
        task = asyncio.create_task(coordinator.heartbeat())
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(go())

    assert killed == []
    assert coordinator.token != old and coordinator.identity["token"] == coordinator.token
    assert f"procs:{old}" not in coordinator.valkey.values             # the old lease never comes back
    assert coordinator.valkey.values[lease_key(coordinator)][0]["token"] == coordinator.token
    assert [record.message for record in caplog.records if "expired" in record.message and old in record.message]


def test_what_was_held_under_the_expired_lease_is_held_no_more(monkeypatch):
    """The others may have taken it: a job of this process fails at its fencing check,
    and the rollback of its enroll deletes nothing."""
    store, a, b = _pair()
    a.ttl = 0.03
    _never_killed(monkeypatch)

    async def go():
        seen = {}

        async with a.enrolling("doc"):
            await a.acquire_revision()
            assert await a.lead_reconcile()
            seen["before"] = (await a.holds_enroll("doc"), await a.owns_revision())

            a.valkey.expire(lease_key(a))
            task = asyncio.create_task(a.heartbeat())
            await asyncio.sleep(0.05)
            task.cancel()

            seen["after"] = (await a.holds_enroll("doc"), await a.owns_revision())
            seen["taken over by another"] = await b.acquire_revision() is None

        seen["leads again"] = await a.lead_reconcile()                  # under its new lease, like anybody

        return seen

    assert asyncio.run(go()) == {
        "before": (True, True),
        "after": (False, False),
        "taken over by another": True,
        "leads again": True,
    }


def test_a_hold_taken_under_the_expired_lease_is_let_go_of_by_the_token_it_was_taken_with():
    """The process has another token by the time its enroll ends: it does not hold the
    document any more, yet the key is its own to remove — or another's, if taken over."""
    _, a, b = _pair()
    a.ttl = 0.03

    async def lose_the_lease():
        a.valkey.expire(lease_key(a))
        task = asyncio.create_task(a.heartbeat())
        await asyncio.sleep(0.05)
        task.cancel()

    async def go():
        seen = {}

        async with a.enrolling("left-alone"):
            await lose_the_lease()

        seen["nobody took it over"] = "enroll:left-alone" in a.valkey.values

        async with a.enrolling("taken-over"):
            await lose_the_lease()

            async with b.enrolling("taken-over"):                       # its holder reads as dead: b takes it
                pass

            await b._take("enroll:taken-over")                          # and holds it when a's enroll ends

        seen["another process holds it now"] = a.valkey.values["enroll:taken-over"][0] == b.token

        return seen

    assert asyncio.run(go()) == {"nobody took it over": False, "another process holds it now": True}


def test_heartbeat_retries_while_valkey_is_unreachable_and_survives_its_return(monkeypatch):
    """Valkey away for longer than the ttl, then back with the lease gone: no process
    stops, each takes a new lease."""
    coordinator = make_coordinator(ttl=0.03)
    killed = _never_killed(monkeypatch)
    old = coordinator.token

    async def go():
        coordinator.valkey.down = True
        task = asyncio.create_task(coordinator.heartbeat())
        await asyncio.sleep(0.06)                                       # two ttls without Valkey

        during = coordinator.token
        coordinator.valkey.expire(lease_key(coordinator))               # what the outage did to the lease
        coordinator.valkey.down = False
        await asyncio.sleep(0.05)
        task.cancel()

        return during

    during = asyncio.run(go())

    assert killed == []
    assert during == old                                                # nothing changes while it cannot be told
    assert coordinator.token != old and lease_key(coordinator) in coordinator.valkey.values


def test_a_lease_that_survived_a_short_outage_is_kept():
    coordinator = make_coordinator(ttl=0.03)
    old = coordinator.token

    async def go():
        coordinator.valkey.down = True
        task = asyncio.create_task(coordinator.heartbeat())
        await asyncio.sleep(0.02)
        coordinator.valkey.down = False                                 # back before anything expired
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(go())

    assert coordinator.token == old


def test_what_could_not_be_released_is_released_once_valkey_answers():
    """A process lives through an outage now, so it must not keep what it finished
    during one: the document would refuse every enroll until the process restarted."""
    _, a, b = _pair()
    a.ttl = 0.03

    async def go():
        async with a.enrolling("doc"):
            a.valkey.down = True                                        # Valkey goes away while the enroll runs

        heartbeat = asyncio.create_task(a.heartbeat())
        await asyncio.sleep(0.02)
        a.valkey.down = False                                           # back before the lease ran out
        held_still = dict(await b.enrolling_now())
        await asyncio.sleep(0.03)
        heartbeat.cancel()

        async with b.enrolling("doc"):                                  # free again, without anybody dying
            return held_still, a.token

    token = a.token
    held_still, token_after = asyncio.run(go())

    assert held_still == {"doc": token}                                 # still held when Valkey came back…
    assert token_after == token                                         # …and its holder alive, under the same lease


def test_close_hands_back_the_lease_and_the_reconcile_lead():
    _, a, _ = _pair()

    async def go():
        assert await a.lead_reconcile()
        await a.close()

    asyncio.run(go())

    assert lease_key(a) not in a.valkey.values
    assert RECONCILE_ON not in a.valkey.values


# ---------------------------------------------------------------------------
# documents being enrolled or held, drain
# ---------------------------------------------------------------------------

def test_enrolling_holds_the_document_pinned_to_the_serving_collection():
    _, a, _ = _pair()

    async def go():
        async with a.enrolling("doc") as physical:
            held = dict(a.valkey.values)

        return physical, held

    physical, held = asyncio.run(go())

    assert physical == "c__v1"
    assert held["enroll:doc"][0] == a.token                             # the name: what, the value: who
    assert "enroll:doc" not in a.valkey.values                          # released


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

            still = await a.holds_enroll("doc")                         # a refused enroll releases nothing

            async with b.enrolling("other"):                            # another document is free
                pass

        async with b.enrolling("doc"):                                  # and this one, once released
            pass

        return refused, still

    refused, still = asyncio.run(go())

    assert refused == [(409, "ENROLL_IN_PROGRESS")] * 2
    assert still is True


def test_a_document_of_a_dead_process_is_taken_over():
    _, stalled, b = _pair()

    async def go():
        stale = stalled.enrolling("doc")
        await stale.__aenter__()
        stalled.valkey.expire(lease_key(stalled))                       # stalled past its lease

        async with b.enrolling("doc"):
            holds = (await stalled.holds_enroll("doc"), await b.holds_enroll("doc"))
            await stale.__aexit__(None, None, None)                     # the stale enroll ends meanwhile

            return holds, await b.holds_enroll("doc")

    holds, kept = asyncio.run(go())

    assert holds == (False, True)
    assert kept is True                                                 # it released nothing of b's


def test_enrolling_now_spans_processes_and_drops_dead_ones():
    _, a, b = _pair()

    async def go():
        async with a.enrolling("from-a"):
            async with b.enrolling("from-b"):
                both = await a.enrolling_now()
                a.valkey.expire(lease_key(b))                           # b's process died mid-enroll
                alive = await a.enrolling_now()
                left = sorted(name for name in a.valkey.values if name.startswith("enroll:"))

        return both, alive, left

    both, alive, left = asyncio.run(go())

    assert both == {"from-a": a.token, "from-b": b.token}
    assert alive == {"from-a": a.token}
    assert left == ["enroll:from-a"]                                    # the dead one's key is gone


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


def test_holding_takes_over_the_documents_of_a_dead_process():
    _, a, dead = _pair()

    async def go():
        a.valkey.values["enroll:orphan"] = (dead.token, None)
        a.valkey.expire(lease_key(dead))                                # it died mid-enroll

        async with a.holding(["orphan"]) as taken:
            return taken

    assert asyncio.run(go()) == {"orphan"}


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


def test_drain_ignores_documents_of_dead_processes():
    _, a, b = _pair()

    async def go():
        async with b.enrolling("orphan"):
            a.valkey.expire(lease_key(b))

            return await a.drain(timeout=0.05)

    assert asyncio.run(go()) is True


def test_enrolling_fails_as_not_ready_while_valkey_is_unreachable():
    _, a, _ = _pair()
    a.valkey.down = True

    async def go():
        async with a.enrolling("doc"):
            pass

    with pytest.raises(ApiError) as exc:
        asyncio.run(go())

    assert exc.value.status_code == 503


# ---------------------------------------------------------------------------
# revision job
# ---------------------------------------------------------------------------

def test_acquire_refuses_a_live_holder_with_its_status():
    _, a, b = _pair()

    async def go():
        assert await a.acquire_revision() is None
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity})

        return await b.acquire_revision()

    holder = asyncio.run(go())

    assert holder["owner"]["token"] == a.token
    assert a.valkey.values[REVISION_ON][0] == a.token


def test_acquire_takes_over_from_a_dead_holder_once():
    store, dead, b = _pair()
    c = make_coordinator(store, valkey=dead.valkey)

    async def go():
        await dead.acquire_revision()
        dead.valkey.expire(lease_key(dead))

        return await b.acquire_revision(), await c.acquire_revision()

    taken, refused = asyncio.run(go())

    assert taken is None                                                # b took it over
    assert refused is not None                                          # c sees b, alive
    assert dead.valkey.values[REVISION_ON][0] == b.token


def test_a_process_that_lost_the_job_neither_owns_nor_publishes_it():
    _, a, b = _pair()

    async def go():
        await a.acquire_revision()
        a.valkey.expire(lease_key(a))
        await b.acquire_revision()                                      # taken over
        await b.set_status({"state": "running", "owner": b.identity})

        owns = await a.owns_revision()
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
        a.valkey.expire(lease_key(a))

        return await b.get_status()

    status = asyncio.run(go())

    assert status["state"] == "failed" and "owner lost" in status["error"]


def test_status_of_a_job_whose_owner_died_after_its_alias_move_is_degraded():
    """The collection the job was moving the alias to serves: nothing to redo, and what
    it may lack is the reconcile pass's to index."""
    store, a, b = _pair()

    async def go():
        await a.acquire_revision()
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity, "collection": store.physical_name})
        a.valkey.expire(lease_key(a))

        return await b.get_status()

    status = asyncio.run(go())

    assert status["state"] == "degraded" and "owner lost" in status["error"] and "after the alias move" in status["error"]


def test_status_of_a_job_whose_owner_died_while_building_is_failed():
    store, a, b = _pair()

    async def go():
        await a.acquire_revision()
        await a.set_status({"kind": "revision", "state": "running", "owner": a.identity, "collection": "c__v2"})   # the build
        a.valkey.expire(lease_key(a))

        return await b.get_status()

    status = asyncio.run(go())

    assert status["state"] == "failed" and status["error"].startswith("owner lost") and "alias" not in status["error"]


def test_status_without_any_job_is_idle():
    _, a, _ = _pair()

    assert asyncio.run(a.get_status()) == {"state": "idle"}


# ---------------------------------------------------------------------------
# reconcile lead
# ---------------------------------------------------------------------------

def test_reconcile_lead_is_held_and_taken_over_from_a_dead_leader():
    _, a, b = _pair()

    async def go():
        first = (await a.lead_reconcile(), await b.lead_reconcile())
        again = await a.lead_reconcile()
        a.valkey.expire(lease_key(a))
        after = (await b.lead_reconcile(), await a.lead_reconcile())

        return first, again, after

    first, again, after = asyncio.run(go())

    assert first == (True, False)
    assert again is True
    assert after == (True, False)

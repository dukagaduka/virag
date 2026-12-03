"""Breaker: an upstream that keeps failing is given a rest, then tried again by one call."""

from __future__ import annotations

import asyncio
import logging

import pytest
from prometheus_client import REGISTRY

from virag.clients.breaker import Breaker


class Away(Exception):
    """The upstream did not answer."""


class Refused(Exception):
    """The upstream answered that it will not."""


def _breaker(failures: int = 3, rest_sec: float = 30) -> tuple[Breaker, list[float]]:
    """A breaker and the clock it reads: `now[0]` is its time."""
    now = [1000.0]

    breaker = Breaker("upstream-x", failures=failures, rest_sec=rest_sec, away=lambda e: isinstance(e, Away))
    breaker.clock = lambda: now[0]

    return breaker, now


def _call(breaker: Breaker, error: BaseException | None = None) -> str:
    """One call through the breaker: 'made' (answered or not) or 'resting' (never made)."""
    made = False

    try:
        with breaker.call():
            made = True

            if error is not None:
                raise error

    except Breaker.Resting:
        assert not made

        return "resting"

    except (Away, Refused, asyncio.CancelledError):
        pass

    return "made"


def _resting() -> float:
    return REGISTRY.get_sample_value("virag_upstream_resting", {"upstream": "upstream-x"})


def test_failures_in_a_row_give_the_upstream_a_rest():
    breaker, now = _breaker(failures=3)

    assert [_call(breaker, Away()) for _ in range(3)] == ["made"] * 3
    assert breaker.resting and _resting() == 1

    now[0] += 29.9
    assert _call(breaker) == "resting"                          # not made: the body never ran


def test_an_answer_in_between_starts_the_count_again():
    breaker, _ = _breaker(failures=3)

    for error in (Away(), Away(), None, Away(), Away()):
        _call(breaker, error)

    assert not breaker.resting

    _call(breaker, Away())
    assert breaker.resting


def test_a_refusal_is_an_answer():
    breaker, _ = _breaker(failures=3)

    for error in (Away(), Away(), Refused(), Away(), Away(), Refused(), Refused(), Refused()):
        assert _call(breaker, error) == "made"

    assert not breaker.resting


def test_the_error_of_a_call_passes_through_unchanged():
    breaker, _ = _breaker()
    error = Away("down")

    with pytest.raises(Away) as e:
        with breaker.call():
            raise error

    assert e.value is error


def test_after_the_rest_one_call_tries_and_the_others_are_still_turned_away():
    breaker, now = _breaker(failures=1)
    _call(breaker, Away())

    now[0] += 30

    with breaker.call():                                        # the trial, in flight
        assert _call(breaker) == "resting"
        assert _call(breaker) == "resting"

    assert not breaker.resting                                  # it was answered
    assert _call(breaker) == "made"


def test_an_answered_trial_ends_the_rest(caplog):
    breaker, now = _breaker(failures=2)

    with caplog.at_level(logging.WARNING):
        _call(breaker, Away())
        _call(breaker, Away())
        now[0] += 30
        _call(breaker)

    assert not breaker.resting and _resting() == 0
    assert [record.message for record in caplog.records] == [
        "upstream-x failed 2 calls in a row: it is not called for the next 30 s",
        "upstream-x answers again: it is called as before",
    ]

    # The count begins anew: one failure is not a rest.
    _call(breaker, Away())
    assert not breaker.resting


def test_a_failed_trial_begins_the_rest_again(caplog):
    breaker, now = _breaker(failures=1)
    _call(breaker, Away())

    now[0] += 30
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        assert _call(breaker, Away()) == "made"

    assert breaker.resting
    assert [record.message for record in caplog.records] == ["upstream-x still fails: it is not called for the next 30 s"]

    now[0] += 29
    assert _call(breaker) == "resting"

    now[0] += 1
    assert _call(breaker) == "made" and not breaker.resting


def test_a_refused_trial_ends_the_rest():
    breaker, now = _breaker(failures=1)
    _call(breaker, Away())

    now[0] += 30

    assert _call(breaker, Refused()) == "made"
    assert not breaker.resting


def test_a_trial_given_up_leaves_the_next_call_to_try():
    breaker, now = _breaker(failures=1)
    _call(breaker, Away())

    now[0] += 30

    assert _call(breaker, asyncio.CancelledError()) == "made"   # its caller left: nothing learnt
    assert breaker.resting

    assert _call(breaker) == "made"                             # the next one is the trial, at once
    assert not breaker.resting


def test_a_call_given_up_is_neither_a_failure_nor_an_answer():
    breaker, _ = _breaker(failures=2)

    _call(breaker, Away())
    _call(breaker, asyncio.CancelledError())
    assert not breaker.resting

    _call(breaker, Away())                                      # the second failure in a row
    assert breaker.resting


def test_a_call_from_before_the_rest_does_not_prolong_it_by_failing():
    breaker, now = _breaker(failures=1)

    try:
        with breaker.call():                                    # made while calls still went through
            _call(breaker, Away())                              # another one fails: the rest begins
            now[0] += 20

            raise Away()

    except Away:
        pass

    now[0] += 10                                                # 30 s after the rest began
    assert _call(breaker) == "made"


def test_a_call_from_before_the_rest_ends_it_by_being_answered():
    breaker, _ = _breaker(failures=1)

    with breaker.call():
        _call(breaker, Away())
        assert breaker.resting

    assert not breaker.resting

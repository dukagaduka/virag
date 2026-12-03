"""A rest for an upstream that keeps failing (a circuit breaker)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from virag import metrics


log = logging.getLogger(__name__)


class Breaker:
    """Stops the calls to an upstream that keeps failing, so that whoever can do without
    it does not wait for it every time.

    After `failures` failed calls in a row the upstream is given a rest: for `rest_sec`
    no call is made — `call()` raises `Resting` at once. Then one call is let through,
    the trial, while the others are still turned away: answered, it ends the rest;
    failed, it begins the rest again. A call given up from this side (its caller left)
    tells nothing about the upstream.

    `away` tells the error of an upstream that is away — down, silent, overloaded — from
    the error of one that answered, a refusal included: only the first counts as a
    failure. The state is this process's own.
    """

    class Resting(Exception):
        """The call was not made: the upstream is being given a rest."""


    # What tells the time (a test gives its own).
    clock = staticmethod(time.monotonic)


    def __init__(self, name: str, *, failures: int, rest_sec: float, away: Callable[[Exception], bool]):

        self.name     = name
        self.failures = failures
        self.rest_sec = rest_sec
        self.away     = away

        self._failed_in_a_row = 0
        self._rest_until: float | None = None                   # None while calls go through
        self._trial = False                                     # the trial call is in flight

        metrics.UPSTREAM_RESTING.labels(name).set(0)


    @property
    def resting(self) -> bool:
        return self._rest_until is not None


    @contextmanager
    def call(self) -> Iterator[None]:
        """Wrap one call to the upstream: `Resting` is raised instead of the call being
        made while the upstream rests, and how a call that was made ended is taken note of."""
        trial = self._admit()
        answered = None                                         # stays None for a call given up from this side

        try:
            yield
            answered = True

        except Exception as e:
            answered = not self.away(e)
            raise

        finally:
            self._settle(trial, answered)


    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _admit(self) -> bool:
        """Let a call through — True when it is the trial — or raise `Resting`."""
        if not self.resting:
            return False

        if self._trial or self.clock() < self._rest_until:     # type: ignore[operator]
            raise self.Resting(self.name)

        self._trial = True

        return True


    def _settle(self, trial: bool, answered: bool | None) -> None:
        """Take note of how a call ended: answered, failed, or (None) given up."""
        if trial:
            self._trial = False

        if answered is None:
            return

        if answered:
            self._failed_in_a_row = 0

            if self.resting:
                self._rest_until = None
                metrics.UPSTREAM_RESTING.labels(self.name).set(0)
                log.warning("%s answers again: it is called as before", self.name)

            return

        if not self.resting:
            self._failed_in_a_row += 1

            if self._failed_in_a_row >= self.failures:
                self._rest(f"failed {self._failed_in_a_row} calls in a row")

        # A call made before the rest began tells nothing new by failing during it.
        elif trial:
            self._rest("still fails")


    def _rest(self, why: str) -> None:
        self._rest_until = self.clock() + self.rest_sec

        metrics.UPSTREAM_RESTING.labels(self.name).set(1)
        log.warning("%s %s: it is not called for the next %g s", self.name, why, self.rest_sec)

"""Network and file work runs on a worker thread, not on the event loop.

Every session of the app shares one event loop. A download that runs on it
freezes the app for everybody until it ends, and what the page shows
meanwhile (a progress line, a Cancel button) only reaches the browser
afterwards. Measured in a browser with an 8 s download: another session
waited 10.4 s for its page.
"""

import asyncio
import threading
import time

import pytest
from shiny import reactive
from shiny.reactive import ExtendedTask

from pypath_shiny.services.io_tasks import (
    IO_EXECUTOR,
    MAX_CONCURRENT_IO,
    blocking_task,
    run_blocking,
    task_outcome,
)

# --- run_blocking ---------------------------------------------------------------


def test_it_returns_what_the_work_returns():
    def work(a, b, *, scale=1):
        return (a + b) * scale

    assert asyncio.run(run_blocking(work, 2, 3, scale=10)) == 50


def test_the_work_runs_on_a_worker_thread():
    async def main():
        return threading.get_ident(), await run_blocking(threading.current_thread)

    loop_thread, worker = asyncio.run(main())
    assert worker.ident != loop_thread
    assert worker.name.startswith("app-io")


def test_the_loop_keeps_running_while_the_work_waits():
    """The point of it: other sessions are served during a slow download."""

    async def main():
        ticks = 0

        async def other_sessions():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker = asyncio.create_task(other_sessions())
        await run_blocking(time.sleep, 0.3)
        ticker.cancel()
        return ticks

    assert asyncio.run(main()) >= 10


def test_an_error_in_the_work_reaches_the_caller():
    def work():
        raise ConnectionError("server away")

    with pytest.raises(ConnectionError, match="server away"):
        asyncio.run(run_blocking(work))


def test_the_pool_is_bounded():
    assert IO_EXECUTOR._max_workers == MAX_CONCURRENT_IO
    assert 2 <= MAX_CONCURRENT_IO <= 8


# --- task_outcome ---------------------------------------------------------------


class _Task:
    """What task_outcome reads of an extended task."""

    def __init__(self, status, value=None, error=None):
        self._status, self._value, self._error = status, value, error

    def status(self):
        return self._status

    def result(self):
        if self._error is not None:
            raise self._error
        return self._value


@pytest.mark.parametrize("status", ["initial", "running", "cancelled"])
def test_nothing_to_land_before_the_work_has_finished(status):
    assert task_outcome(_Task(status)) is None


def test_a_finished_task_gives_its_value():
    assert task_outcome(_Task("success", value=[1, 2])) == ("success", [1, 2])


def test_a_value_of_none_is_still_a_success():
    assert task_outcome(_Task("success", value=None)) == ("success", None)


def test_a_failed_task_gives_its_error():
    error = ConnectionError("server away")
    assert task_outcome(_Task("error", error=error)) == ("error", error)


# --- blocking_task --------------------------------------------------------------


def test_a_blocking_task_is_an_extended_task_that_runs_the_work_off_the_loop():
    def work(a, b):
        return a * b, threading.current_thread().name

    async def main():
        task = blocking_task(work)
        assert isinstance(task, ExtendedTask)
        with reactive.isolate():
            task.invoke(6, 7)
            for _ in range(500):
                if task.status() != "running":
                    break
                await asyncio.sleep(0.01)
            return task.status(), task_outcome(task)

    status, outcome = asyncio.run(main())
    assert status == "success"
    kind, (value, thread_name) = outcome
    assert (kind, value) == ("success", 42)
    assert thread_name.startswith("app-io")


def test_a_blocking_task_keeps_the_error_of_its_work():
    def work():
        raise ValueError("bad file")

    async def main():
        task = blocking_task(work)
        with reactive.isolate():
            task.invoke()
            for _ in range(500):
                if task.status() != "running":
                    break
                await asyncio.sleep(0.01)
            return task_outcome(task)

    kind, error = asyncio.run(main())
    assert kind == "error"
    assert isinstance(error, ValueError) and str(error) == "bad file"


# --- cancelling: what the pages rely on ------------------------------------------
#
# These pin down the behaviour of Shiny's extended task that "Cancel" and the
# wizard's "look these groups up instead" are built on.


async def _settle(task, wanted, ticks=500):
    for _ in range(ticks):
        if task.status() in wanted:
            return task.status()
        await asyncio.sleep(0.01)
    return task.status()


def test_a_cancelled_task_lands_nothing_even_when_its_work_ends_later():
    release = threading.Event()
    ended = threading.Event()

    def work():
        release.wait(5)
        ended.set()
        return "late"

    async def main():
        task = blocking_task(work)
        with reactive.isolate():
            task.invoke()
            await asyncio.sleep(0.05)
            task.cancel()
            status = await _settle(task, {"cancelled"})
            outcome = task_outcome(task)
            release.set()  # the abandoned work now ends
            await asyncio.get_running_loop().run_in_executor(None, ended.wait, 5)
            await asyncio.sleep(0.05)
            return status, outcome, task.status(), task_outcome(task)

    status, outcome, later_status, later_outcome = asyncio.run(main())
    assert (status, outcome) == ("cancelled", None)
    assert (later_status, later_outcome) == ("cancelled", None)


def test_cancel_then_invoke_lands_the_new_work_only():
    """The wizard cancels a lookup for other groups and starts the wanted one."""
    release = threading.Event()

    def work(label, wait):
        if wait:
            release.wait(5)
        return label

    async def main():
        task = blocking_task(work)
        with reactive.isolate():
            task.invoke("the first groups", True)
            await asyncio.sleep(0.05)
            task.cancel()
            task.invoke("the wanted groups", False)  # at once, as the page does
            status = await _settle(task, {"success", "error"})
            outcome = task_outcome(task)
            release.set()
            await asyncio.sleep(0.1)  # the first work ends now
            return status, outcome, task_outcome(task)

    status, outcome, later = asyncio.run(main())
    assert status == "success"
    assert outcome == ("success", "the wanted groups")
    assert later == ("success", "the wanted groups")

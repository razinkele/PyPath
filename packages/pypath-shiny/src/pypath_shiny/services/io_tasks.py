"""Network and file work off the event loop.

Every session of the app shares one event loop. A download, a database read
or an online lookup that runs on it freezes the app for everybody until it
ends, and whatever the page shows meanwhile (a progress line, a Cancel
button) reaches the browser only afterwards.

A page hands such work to a worker thread with ``blocking_task`` and lands
the result on the loop::

    models_task = blocking_task(list_ecobase_models)

    @reactive.effect
    @reactive.event(input.btn_list_all)
    def _list():
        models_task.invoke()              # returns at once

    @reactive.effect
    def _land():
        outcome = task_outcome(models_task)
        if outcome is None:               # not finished
            return
        with reactive.isolate():
            ...                           # set reactive values, notify

The work reads no input and shows nothing: the launching effect gathers what
it needs first. A thread cannot be interrupted, so cancelling such a task
(``task.cancel()``) stops the page waiting for it; the work itself runs to
its end and its result is dropped.
"""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from shiny import reactive
from shiny.reactive import ExtendedTask

__all__ = [
    "IO_EXECUTOR",
    "MAX_CONCURRENT_IO",
    "blocking_task",
    "run_blocking",
    "task_outcome",
]

# Downloads, lookups and file reads at once in the app's process, over all
# sessions; further ones queue. They mostly wait (for a server, a disk, a
# helper program), so they have a pool of their own and do not take the two
# workers of the integrations (services.ecosim_solver.RUN_EXECUTOR), nor
# wait behind a long spatial run.
MAX_CONCURRENT_IO = 4
IO_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_IO, thread_name_prefix="app-io"
)


async def run_blocking(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run blocking ``fn(*args, **kwargs)`` on a worker thread and await it.

    The loop serves the other sessions meanwhile. An exception raised by
    ``fn`` is raised here.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        IO_EXECUTOR, functools.partial(fn, *args, **kwargs)
    )


def blocking_task(fn: Callable[..., Any]) -> ExtendedTask:
    """An extended task that runs blocking ``fn`` on a worker thread.

    Create it in a page's server function (one per session). ``invoke`` takes
    ``fn``'s arguments and returns at once; a second ``invoke`` while the
    first runs is queued behind it, so a page that does not want that checks
    ``status()`` first.
    """

    @reactive.extended_task
    async def task(*args: Any, **kwargs: Any) -> Any:
        return await run_blocking(fn, *args, **kwargs)

    return task


def task_outcome(task: Any) -> Optional[tuple[str, Any]]:
    """What a finished task has to land, or None while it has nothing.

    ``("success", value)`` or ``("error", exception)``; None for a task that
    never ran, is running or was cancelled. Reading it in a reactive effect
    makes the effect run again when the task's status changes.
    """
    status = task.status()
    if status == "success":
        return "success", task.result()
    if status == "error":
        try:
            task.result()
        except Exception as error:  # the work's own error, to be reported
            return "error", error
    return None

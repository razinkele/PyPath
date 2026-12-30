"""Headless drives of the Ecosim page's background runs (Review Focus 5).

They check what the page-level AST tests can only pin by reading the source:
the month progress, Cancel stopping the run at its next month so a new run
starts at once, a stale result dropped, the queued text, a closed tab's
queued run, and a model load clearing the old results and scenario. One more
drive checks the browser's empty "Quasi-steady above" field.

CI and the smoke workflow leave ``tests/ui`` out. ``shiny-browser-tests.yml``
runs the folder weekly, when it is dispatched, and for a pull request that
changes the folder or that workflow. Run by hand (several minutes):

    pytest packages/pypath-shiny/tests/ui/test_ecosim_async_runs.py -v

Needs Playwright with Chromium (``python -m playwright install chromium``)
and Linux: a cancelled or retired run's thread stops at its next month
boundary, and the drives read the server's CPU time from ``/proc`` to tell
that it has stopped. Each test starts its own server on a free port, never
the live 3838, and stops it by PID: the run executor is process-wide, so a
run left computing by one test would hold a worker in the next.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

import pypath  # noqa: E402

import pypath_shiny  # noqa: E402

logger = logging.getLogger(__name__)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not Path("/proc/self/stat").exists(), reason="reads CPU time from /proc"
    ),
]

APP = Path(pypath_shiny.__file__).resolve().parent / "app.py"
LIVE_PORT = 3838
YEARS = "50"  # what ``_setup`` asks for; the other browser tests borrow it
# For a run a test interrupts. These tests were written with 50 years, when
# an LSODA run of that length on Central Baltic took about a minute; by
# December 2026 it took a few seconds and ended on its own before a test could
# cancel or retire it. The page takes at most 500 years.
LONG_YEARS = "500"
# For a run a test waits out: long enough to still be integrating while the
# test looks at the other tabs, short enough to end soon after.
AWAITED_YEARS = "200"

RUNNING = "A simulation is already running. Cancel it first."
FINISHING = "The cancelled run is finishing its current month."
CANCELLED = "Cancelled: the run stops at the end of its current month"
QUEUED = "Queued: the server runs at most 2 simulations at once"
MODEL_CHANGED = "Model changed: create the scenario again before running."
NOT_RUN = "Simulation not yet run"
NO_RESULTS = "No simulation results available"
ACCEPTED = "Running simulation..."
MONTH = re.compile(r"Month (\d+) of (\d+) \((\d+)%\)")
# A new run is accepted within this many seconds of the Cancel click: the
# cancelled run stops at its next month boundary (a 500-year run takes most of
# a minute to end on its own).
RESTART_LIMIT = 5.0
PROGRESS_WAIT = 20.0  # longest wait for three advancing month readings


# --- the server ------------------------------------------------------------


def _free_port() -> int:
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port != LIVE_PORT:
            return port


@dataclass
class Server:
    url: str
    pid: int
    log: Path

    def cpu_seconds(self) -> float:
        """The server's user + system CPU time."""
        with open(f"/proc/{self.pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")

    def wait_idle(self, quiet: int = 3, share: float = 0.15, limit: float = 300):
        """Seconds until the server used under ``share`` of a core for ``quiet``
        seconds in a row, or None after ``limit`` seconds."""
        start = time.monotonic()
        calm = 0
        previous = self.cpu_seconds()
        while time.monotonic() - start < limit:
            time.sleep(1)
            now = self.cpu_seconds()
            calm = calm + 1 if now - previous < share else 0
            previous = now
            if calm >= quiet:
                return time.monotonic() - start
        return None

    def tracebacks(self) -> int:
        return self.log.read_text(encoding="utf-8", errors="replace").count("Traceback")


def _wait_http(url: str, proc: subprocess.Popen, timeout: float) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"no server at {url} after {timeout} s")


@contextlib.contextmanager
def _serving(app: Path, log_path: Path):
    """A server for the Shiny app in ``app``, on a free port, while in use."""
    port = _free_port()
    # The server imports the same packages as these tests.
    roots = [str(Path(m.__file__).resolve().parents[1]) for m in (pypath, pypath_shiny)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        roots + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    cmd = [sys.executable, "-m", "shiny", "run", str(app)]
    cmd += ["--host", "127.0.0.1", "--port", str(port)]
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            url = f"http://127.0.0.1:{port}"
            _wait_http(url, proc, 90)
            yield Server(url, proc.pid, log_path)
        finally:
            proc.terminate()  # by PID, never by name
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


@pytest.fixture
def server(tmp_path):
    with _serving(APP, tmp_path / "server.log") as running:
        yield running


@pytest.fixture
def browser():
    with sync_api.sync_playwright() as pw:
        try:
            chromium = pw.chromium.launch(headless=True)
        except Exception as e:  # no Chromium installed
            pytest.skip(f"Chromium cannot launch: {e}")
        try:
            yield chromium
        finally:
            chromium.close()


# --- page helpers ----------------------------------------------------------


def _new_page(browser, errors):
    page = browser.new_context(viewport={"width": 1400, "height": 1000}).new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    return page


def _text(page, selector) -> str:
    loc = page.locator(selector)
    return loc.inner_text() if loc.count() else ""


def _notes(page) -> list[str]:
    return page.locator(".shiny-notification-content-text").all_inner_texts()


def _clear_notes(page) -> None:
    page.evaluate(
        "() => document.querySelectorAll('.shiny-notification')"
        ".forEach(n => n.remove())"
    )


def _wait_note(page, text, timeout=15) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(text in n for n in _notes(page)):
            return True
        time.sleep(0.2)
    return False


def _click_for_note(page, selector, text, timeout=15) -> bool:
    """Click with no notification showing; True once ``text`` is notified."""
    _clear_notes(page)
    page.click(selector)
    return _wait_note(page, text, timeout)


def _wait_text(page, selector, text, timeout) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if text in _text(page, selector):
            return True
        time.sleep(0.25)
    return False


def _progress_tab(page) -> None:
    page.click("a[data-value='Simulation Progress']")
    time.sleep(0.5)


def _status(page) -> str:
    return _text(page, "#simulation_status")


def _setup(page, url, method="lsoda", years=YEARS) -> None:
    """Central Baltic, balanced; Ecosim: the balanced model, ``years`` years."""
    page.goto(url)
    page.wait_for_function(
        "() => window.Shiny && Shiny.shinyapp && Shiny.shinyapp.isConnected()",
        timeout=60000,
    )
    page.select_option("#example_model", "Central_Baltic")
    page.click("#btn_load_example_model")
    assert _wait_note(page, "opened", 60), _notes(page)
    page.wait_for_selector("#btn_balance", state="visible", timeout=30000)
    page.click("#btn_balance")
    assert _wait_note(page, "Model balanced successfully", 120), _notes(page)
    page.click("a[data-value='Ecosim']")
    page.wait_for_selector("#btn_create_scenario", state="visible")
    radio = page.locator("input[name='scenario_source'][value='model']")
    radio.wait_for(state="attached", timeout=20000)
    radio.check()
    page.fill("#sim_years", years)
    page.select_option("#integration_method", method)
    time.sleep(0.5)


def _create_scenario(page) -> None:
    assert _click_for_note(
        page, "#btn_create_scenario", "Scenario created successfully", 60
    ), _notes(page)
    time.sleep(0.5)


def _start_run(page) -> None:
    """Run, and wait until a worker integrates it."""
    page.click("#btn_run_sim")
    page.wait_for_selector("#btn_cancel_sim", state="visible", timeout=30000)
    assert _wait_text(page, "#simulation_status", "Integrating", 30), _status(page)


def _month(page) -> tuple[tuple[int, int, int] | None, str]:
    """The progress block's ``(month, n_months, percent)`` (or None) and its
    bar's style, read in one evaluate so a re-render cannot split them."""
    text, style = page.evaluate(
        """() => {
            const el = document.querySelector('#sim_month_progress');
            if (!el) return ['', ''];
            const bar = el.querySelector('.progress-bar');
            return [el.innerText, bar ? bar.getAttribute('style') || '' : ''];
        }"""
    )
    match = MONTH.search(text)
    month = None if match is None else tuple(int(g) for g in match.groups())
    return month, style


def _run_accepted(page, since: float, limit: float) -> tuple[float, int]:
    """Click Run until it is accepted; (seconds since ``since``, clicks).

    Only a FINISHING refusal is retried (the stopped run has not reached its
    month boundary yet); fails after ``limit`` seconds from ``since``.
    """
    clicks = 0
    while (remaining := limit - (time.monotonic() - since)) > 0:
        clicks += 1
        # never wait for the note past the deadline, and never count a late
        # acceptance as a timely one
        accepted = _click_for_note(
            page, "#btn_run_sim", ACCEPTED, timeout=min(3.0, remaining)
        )
        elapsed = time.monotonic() - since
        if accepted:
            assert elapsed <= limit, (
                f"run accepted {elapsed:.2f} s after, past the {limit} s limit"
            )
            return elapsed, clicks
        notes = _notes(page)
        assert any(FINISHING in n for n in notes), notes
        time.sleep(0.25)
    raise AssertionError(f"no run accepted within {limit} s ({clicks} clicks)")


def _results_page_text(page) -> str:
    page.click("a.nav-link[data-value='Results']")
    page.click("a[data-value='Simulation Results']")
    time.sleep(1.5)
    text = _text(page, "#sim_summary_status")
    page.click("a.nav-link[data-value='Ecosim']")
    return text


# --- the drives ------------------------------------------------------------


def test_empty_quasi_steady_rate_warns(server, browser):
    errors = []
    page = _new_page(browser, errors)
    _setup(page, server.url, method="dop853")
    _create_scenario(page)
    _progress_tab(page)
    page.click("button.accordion-button:has-text('Advanced: changes the model')")
    page.locator("#solver_quasi_steady").check()
    page.wait_for_selector("#solver_qs_rate", state="visible")
    page.fill("#solver_qs_rate", "")
    time.sleep(1)  # the numeric input's debounce
    assert _click_for_note(
        page, "#btn_run_sim", "Quasi-steady rate must be a number above 0 (per year)."
    ), _notes(page)
    time.sleep(1)
    assert page.locator("#btn_cancel_sim").count() == 0  # nothing started
    assert NOT_RUN in _status(page)
    assert errors == []
    assert server.tracebacks() == 0


def test_cancel_stops_at_a_month_and_a_new_run_starts_at_once(server, browser):
    errors = []
    page = _new_page(browser, errors)
    _setup(page, server.url, years=LONG_YEARS)
    n_months = 12 * int(LONG_YEARS)
    _create_scenario(page)
    _progress_tab(page)

    _start_run(page)
    time.sleep(0.3)  # past the one Starting -> Integrating rebuild
    cancel = page.locator("#btn_cancel_sim").element_handle()
    # Poll (bounded) until three advancing month readings and three distinct
    # elapsed ticks have been seen, rather than sampling at fixed times: the
    # first month may complete late on a slow machine.
    ticks, seen = [], []
    deadline = time.monotonic() + PROGRESS_WAIT
    while time.monotonic() < deadline:
        ticks.append(_text(page, "#sim_elapsed"))
        month, style = _month(page)
        if month is not None and (not seen or month[0] > seen[-1][0][0]):
            seen.append((month, style))
        if len(seen) >= 3 and len(set(ticks)) >= 3:
            break
        time.sleep(0.5)
    assert all(t.startswith("Elapsed:") for t in ticks), ticks
    assert len(set(ticks)) >= 3, ticks  # it ticks while the run computes
    # The months done appear and grow, out of the run's months, and each
    # reading's bar is as wide as its percentage.
    assert len(seen) >= 3, (seen, ticks)
    assert all(total == n_months for (_, total, _), _ in seen), seen
    done = [m for (m, _, _), _ in seen]
    assert done == sorted(done) and done[-1] > done[0], seen
    assert all(pct == round(100 * m / n_months) for (m, _, pct), _ in seen), seen
    assert all(style == f"width: {pct}%" for (_, _, pct), style in seen), seen
    assert cancel.evaluate("e => e.isConnected")  # not rebuilt every second
    assert page.locator("#btn_cancel_sim").is_enabled()

    assert _click_for_note(page, "#btn_run_sim", RUNNING), _notes(page)
    assert "Integrating" in _status(page)

    cancelled_at = time.monotonic()
    assert _click_for_note(page, "#btn_cancel_sim", CANCELLED), _notes(page)
    assert "Simulation was cancelled" in _status(page)
    page.select_option("#integration_method", "RK4")
    time.sleep(0.5)
    # The cancelled run stops at its next month boundary and frees the
    # session's slot: a new run is accepted within seconds, long before the
    # cancelled one would have ended.
    restart, clicks = _run_accepted(page, cancelled_at, RESTART_LIMIT)
    print(
        f"months seen {done}; new run accepted {restart:.2f} s after the "
        f"Cancel click ({clicks} click(s))"
    )
    assert "Simulation failed" not in _status(page)

    # The RK4 run lands and stays; the cancelled LSODA result never landed.
    assert _wait_text(page, "#simulation_status", "completed successfully", 180)
    details = _text(page, "#progress_display")
    assert "Runge-Kutta 4" in details
    time.sleep(3)
    assert _text(page, "#progress_display") == details
    assert _text(page, "#solver_diagnostics") == ""
    assert errors == []
    assert server.tracebacks() == 0


def test_create_scenario_mid_run_retires_it(server, browser):
    errors = []
    page = _new_page(browser, errors)
    _setup(page, server.url, years=LONG_YEARS)
    _create_scenario(page)
    _progress_tab(page)

    _start_run(page)
    time.sleep(3)
    retired_at = time.monotonic()
    _create_scenario(page)
    _progress_tab(page)
    assert NOT_RUN in _status(page)
    assert _text(page, "#progress_display") == ""
    assert _text(page, "#solver_diagnostics") == ""

    # The retired run stops at its next month boundary and frees the
    # session's slot: a new run is accepted within seconds of the retire,
    # long before the run would have ended on its own (then it is cancelled).
    restart, clicks = _run_accepted(page, retired_at, RESTART_LIMIT)
    print(f"new run accepted {restart:.2f} s after the retire ({clicks} click(s))")
    page.wait_for_selector("#btn_cancel_sim", state="visible", timeout=30000)
    assert _click_for_note(page, "#btn_cancel_sim", CANCELLED), _notes(page)
    idle = server.wait_idle(limit=60)
    assert idle is not None and idle < 10, idle
    # Neither the retired run nor the cancelled one landed.
    assert "Simulation was cancelled" in _status(page)
    assert _text(page, "#solver_diagnostics") == ""
    assert "Simulation Details" not in _text(page, "#progress_display")
    assert errors == []
    assert server.tracebacks() == 0


def test_model_load_mid_run_clears_results_and_scenario(server, browser):
    errors = []
    page = _new_page(browser, errors)
    _setup(page, server.url, method="RK4", years=LONG_YEARS)
    _create_scenario(page)
    _progress_tab(page)
    page.click("#btn_run_sim")
    assert _wait_text(page, "#simulation_status", "completed successfully", 180)
    assert f"{LONG_YEARS} years" in _results_page_text(page)

    page.select_option("#integration_method", "lsoda")
    time.sleep(0.5)
    _progress_tab(page)
    _start_run(page)
    time.sleep(2)
    page.click("a.nav-link[data-value='Home']")
    page.select_option("#example_model", "Curonian_Lagoon")
    assert _click_for_note(page, "#btn_load_example_model", MODEL_CHANGED), _notes(page)

    assert NO_RESULTS in _results_page_text(page)
    _progress_tab(page)
    time.sleep(1.5)  # outputs of a hidden tab re-render when shown
    assert NOT_RUN in _status(page)
    page.click("a[data-value='Scenario Setup']")
    time.sleep(1.5)
    assert "No scenario created" in _text(page, "#scenario_status")
    _progress_tab(page)
    assert _click_for_note(page, "#btn_run_sim", "Create a scenario first")

    assert server.wait_idle() is not None, "the retired run never finished"
    assert NO_RESULTS in _results_page_text(page)
    _progress_tab(page)
    time.sleep(1.5)
    assert NOT_RUN in _status(page)
    assert _text(page, "#solver_diagnostics") == ""
    assert errors == []
    assert server.tracebacks() == 0


def test_third_run_queues_and_a_closed_tab_frees_its_place(server, browser):
    errors = []
    tabs = []
    # The first two runs are waited out; the third must not start at all, and
    # is long so that it would show if it did.
    for years in (AWAITED_YEARS, AWAITED_YEARS, LONG_YEARS):
        page = _new_page(browser, errors)
        _setup(page, server.url, years=years)
        _create_scenario(page)
        _progress_tab(page)
        tabs.append(page)
    a, b, c = tabs

    _start_run(a)
    _start_run(b)
    c.click("#btn_run_sim")
    assert _wait_text(c, "#sim_elapsed", QUEUED, 15), _text(c, "#sim_elapsed")
    assert f"Starting LSODA, {LONG_YEARS} years" in _status(c)
    assert "%" not in _status(c)
    assert "Integrating" in _status(a) and "Integrating" in _status(b)

    # Cancelled while queued, the run never started: the slot frees at once.
    assert _click_for_note(c, "#btn_cancel_sim", CANCELLED), _notes(c)
    _clear_notes(c)
    c.click("#btn_run_sim")
    assert _wait_text(c, "#sim_elapsed", QUEUED, 15), _text(c, "#sim_elapsed")
    assert not any(FINISHING in n for n in _notes(c))

    # Closing the tab cancels its queued run: no ownerless run starts later.
    c.context.close()
    for page in (a, b):
        assert _wait_text(page, "#simulation_status", "completed successfully", 300)
    idle = server.wait_idle(quiet=3)
    # A third run, of 500 years, would keep the server busy for far longer.
    assert idle is not None and idle < 10, idle
    assert errors == []
    assert server.tracebacks() == 0

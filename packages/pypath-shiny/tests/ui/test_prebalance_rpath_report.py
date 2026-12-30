"""Headless drive of the Pre-balance page's Rpath diagnostics button.

The button's report (the reference data's note and the verification
script's output) is made on a worker thread and shown when it is ready.
This drive pins what the page shows: the dialog with the script's output,
the first time and again after it was closed.

CI and the smoke workflow leave ``tests/ui`` out. ``shiny-browser-tests.yml``
runs the folder weekly, when it is dispatched, and for a pull request that
changes the folder or that workflow. Run by hand:

    pytest packages/pypath-shiny/tests/ui/test_prebalance_rpath_report.py -v

Needs Playwright with Chromium, as ``test_ecosim_async_runs.py``, whose
server and browser fixtures this file uses, and a source checkout: the
script and its data are not part of an installed app.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from tests.ui.test_ecosim_async_runs import (  # noqa: E402
    _new_page,
    browser,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (slow; needs /proc)
    server,  # noqa: F401  (fixture)
)

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "scripts" / "verify_rpath_reference.py"
DIALOG = ".modal-dialog"


def _dialog_text(page) -> str:
    return page.evaluate(
        "(s) => { const e = document.querySelector(s); return e ? e.innerText : ''; }",
        DIALOG,
    )


def _until(read, timeout=20):
    """True once ``read()`` is truthy."""
    end = time.monotonic() + timeout
    while not (got := read()) and time.monotonic() < end:
        time.sleep(0.2)
    return bool(got)


def _close_dialog(page) -> bool:
    """Close the dialog with Escape. Bootstrap drops a key pressed while the
    dialog is still fading in, so the key is pressed until it has gone."""
    end = time.monotonic() + 15
    while page.query_selector(DIALOG) is not None and time.monotonic() < end:
        page.keyboard.press("Escape")
        time.sleep(0.5)
    return page.query_selector(DIALOG) is None


@pytest.mark.skipif(not SCRIPT.exists(), reason="needs a source checkout")
def test_the_button_shows_the_report_each_time_it_is_clicked(server, browser):  # noqa: F811
    errors: list[str] = []
    page = _new_page(browser, errors)
    page.goto(server.url)
    page.wait_for_function(
        "() => window.Shiny && Shiny.shinyapp && Shiny.shinyapp.isConnected()",
        timeout=60000,
    )
    page.click("a[data-value='Pre-Balance']")
    page.wait_for_selector("#btn_rpath_diag_info", state="visible", timeout=30000)

    for _ in range(2):
        page.click("#btn_rpath_diag_info")
        assert _until(lambda: "Verification passed" in _dialog_text(page)), (
            _dialog_text(page)
        )
        assert "Rpath Diagnostics" in _dialog_text(page)
        assert "Meta note:" in _dialog_text(page)
        assert _close_dialog(page)

    # the same report inline, for a reader without the dialog
    assert "Verification passed" in page.inner_text("#rpath_modal_inline")
    assert errors == []

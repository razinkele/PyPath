"""Headless drive of the Ecospace wizard's Save Draft and Load Draft.

A draft carries the step, the study area and four choices: the grid type
and cell size of step 2, the dispersal rate and gravity of step 6. The
wizard draws one step at a time, and an input exists only once its step has
been shown. Seen in a browser before this drive was written: Save Draft
answered "Could not save draft:" until steps 2 and 6 had both been shown,
and a loaded draft's four choices were lost for every step that was not on
the page (the updates went to inputs that were not there), so the last
step's summary was empty and the model would have been built from the
defaults.

CI and the smoke workflow leave ``tests/ui`` out. ``shiny-browser-tests.yml``
runs the folder weekly, when it is dispatched, and for a pull request that
changes the folder or that workflow. Run by hand:

    pytest packages/pypath-shiny/tests/ui/test_wizard_draft.py -v

Needs Playwright with Chromium, as ``test_ecosim_async_runs.py``, whose
server and browser fixtures this file uses.
"""

from __future__ import annotations

import json
import time

import pytest

pytest.importorskip("playwright.sync_api")

from pypath_shiny.pages.ecospace_wizard import (  # noqa: E402
    serialize_wizard_draft_payload,
)
from tests.ui.test_ecosim_async_runs import (  # noqa: E402
    _click_for_note,
    _new_page,
    _text,
    browser,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (slow; needs /proc)
    server,  # noqa: F401  (fixture)
)

CONTENT = "#wizard_step_content"
DRAFT = "#wizard_draft_json"


def _open_wizard(browser, url):  # noqa: F811
    errors: list[str] = []
    page = _new_page(browser, errors)
    page.goto(url)
    page.wait_for_function(
        "() => window.Shiny && Shiny.shinyapp && Shiny.shinyapp.isConnected()",
        timeout=60000,
    )
    page.click("a.dropdown-toggle:has-text('Advanced')")
    page.click("a[data-value='Ecospace Wizard']")
    page.wait_for_selector("#wizard_save_draft", state="visible", timeout=30000)
    return page, errors


def _until(read, wanted, timeout=15):
    """``read()`` once it equals ``wanted``, else its last value."""
    end = time.monotonic() + timeout
    while (got := read()) != wanted and time.monotonic() < end:
        time.sleep(0.2)
    return got


def _value(page, input_id):
    return page.evaluate(
        "(id) => { const e = document.getElementById(id); return e ? e.value : null; }",
        input_id,
    )


def _grid_type(page):
    return page.evaluate(
        "() => { const e = document.querySelector("
        "'input[name=wizard_grid_type]:checked'); return e ? e.value : null; }"
    )


def _to_step(page, heading, button, clicks):
    for _ in range(clicks):
        page.click(button)
        time.sleep(0.5)
    assert _until(lambda: heading in _text(page, CONTENT), True), _text(page, CONTENT)


def _saved(page) -> dict:
    """Click Save Draft and read the draft it wrote."""
    page.fill(DRAFT, "")
    assert _click_for_note(page, "#wizard_save_draft", "Wizard draft saved.")
    assert _until(lambda: page.input_value(DRAFT) != "", True)
    return json.loads(page.input_value(DRAFT))


def _load(page, **draft):
    page.fill(DRAFT, serialize_wizard_draft_payload(polygon=None, **draft))
    assert _click_for_note(page, "#wizard_load_draft", "Wizard draft loaded.")


LATE = {
    "step": 7,
    "grid_type": "hexagonal",
    "cell_size_km": 12,
    "dispersal_default": 3.5,
    "gravity_strength": 0.7,
}


def test_a_draft_can_be_saved_before_any_step_has_been_shown(server, browser):  # noqa: F811
    page, errors = _open_wizard(browser, server.url)

    draft = _saved(page)

    assert draft["step"] == 1
    assert (draft["grid_type"], draft["cell_size_km"]) == ("regular", 5)
    assert (draft["dispersal_default"], draft["gravity_strength"]) == (10, 0.3)
    assert errors == []


def test_a_loaded_draft_s_choices_reach_the_steps_that_are_not_on_the_page(
    server,  # noqa: F811
    browser,  # noqa: F811
):
    page, errors = _open_wizard(browser, server.url)

    _load(page, **LATE)

    # The last step's summary is drawn, with the draft's rates.
    assert _until(lambda: "Step 7" in _text(page, CONTENT), True)
    assert _until(lambda: "Default rate: 3.5 per year" in _text(page, CONTENT), True), (
        _text(page, CONTENT)
    )
    assert "Gravity: 0.7" in _text(page, CONTENT)

    _to_step(page, "Step 6", "#wizard_back", 1)
    assert _until(lambda: _value(page, "wizard_dispersal_default"), "3.5") == "3.5"
    assert _value(page, "wizard_gravity") == "0.7"

    _to_step(page, "Step 2", "#wizard_back", 4)
    assert _until(lambda: _grid_type(page), "hexagonal") == "hexagonal"
    assert _value(page, "wizard_cell_size") == "12"

    draft = _saved(page)
    assert {key: draft[key] for key in LATE} == {**LATE, "step": 2}
    assert errors == []


def test_a_choice_made_after_a_draft_was_loaded_replaces_the_draft_s(
    server,  # noqa: F811
    browser,  # noqa: F811
):
    page, errors = _open_wizard(browser, server.url)
    _load(page, **{**LATE, "step": 2})
    assert _until(lambda: _value(page, "wizard_cell_size"), "12") == "12"

    page.fill("#wizard_cell_size", "20")
    page.keyboard.press("Tab")
    time.sleep(1)
    _to_step(page, "Step 3", "#wizard_next", 1)
    _to_step(page, "Step 2", "#wizard_back", 1)

    assert _until(lambda: _value(page, "wizard_cell_size"), "20") == "20"
    assert _grid_type(page) == "hexagonal"
    assert _saved(page)["cell_size_km"] == 20
    assert errors == []


def test_a_draft_loaded_while_its_step_is_on_the_page_changes_what_is_shown(
    server,  # noqa: F811
    browser,  # noqa: F811
):
    page, errors = _open_wizard(browser, server.url)
    _to_step(page, "Step 2", "#wizard_next", 1)
    assert _until(lambda: _grid_type(page), "regular") == "regular"

    _load(page, **{**LATE, "step": 2, "cell_size_km": 15})

    assert _until(lambda: _grid_type(page), "hexagonal") == "hexagonal"
    assert _until(lambda: _value(page, "wizard_cell_size"), "15") == "15"
    draft = _saved(page)
    assert (draft["grid_type"], draft["cell_size_km"]) == ("hexagonal", 15)
    assert (draft["dispersal_default"], draft["gravity_strength"]) == (3.5, 0.7)
    assert errors == []


def test_reset_draft_puts_the_choices_back_to_what_the_steps_show_first(
    server,  # noqa: F811
    browser,  # noqa: F811
):
    """The steps keep what was chosen when one comes back to them, so a
    reset has to say that nothing is chosen any more."""
    page, errors = _open_wizard(browser, server.url)
    _load(page, **{**LATE, "step": 2})
    assert _until(lambda: _value(page, "wizard_cell_size"), "12") == "12"
    page.fill("#wizard_cell_size", "20")
    page.keyboard.press("Tab")
    time.sleep(1)

    assert _click_for_note(page, "#wizard_reset_draft", "Wizard draft reset.")
    # step 1's card (the map) lies outside the redrawn content
    assert _until(lambda: "Step 2" not in _text(page, CONTENT), True)

    draft = _saved(page)
    assert (draft["grid_type"], draft["cell_size_km"]) == ("regular", 5)
    assert (draft["dispersal_default"], draft["gravity_strength"]) == (10, 0.3)
    _to_step(page, "Step 2", "#wizard_next", 1)
    assert _until(lambda: _value(page, "wizard_cell_size"), "5") == "5"
    assert _grid_type(page) == "regular"
    assert _saved(page)["cell_size_km"] == 5
    assert errors == []

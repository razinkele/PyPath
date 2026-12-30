"""Headless drives of the Biomass Animation tab.

A time step sends which colour to draw and the tooltip that reads its value;
the cells, with their colours for a whole block of steps, were sent once. The
drives count the messages the browser gets and look at what its map holds.

CI and the smoke workflow leave ``tests/ui`` out. ``shiny-browser-tests.yml``
runs the folder weekly, when it is dispatched, and for a pull request that
changes the folder or that workflow. Run by hand (about three minutes):

    pytest packages/pypath-shiny/tests/ui/test_biomass_animation.py -v

Needs Playwright with Chromium, as the other drives here.
"""

from __future__ import annotations

import io
import json
import time

import pytest

pytest.importorskip("playwright.sync_api")

from PIL import Image  # noqa: E402

from pypath_shiny.services.deckgl_maps import (  # noqa: E402
    BIOMASS_PALETTE,
    FRAME_BUDGET_ENV,
)
from tests.ui.test_ecosim_async_runs import (  # noqa: E402
    _click_for_note,
    _new_page,
    _notes,
    _serving,
    _text,
    _wait_text,
    browser,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (slow; needs /proc)
    server,  # noqa: F401  (fixture)
)
from tests.ui.test_load_models import (  # noqa: E402
    _connect,
    _open_on_ecosim,
    _to_ecospace,
)

MAP = "ecospace_biomass_map"
BOXES = 29  # the example's box grid
CELLS = 1576  # the example's own Ecospace set-up
STEP_BYTES = 1000  # more than a step's message; a map of 29 boxes is far larger
FETCH_DELAY = 1.5  # seconds a fetched block is held back


def _held(page):
    """What the browser's biomass map holds, or None before its first layer."""
    return page.evaluate(
        """(id) => {
            const map = window.__deckgl_instances && window.__deckgl_instances[id];
            if (!map || !map.lastLayers || !map.lastLayers.length) return null;
            const layer = map.lastLayers[0];
            const rows = (layer.data && layer.data.features) || layer.data || [];
            const first = rows.length ? rows[0].properties || rows[0] : {};
            return {
                accessor: layer.getFillColor,
                rows: rows.length,
                steps: (first.c || []).length,
                name: first.name || '',
                tooltip: (map.tooltipConfig || {}).html || '',
            };
        }""",
        MAP,
    )


def _wait_held(page, wanted, timeout=30):
    """Poll until ``wanted(held)``; the last reading either way."""
    end = time.monotonic() + timeout
    held = None
    while time.monotonic() < end:
        held = _held(page)
        if held is not None and wanted(held):
            return held
        time.sleep(0.25)
    return held


class _Messages:
    """The map messages the server sent to the page, by kind, in bytes.

    A large layer is not in its message: the message names a URL the page
    fetches and says how many bytes wait there.
    """

    def __init__(self, page):
        self.sizes: dict[str, list[int]] = {}
        self.fetched = 0
        page.on("websocket", lambda ws: ws.on("framereceived", self._frame))

    def _frame(self, payload):
        text = payload if isinstance(payload, str) else payload.decode("utf-8")
        if MAP not in text:
            return
        try:
            custom = json.loads(text).get("custom", {})
        except ValueError:
            return
        for kind, body in custom.items():
            if isinstance(body, dict) and body.get("id") == MAP:
                self.fetched += "url" in body
                size = body.get("bytes") or len(text.encode("utf-8"))
                self.sizes.setdefault(kind, []).append(size)

    def count(self, kind):
        return len(self.sizes.get(kind, []))


def _settle(page, seconds):
    """Wait while the messages that arrive are still counted.

    ``time.sleep`` would leave them waiting: Playwright hands events over
    only while one of its own calls runs.
    """
    page.wait_for_timeout(seconds * 1000)


def _maps_by_now(page, messages) -> int:
    """Whole maps received, a late one included."""
    _settle(page, 0.5)
    return messages.count("deck_update")


def _shows(step, block=None):
    """Whether a reading of the map is time step ``step``, drawn and labelled."""
    show = step if block is None else step % block

    def shown(held):
        return (
            held["accessor"].endswith(f".c[{show}]")
            and f"(t={step}): {{v.{show}}}" in held["tooltip"]
        )

    return shown


def _show_step(page, step, block=None):
    """Ask for time step ``step``; what the map holds once it shows it."""
    page.evaluate("(step) => Shiny.setInputValue('animation_time', step)", step)
    held = _wait_held(page, _shows(step, block))
    assert held is not None and _shows(step, block)(held), held
    return held


def _last_step(page) -> int:
    return int(
        page.evaluate("() => $('#animation_time').data('ionRangeSlider').options.max")
    )


def _open_the_animation(page):
    page.click("#ecospace_tabs a:has-text('Biomass Animation')")
    page.wait_for_selector(f"#{MAP} canvas", state="attached", timeout=30000)


def _run_on_the_boxes(page, url):
    """The Curonian example on its 29 boxes, run, the animation tab open."""
    _connect(page, url)
    _open_on_ecosim(page, "Curonian_Lagoon")
    assert _click_for_note(
        page, "#btn_create_scenario", "Scenario created successfully", 90
    ), _notes(page)
    _to_ecospace(page)
    page.wait_for_selector("#btn_load_example_grid", state="visible", timeout=30000)
    assert _click_for_note(page, "#btn_load_example_grid", "29 patches", 60), _notes(
        page
    )
    assert _click_for_note(
        page, "#run_spatial_sim", "Running spatial simulation...", 60
    ), _notes(page)
    assert _wait_text(page, "#spatial_run_status", "complete", 400), _text(
        page, "#spatial_run_status"
    )
    _open_the_animation(page)


def _run_on_the_cells(page, url, years="2"):
    """Some years of the example's own 1,576 cells, the animation tab open."""
    _connect(page, url)
    _open_on_ecosim(page, "Curonian_Lagoon")
    page.check("input[name='scenario_source'][value='model']")
    page.fill("#sim_years", years)
    time.sleep(0.5)
    assert _click_for_note(
        page, "#btn_create_scenario", "Scenario created successfully", 90
    ), _notes(page)
    _to_ecospace(page)
    page.wait_for_selector("#btn_load_example_ecospace", state="visible", timeout=30000)
    assert _click_for_note(
        page,
        "#btn_load_example_ecospace",
        "Loaded the Ecospace set-up of the example",
        90,
    ), _notes(page)
    assert _click_for_note(
        page, "#run_spatial_sim", "Running with the Ecospace set-up of the example", 60
    ), _notes(page)
    assert _wait_text(page, "#spatial_run_status", "complete", 500), _text(
        page, "#spatial_run_status"
    )
    _open_the_animation(page)


def test_a_time_step_sends_which_colour_to_draw_not_the_map(server, browser):  # noqa: F811
    errors: list[str] = []
    page = _new_page(browser, errors)
    messages = _Messages(page)
    _run_on_the_boxes(page, server.url)

    first = _wait_held(page, lambda h: h["rows"] >= BOXES and h["steps"] > 12)
    assert first is not None and first["rows"] >= BOXES, first
    # every box came with a colour for each time step of the run, drawn at 0
    assert first["steps"] == _last_step(page) + 1, first
    assert _shows(0)(first), first
    assert first["name"].endswith(" biomass")
    _settle(page, 1.5)  # the run's own pushes, before counting

    maps_before = messages.count("deck_update")
    steps_before = messages.count("deck_partial_update")
    for step in (5, 7, 2):
        held = _show_step(page, step)
        assert held["rows"] == first["rows"] and held["steps"] == first["steps"]
    _settle(page, 1)
    # three steps: three small messages and no map
    assert messages.count("deck_update") == maps_before, messages.sizes
    step_sizes = messages.sizes["deck_partial_update"][steps_before:]
    assert len(step_sizes) == 3 and max(step_sizes) < STEP_BYTES, step_sizes
    whole_map = max(messages.sizes["deck_update"])
    assert whole_map > 100 * max(step_sizes), messages.sizes
    print(f"29 boxes, {first['steps']} steps: {whole_map} bytes; a step {step_sizes}")

    # another group is other data: the map is sent again, at the step shown
    other = page.evaluate(
        """() => {
            const select = document.querySelector('#biomass_view_group');
            const chosen = select.value;
            return [...select.options].map(o => o.value).find(v => v !== chosen);
        }"""
    )
    page.select_option("#biomass_view_group", other)
    changed = _wait_held(page, lambda h: h["name"] != first["name"])
    assert changed is not None and changed["name"] != first["name"], changed
    assert _shows(2)(changed), changed
    assert messages.count("deck_update") == maps_before + 1, messages.sizes

    assert errors == []
    assert server.tracebacks() == 0


@pytest.fixture
def a_year_of_boxes_a_block(monkeypatch):
    """A server started after this sends the 29 boxes twelve steps at a time."""
    monkeypatch.setenv(FRAME_BUDGET_ENV, str(BOXES * 12))


def test_a_step_outside_the_block_brings_its_own_block(
    a_year_of_boxes_a_block,
    server,  # noqa: F811
    browser,  # noqa: F811
):
    errors: list[str] = []
    page = _new_page(browser, errors)
    messages = _Messages(page)
    _run_on_the_boxes(page, server.url)

    first = _wait_held(page, lambda h: h["rows"] >= BOXES and h["steps"] == 12)
    assert first is not None and first["steps"] == 12 and _shows(0)(first), first
    last = _last_step(page)
    assert last >= 24, last
    _settle(page, 1.5)

    maps = messages.count("deck_update")
    # the last step of the first year: still the block the map holds
    assert _show_step(page, 11, block=12)["steps"] == 12
    assert _maps_by_now(page, messages) == maps, messages.sizes
    # the first step of the second year: its block comes, drawn at its start
    assert _show_step(page, 12, block=12)["steps"] == 12
    assert _maps_by_now(page, messages) == maps + 1, messages.sizes
    assert _show_step(page, 13, block=12)["steps"] == 12
    assert _maps_by_now(page, messages) == maps + 1, messages.sizes
    # and back
    assert _show_step(page, 11, block=12)["steps"] == 12
    assert _maps_by_now(page, messages) == maps + 2, messages.sizes
    # the run's last step: its block holds what is left of the run
    assert _show_step(page, last, block=12)["steps"] == last % 12 + 1
    assert _maps_by_now(page, messages) == maps + 3, messages.sizes

    assert errors == []
    assert server.tracebacks() == 0


@pytest.fixture
def a_year_of_cells_a_block(monkeypatch):
    """A server started after this sends 1,576 cells twelve steps at a time."""
    monkeypatch.setenv(FRAME_BUDGET_ENV, str(CELLS * 12))


def test_a_step_right_behind_a_new_block_is_the_one_shown(
    a_year_of_cells_a_block,
    server,  # noqa: F811
    browser,  # noqa: F811
):
    """A block of the 1,576 cells is about a megabyte, and the step that
    follows it is a few hundred bytes sent straight after."""
    errors: list[str] = []
    page = _new_page(browser, errors)
    messages = _Messages(page)
    _run_on_the_cells(page, server.url)

    first = _wait_held(page, lambda h: h["rows"] >= CELLS and h["steps"] == 12, 60)
    assert first is not None and first["steps"] == 12 and _shows(0)(first), first
    assert _last_step(page) == 24
    _settle(page, 2)

    maps = messages.count("deck_update")
    steps = messages.count("deck_partial_update")
    # two inputs, 30 ms apart: the second year's block, then its second step
    page.evaluate(
        """() => {
            Shiny.setInputValue('animation_time', 12);
            setTimeout(() => Shiny.setInputValue('animation_time', 13), 30);
        }"""
    )
    held = _wait_held(page, _shows(13, block=12), 60)
    assert held is not None and _shows(13, block=12)(held), held
    assert held["rows"] == first["rows"] and held["steps"] == 12
    _settle(page, 2)  # nothing that comes later may undo it
    assert _shows(13, block=12)(_held(page))
    assert messages.count("deck_update") == maps + 1, messages.sizes
    assert messages.count("deck_partial_update") == steps + 1, messages.sizes
    block_bytes = messages.sizes["deck_update"][-1]
    assert block_bytes > 1000 * messages.sizes["deck_partial_update"][-1]
    print(
        f"{CELLS} cells, 12 steps: {block_bytes} bytes, "
        f"{'fetched over HTTP' if messages.fetched else 'in its message'}"
    )

    assert errors == []
    assert server.tracebacks() == 0


def test_a_step_right_behind_a_fetched_block_is_the_one_shown(server, browser):  # noqa: F811
    """Four years of the 1,576 cells are one block of more than two megabytes,
    which the page fetches by its URL while later messages already arrive.
    The fetch is held back here, as a slow line would hold it."""
    errors: list[str] = []
    page = _new_page(browser, errors)
    messages = _Messages(page)
    fetches: list[str] = []

    def _held_back(route):
        fetches.append(route.request.url)
        time.sleep(FETCH_DELAY)
        route.continue_()

    page.route(f"**/*{MAP}_payload*", _held_back)
    _run_on_the_cells(page, server.url, years="4")

    first = _wait_held(page, lambda h: h["rows"] >= CELLS and h["steps"] == 49, 60)
    assert first is not None and first["steps"] == 49 and _shows(0)(first), first
    assert messages.fetched >= 1, messages.sizes
    _settle(page, 2)

    maps = messages.count("deck_update")
    fetched = messages.fetched
    # another group is another block to fetch; 30 ms later, another step
    page.evaluate(
        """() => {
            const select = document.querySelector('#biomass_view_group');
            const other = [...select.options].map(o => o.value)
                .find(v => v !== select.value);
            Shiny.setInputValue('biomass_view_group', other);
            setTimeout(() => Shiny.setInputValue('animation_time', 7), 30);
        }"""
    )
    held = _wait_held(page, lambda h: h["name"] != first["name"] and _shows(7)(h), 60)
    assert held is not None and held["name"] != first["name"], held
    assert _shows(7)(held), held
    _settle(page, 3)  # nothing that comes later may undo it
    assert _shows(7)(_held(page))
    assert messages.count("deck_update") == maps + 1, messages.sizes
    assert messages.fetched == fetched + 1, messages.sizes
    assert len(fetches) == messages.fetched, fetches  # each one was held back
    print(f"{CELLS} cells, 49 steps: {messages.sizes['deck_update'][-1]} bytes")

    assert errors == []
    assert server.tracebacks() == 0


# --- what is drawn -----------------------------------------------------------

# Two cells side by side, drawn with the page's own builders. Cell 0 goes from
# the palette's low end to its high end and cell 1 the other way.
FRAMES_APP = """
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
from shapely.geometry import box
from shiny import App, reactive, ui
from shiny_deckgl import MapWidget, head_includes

from pypath_shiny.services import deckgl_maps as d

GRID = SimpleNamespace(
    n_patches=2,
    geometry=gpd.GeoDataFrame(
        geometry=[box(20.0, 55.0, 20.5, 55.3), box(20.5, 55.0, 21.0, 55.3)],
        crs="EPSG:4326",
    ),
    patch_centroids=np.array([[20.25, 55.15], [20.75, 55.15]]),
    patch_areas=np.array([1.0, 1.0]),
)
VALUES = np.array([[0.0, 1.0], [1.0, 0.0]])  # [time step, cell]
MAP = MapWidget(
    "m",
    view_state={"longitude": 20.5, "latitude": 55.15, "zoom": 8},
    tooltip=d.MAP_TOOLTIP,
)
app_ui = ui.page_fluid(head_includes(), MAP.ui(height="500px"))


def server(input, output, session):
    @reactive.effect
    async def _cells_once():
        await MAP.update(
            session,
            d.patch_frame_layers(
                "cells",
                GRID,
                VALUES,
                palette=d.BIOMASS_PALETTE,
                vmin=0.0,
                vmax=1.0,
                value_name="Cod biomass",
            ),
        )
        await MAP.update_tooltip(session, d.frame_tooltip(0, 0))

    @reactive.effect
    @reactive.event(input.step)
    async def _another_step():
        step = int(input.step())
        await MAP.partial_update(session, [d.frame_patch("cells", GRID, step)])
        await MAP.update_tooltip(session, d.frame_tooltip(step, step))


app = App(app_ui, server)
"""
CELL_MIDDLES = ([20.25, 55.15], [20.75, 55.15])
LOW, HIGH = BIOMASS_PALETTE[0][:3], BIOMASS_PALETTE[-1][:3]


@pytest.fixture
def frames_server(tmp_path):
    app = tmp_path / "frames_app.py"
    app.write_text(FRAMES_APP, encoding="utf-8")
    with _serving(app, tmp_path / "server.log") as running:
        yield running


def _on_page(page, cell):
    """Where the middle of a cell is on the page, in pixels."""
    return page.evaluate(
        """(middle) => {
            const map = window.__deckgl_instances.m.map;
            const box = map.getContainer().getBoundingClientRect();
            const at = map.project(middle);
            return [box.left + at.x, box.top + at.y];
        }""",
        CELL_MIDDLES[cell],
    )


def _colour_at(page, x, y):
    shot = page.screenshot(clip={"x": x, "y": y, "width": 1, "height": 1})
    return Image.open(io.BytesIO(shot)).convert("RGB").getpixel((0, 0))


def _gap(pixel, colour):
    return sum((p - c) ** 2 for p, c in zip(pixel, colour))


def _wait_drawn(page, cell, want, other, timeout=20):
    """Whether the cell turns nearer to ``want`` than to ``other``; its colour.

    The cells are a little transparent over a basemap that may or may not
    have loaded, so the colour on screen is near the palette's, not equal.
    """
    end = time.monotonic() + timeout
    pixel = None
    while time.monotonic() < end:
        pixel = _colour_at(page, *_on_page(page, cell))
        if _gap(pixel, want) < _gap(pixel, other) / 4:
            return True, pixel
        time.sleep(0.25)
    return False, pixel


def _tooltip_over(page, cell):
    x, y = _on_page(page, cell)
    page.mouse.move(x, y - 60)  # off the cell and on again, for a fresh reading
    page.mouse.move(x, y, steps=4)
    tip = page.locator("#m__tooltip")
    tip.wait_for(state="visible", timeout=10000)
    return " ".join(tip.inner_text().split())


def test_the_step_shown_is_what_is_drawn_and_what_the_tooltip_says(
    frames_server,
    browser,  # noqa: F811
):
    errors: list[str] = []
    page = _new_page(browser, errors)
    page.goto(frames_server.url)
    page.wait_for_function(
        "() => window.__deckgl_instances && window.__deckgl_instances.m"
        " && (window.__deckgl_instances.m.lastLayers || []).length === 1",
        timeout=60000,
    )
    # [time step][cell]: the colour drawn and the value in the tooltip
    expected = {0: ((LOW, "0"), (HIGH, "1")), 1: ((HIGH, "1"), (LOW, "0"))}
    for asked in (None, 1, 0):  # as first drawn, a step on, and back
        step = asked or 0
        if asked is not None:
            page.evaluate("(step) => Shiny.setInputValue('step', step)", asked)
        for cell in (0, 1):
            want, other = expected[step][cell][0], expected[step][1 - cell][0]
            drawn, pixel = _wait_drawn(page, cell, want, other)
            assert drawn, (step, cell, pixel, want)
        for cell in (0, 1):
            assert _tooltip_over(page, cell) == (
                f"Patch {cell} Cod biomass (t={step}): {expected[step][cell][1]}"
            )
    assert errors == []
    assert frames_server.tracebacks() == 0

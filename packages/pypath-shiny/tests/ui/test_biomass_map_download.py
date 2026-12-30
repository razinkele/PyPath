"""Headless drive of "Download this map" on the Biomass Animation tab.

The button gives an HTML file with the map of the group and time step shown.
The drive opens the file by itself, with no app behind it, and compares what
it draws and says with what the app's map held when the file was asked for.

CI and the smoke workflow leave ``tests/ui`` out. ``shiny-browser-tests.yml``
runs the folder weekly, when it is dispatched, and for a pull request that
changes the folder or that workflow. Run by hand (about a minute):

    pytest packages/pypath-shiny/tests/ui/test_biomass_map_download.py -v

Needs Playwright with Chromium, as the other drives here, and the web: the
file fetches the map library and the basemap when it opens.
"""

from __future__ import annotations

import io
import time
from urllib.parse import urljoin

import pytest

pytest.importorskip("playwright.sync_api")

from PIL import Image  # noqa: E402
from shapely.geometry import shape  # noqa: E402

from pypath_shiny.services.deckgl_maps import map_file_name  # noqa: E402
from tests.ui.test_biomass_animation import (  # noqa: E402
    MAP,
    _last_step,
    _open_the_animation,
    _run_on_the_boxes,
    _settle,
    _show_step,
)
from tests.ui.test_ecosim_async_runs import (  # noqa: E402
    _new_page,
    _text,
    _wait_text,
    browser,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (slow; needs /proc)
    server,  # noqa: F401  (fixture)
)
from tests.ui.test_load_models import _connect, _to_ecospace  # noqa: E402

FILE_MAP = "pypath_map"  # the map's id in a downloaded file
BUTTON = "#download_biomass_map"
# A group of the example whose biomass moves from one time step to the next on
# the 29 boxes. The first group in the list stays where it was, to the three
# digits a map shows, so a file of the wrong time step would look right.
GROUP = "chironomids"


def _on_the_map(page) -> dict:
    """What the app's biomass map shows: its name, range and, per patch, a
    point inside it with the colour and the value of the time step shown.

    A patch is ``telling`` when its value at that step reads differently from
    its value one step earlier and one step later.
    """
    held = page.evaluate(
        """(id) => {
            const inst = window.__deckgl_instances[id];
            const layer = inst.lastLayers[0];
            const show = Number(/\\.c\\[(\\d+)\\]$/.exec(layer.getFillColor)[1]);
            const legend = inst.map.getContainer().parentElement
                .querySelector('.deck-legend-label');
            const differs = (v, other) => other === undefined || other !== v[show];
            return {
                name: layer.data.features[0].properties.name,
                range: legend ? legend.textContent : '',
                cells: layer.data.features.map((f) => ({
                    patch: f.properties.patch_id,
                    geometry: f.geometry,
                    colour: f.properties.c[show].slice(0, 3),
                    value: f.properties.v[show],
                    telling: differs(f.properties.v, f.properties.v[show - 1])
                        && differs(f.properties.v, f.properties.v[show + 1]),
                })),
            };
        }""",
        MAP,
    )
    patches = {}
    for cell in held.pop("cells"):
        if cell["patch"] not in patches:  # a patch of several parts: its first
            inside = shape(cell.pop("geometry")).representative_point()
            patches[cell["patch"]] = {**cell, "at": [inside.x, inside.y]}
    held["patches"] = patches
    return held


def _show_group(page, name):
    """Choose a group by its name; wait until the map holds its cells."""
    page.select_option("#biomass_view_group", label=name)
    page.wait_for_function(
        """([id, name]) => {
            const inst = window.__deckgl_instances && window.__deckgl_instances[id];
            const layer = inst && inst.lastLayers && inst.lastLayers[0];
            return !!layer && layer.data.features[0].properties.name === name;
        }""",
        arg=[MAP, f"{name} biomass"],
        timeout=30000,
    )


def _download(page, folder):
    """Click the button; the file's suggested name and where it was saved."""
    with page.expect_download(timeout=60000) as waiting:
        page.click(BUTTON)
    download = waiting.value
    path = folder / download.suggested_filename
    download.save_as(path)
    return download.suggested_filename, path


def _open_file(browser, path, errors):  # noqa: F811
    """The downloaded file in a page of its own, its map drawn."""
    page = _new_page(browser, errors)
    page.goto(path.as_uri())
    page.wait_for_function(
        """(id) => {
            const inst = window.__deckgl_instances && window.__deckgl_instances[id];
            return !!inst && !!inst.map && inst.map.loaded();
        }""",
        arg=FILE_MAP,
        timeout=60000,
    )
    return page


def _point_on_page(page, lng_lat):
    return page.evaluate(
        """([id, at]) => {
            const map = window.__deckgl_instances[id].map;
            const box = map.getContainer().getBoundingClientRect();
            const p = map.project(at);
            return [box.left + p.x, box.top + p.y];
        }""",
        [FILE_MAP, lng_lat],
    )


def _gap(pixel, colour):
    return sum((p - c) ** 2 for p, c in zip(pixel, colour))


def _wait_drawn(page, lng_lat, colour, timeout=20):
    """Whether the pixel at a point comes near a colour; the pixel.

    The cells are a little transparent over the basemap, so the colour on
    screen is near the cell's own, not equal to it.
    """
    end = time.monotonic() + timeout
    pixel = None
    while time.monotonic() < end:
        x, y = _point_on_page(page, lng_lat)
        shot = page.screenshot(clip={"x": x, "y": y, "width": 1, "height": 1})
        pixel = Image.open(io.BytesIO(shot)).convert("RGB").getpixel((0, 0))
        if _gap(pixel, colour) <= 3 * 45**2:
            return True, pixel
        time.sleep(0.25)
    return False, pixel


def _tooltip_at(page, lng_lat) -> str:
    x, y = _point_on_page(page, lng_lat)
    page.mouse.move(x + 40, y + 40)  # off the point and on again
    page.mouse.move(x, y, steps=4)
    tip = page.locator(f"#{FILE_MAP}__tooltip")
    tip.wait_for(state="visible", timeout=10000)
    return " ".join(tip.inner_text().split())


def _key(page) -> str:
    """The text of the file's colour key, if the key is what is seen there."""
    return page.evaluate(
        """() => {
            const key = document.getElementById('pypath-map-key');
            if (!key) return 'no key';
            const box = key.getBoundingClientRect();
            const top = document.elementFromPoint(
                box.left + box.width / 2, box.top + box.height / 2);
            if (!key.contains(top)) return 'the key is covered';
            return key.innerText.split(/\\s+/).filter(Boolean).join(' ');
        }"""
    )


def _the_file_shows(browser, path, shown, step, last, errors):  # noqa: F811
    """A downloaded file draws and says what the app's map held."""
    page = _open_file(browser, path, errors)
    low, high = shown["range"].split(" – ")
    assert _key(page) == f"{shown['name']} Time step {step} of {last} {low} {high}"
    # patches that would read differently in a file of a neighbouring step
    by_value = sorted(
        (p for p in shown["patches"].values() if p["telling"]),
        key=lambda p: float(p["value"]),
    )
    assert len(by_value) >= 3, f"time step {step} tells too few patches apart"
    for patch in (by_value[0], by_value[len(by_value) // 2], by_value[-1]):
        drawn, pixel = _wait_drawn(page, patch["at"], patch["colour"])
        assert drawn, (patch["patch"], pixel, patch["colour"])
        assert _tooltip_at(page, patch["at"]) == (
            f"Patch {patch['patch']} {shown['name']}: {patch['value']}"
        )
    # the smallest and the largest value are told apart by their colour
    pale, dark = by_value[0], by_value[-1]
    _, pixel = _wait_drawn(page, dark["at"], dark["colour"])
    assert _gap(pixel, dark["colour"]) < _gap(pixel, pale["colour"])
    page.context.close()


def test_the_downloaded_map_shows_the_group_and_time_step_on_screen(
    server,  # noqa: F811
    browser,  # noqa: F811
    tmp_path,
):
    errors: list[str] = []
    page = _new_page(browser, errors)

    # before a run there is no map, so no button that would give one
    _connect(page, server.url)
    _to_ecospace(page)
    _open_the_animation(page)
    assert _wait_text(page, "#biomass_animation_ui", "Run a spatial simulation", 30), (
        _text(page, "#biomass_animation_ui")
    )
    _settle(page, 1)
    assert page.locator(BUTTON).count() == 0

    _run_on_the_boxes(page, server.url)
    last = _last_step(page)
    page.wait_for_selector(BUTTON, state="visible", timeout=30000)
    _show_group(page, GROUP)

    files = {}
    for step in (7, last):
        _show_step(page, step)
        shown = _on_the_map(page)
        assert shown["name"] == f"{GROUP} biomass"
        name, path = _download(page, tmp_path)
        assert name == map_file_name(shown["name"], step)
        files[step] = path.read_text(encoding="utf-8")
        _the_file_shows(browser, path, shown, step, last, errors)
    assert files[7] != files[last]

    # Another grid leaves the run without a map. A link kept from before
    # still answers, with a page that says so.
    link = urljoin(page.url, page.get_attribute(BUTTON, "href"))
    page.click("#create_grid")
    page.wait_for_selector(BUTTON, state="detached", timeout=30000)
    answer = page.request.get(link)
    assert answer.status == 200
    assert "biomass_map.html" in answer.headers["content-disposition"]
    assert "There was no spatial run to draw" in answer.text()

    assert errors == []
    assert server.tracebacks() == 0

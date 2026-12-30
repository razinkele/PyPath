"""Headless drive of the food web's interactive network.

A click on a group lists what it eats and what eats it in the card under the
network; a click on another group shows that one; the group stays marked when
the network is redrawn; a click beside the groups clears the card.

CI and the smoke workflow leave ``tests/ui`` out. ``shiny-browser-tests.yml``
runs the folder weekly, when it is dispatched, and for a pull request that
changes the folder or that workflow. Run by hand (about half a minute):

    pytest packages/pypath-shiny/tests/ui/test_foodweb_click.py -v

Needs Playwright with Chromium and the app's ``network`` extra (pyvis).
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("playwright.sync_api")

from pypath.core.ecopath import rpath  # noqa: E402
from pypath.examples import load_example_model  # noqa: E402

from pypath_shiny.services import network_viz  # noqa: E402
from tests.ui.test_ecosim_async_runs import (  # noqa: E402
    _clear_notes,
    _new_page,
    _notes,
    _text,
    _wait_note,
    _wait_text,
    browser,  # noqa: F401  (fixture)
    pytestmark,  # noqa: F401  (slow; needs /proc)
    server,  # noqa: F401  (fixture)
)

NET = "foodweb_network"
HINT = "Click a group to see what it eats and what eats it."


def _open_the_network(page, url):
    """Central Baltic, balanced, on the Results page's network tab."""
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
    page.click("a[data-value='Results']")
    page.click("a.nav-link:has-text('Food Web')")
    page.click("#foodweb_view a[data-value='network']")
    _wait_network(page)


# The groups of a network whose own middle is theirs: no other node lies over
# it. The network finds a node by where it last drew it, so there are none
# until it has drawn its nodes.
CLICKABLE = """(ref) => ref.nodes.getIds().filter((name) => {
    const net = ref.network;
    const at = net.canvasToDOM(net.getPositions([name])[name]);
    return net.getNodeAt(at) === name;
})"""

DRAWN = (
    """([id, fresh]) => {
    const ref = window.pyvisNetworks && window.pyvisNetworks[id];
    return !!ref && !(fresh && ref.seenByTheTest) && (%s)(ref).length > 0;
}"""
    % CLICKABLE
)


def _wait_network(page, fresh=False):
    """Until the network has drawn its groups; with ``fresh``, a network made
    after the mark.

    A network has its nodes before it has drawn them. It draws them when its
    layout has settled, about a tenth of a second later, and around that
    moment the page is busy for almost a second with the charts of the
    Results page; which of the two comes first is a matter of some twenty
    milliseconds. A pause counted from the moment the nodes are there can
    therefore be over before anything is drawn: measured, half a second was
    over a third of a second before the first drawing. This drive once asked
    after such a pause which groups it could click, and got none.
    """
    page.wait_for_function(DRAWN, arg=[NET, fresh], timeout=60000)


def _clickable_groups(page) -> list[str]:
    """Groups whose own middle is theirs: no other node lies over it."""
    return page.evaluate("(id) => (%s)(window.pyvisNetworks[id])" % CLICKABLE, NET)


def _canvas(page):
    """The element the network is drawn on."""
    return page.evaluate_handle(
        "(id) => window.pyvisNetworks[id].canvasDiv.querySelector('canvas')", NET
    ).as_element()


def _on_the_canvas(page, name):
    """Where the middle of a group's node is, in pixels from the corner of
    the network's canvas."""
    return page.evaluate(
        """([id, name]) => {
            const net = window.pyvisNetworks[id].network;
            const at = net.canvasToDOM(net.getPositions([name])[name]);
            return [at.x, at.y];
        }""",
        [NET, name],
    )


def _beside_the_groups(page):
    """A point of the canvas with no node and no link under it, in pixels
    from the canvas's corner."""
    return page.evaluate(
        """(id) => {
            const ref = window.pyvisNetworks[id];
            const box = ref.canvasDiv.querySelector('canvas').getBoundingClientRect();
            for (const fx of [0.02, 0.98, 0.5]) {
                for (const fy of [0.03, 0.97]) {
                    const at = {x: fx * box.width, y: fy * box.height};
                    const free = ref.network.getNodeAt(at) === undefined
                        && ref.network.getEdgeAt(at) === undefined;
                    if (free) return [at.x, at.y];
                }
            }
            return null;
        }""",
        NET,
    )


def _click_the_network(page, at):
    """A click at a point of the network's canvas, given from its corner.

    The click is Playwright's own click on the canvas. It brings the canvas
    into view in one jump, takes the point from where the canvas then is,
    and clicks only when the canvas is what lies on top there. Measured with
    the page put back to its top before each click, so that it had to be
    scrolled first: each click landed on the middle of its group. A click by
    page coordinates failed this drive twice:

    The page scrolls smoothly (Bootstrap's ``scroll-behavior``). A place on
    the page read while it scrolls is not where the group is when the click
    lands, so the click hit the group or the empty canvas beside it by how
    long the step in between took.

    The page's notes ("... opened", "Model balanced successfully!") stack up
    over the lower right of the network for some seconds after the model is
    balanced. They are taken away first; the click would wait for them.
    """
    _clear_notes(page)
    _canvas(page).click(position={"x": at[0], "y": at[1]}, timeout=15000)


def _selected(page) -> list[str]:
    return page.evaluate(
        "(id) => window.pyvisNetworks[id].network.getSelectedNodes()", NET
    )


def _card(page) -> str:
    return " ".join(_text(page, "#foodweb_links").split())


def _expected_card(name) -> str:
    """The card's text for a group of the example, by the page's own helper."""
    model = rpath(load_example_model("Central_Baltic"))
    links = network_viz.group_links(model.Group, model.type, model.DC, name)
    assert links is not None and (links["prey"] or links["predators"]), name

    def side(pairs, empty):
        if not pairs:
            return empty
        return " ".join(f"{other}: {share:.1%}" for other, share in pairs)

    return (
        f"{name} Eats (share of its diet) "
        f"{side(links['prey'], f'{name} eats nothing in this model.')} "
        "Eaten by (share of that group's diet) "
        f"{side(links['predators'], f'Nothing in this model eats {name}.')}"
    )


def test_a_click_on_a_group_lists_its_diet_and_its_predators(server, browser):  # noqa: F811
    errors: list[str] = []
    page = _new_page(browser, errors)
    _open_the_network(page, server.url)
    assert _card(page) == HINT

    groups = _clickable_groups(page)
    assert len(groups) >= 2, groups
    first, second = groups[0], groups[-1]

    _click_the_network(page, _on_the_canvas(page, first))
    assert _wait_text(page, "#foodweb_links h6", first, 15), _card(page)
    assert _card(page) == " ".join(_expected_card(first).split())
    assert _selected(page) == [first]

    # from one group straight to another: the card follows
    _click_the_network(page, _on_the_canvas(page, second))
    assert _wait_text(page, "#foodweb_links h6", second, 15), _card(page)
    assert _card(page) == " ".join(_expected_card(second).split())

    # a redrawn network has the group marked again, and the card stays
    page.evaluate("(id) => { window.pyvisNetworks[id].seenByTheTest = true; }", NET)
    page.evaluate("() => Shiny.setInputValue('foodweb_min_flow', 0.2)")
    _wait_network(page, fresh=True)
    end = time.monotonic() + 15
    while time.monotonic() < end and _selected(page) != [second]:
        time.sleep(0.25)
    assert _selected(page) == [second]
    assert _card(page) == " ".join(_expected_card(second).split())

    # a click beside the groups: nothing is marked, the card says how to use it
    beside = _beside_the_groups(page)
    assert beside is not None
    _click_the_network(page, beside)
    assert _wait_text(page, "#foodweb_links", HINT, 15), _card(page)
    assert _selected(page) == []

    assert errors == []
    assert server.tracebacks() == 0

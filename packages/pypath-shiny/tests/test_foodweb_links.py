"""What a group eats and what eats it: the card under the food-web network."""

import html
import json
import re

import numpy as np
import pytest

from pypath_shiny.pages import results as results_page
from pypath_shiny.services import network_viz

GROUPS = ["Cod", "Sprat", "Zooplankton", "Phytoplankton", "Detritus", "Trawl"]
TYPES = [0, 0, 0, 1, 2, 3]
# Rpath's DC: a row per group, then the import row; a column per living group.
#            Cod   Sprat  Zoo   Phyto
DIET = np.array(
    [
        [0.10, 0.00, 0.00, 0.0],  # Cod (cannibal)
        [0.60, 0.00, 0.00, 0.0],  # Sprat
        [0.00, 0.90, 0.00, 0.0],  # Zooplankton
        [0.00, 0.10, 0.75, 0.0],  # Phytoplankton
        [0.05, 0.00, 0.25, 0.0],  # Detritus
        [0.00, 0.00, 0.00, 0.0],  # Trawl
        [0.25, 0.00, 0.00, 0.0],  # Import
    ]
)


def test_a_consumer_has_its_diet_largest_share_first_and_its_predators():
    links = network_viz.group_links(GROUPS, TYPES, DIET, "Sprat")
    assert links["group"] == "Sprat"
    assert links["prey"] == [("Zooplankton", 0.90), ("Phytoplankton", 0.10)]
    # 60 % of what Cod eats is Sprat
    assert links["predators"] == [("Cod", 0.60)]


def test_import_and_cannibalism_are_part_of_a_diet():
    links = network_viz.group_links(GROUPS, TYPES, DIET, "Cod")
    assert links["prey"] == [
        ("Sprat", 0.60),
        ("Import", 0.25),
        ("Cod", 0.10),
        ("Detritus", 0.05),
    ]
    assert links["predators"] == [("Cod", 0.10)]


def test_a_producer_and_detritus_eat_nothing_and_are_eaten():
    producer = network_viz.group_links(GROUPS, TYPES, DIET, "Phytoplankton")
    assert producer["prey"] == []
    assert producer["predators"] == [("Zooplankton", 0.75), ("Sprat", 0.10)]
    detritus = network_viz.group_links(GROUPS, TYPES, DIET, "Detritus")
    assert detritus["prey"] == []
    assert detritus["predators"] == [("Zooplankton", 0.25), ("Cod", 0.05)]


def test_the_order_of_the_groups_does_not_matter():
    order = [5, 3, 0, 4, 2, 1]  # fleet first, living groups apart
    groups = [GROUPS[i] for i in order]
    types = [TYPES[i] for i in order]
    living = [i for i in order if TYPES[i] < 2]  # the columns, in the new order
    diet = np.vstack([DIET[order][:, living], DIET[-1:, living]])
    for name in GROUPS[:5]:
        moved = network_viz.group_links(groups, types, diet, name)
        assert moved == network_viz.group_links(GROUPS, TYPES, DIET, name)


def test_a_name_that_is_no_group_of_the_web_gives_nothing():
    assert network_viz.group_links(GROUPS, TYPES, DIET, "Herring") is None
    assert network_viz.group_links(GROUPS, TYPES, DIET, "Trawl") is None  # a fleet
    assert network_viz.group_links([], [], [], "Cod") is None


def test_the_card_says_what_was_clicked_and_lists_both_sides():
    links = network_viz.group_links(GROUPS, TYPES, DIET, "Sprat")
    text = str(network_viz.links_card(links))
    assert "Sprat" in text
    assert "Zooplankton" in text and "90.0%" in text
    assert "Cod" in text and "60.0%" in text


def test_the_card_says_so_when_a_side_is_empty():
    links = network_viz.group_links(GROUPS, TYPES, DIET, "Phytoplankton")
    text = str(network_viz.links_card(links))
    assert "eats nothing in this model" in text


def test_a_group_name_is_shown_as_text_not_as_markup():
    groups = ["<b>Cod</b>", *GROUPS[1:]]
    links = network_viz.group_links(groups, TYPES, DIET, "<b>Cod</b>")
    text = str(network_viz.links_card(links))
    assert "<b>Cod</b>" not in text and "&lt;b&gt;Cod&lt;/b&gt;" in text


def test_with_nothing_clicked_the_card_is_a_hint():
    assert "Click a group" in str(network_viz.links_card(None))


# --- the click that reaches the server ---------------------------------------


def test_a_click_names_its_group():
    event = {"nodeId": "Cod", "nodeIds": ["Cod"], "connectedNodes": ["Sprat"]}
    assert network_viz.clicked_group(event) == "Cod"


@pytest.mark.parametrize("event", [None, {}, {"nodeId": None}, "Cod", ["Cod"]])
def test_an_event_that_names_no_node_names_no_group(event):
    assert network_viz.clicked_group(event) is None


def _network_config(page_html: str) -> dict:
    (tag,) = re.findall(r'<div [^>]*id="foodweb_network"[^>]*>', page_html)
    (config,) = re.findall(r'data-pyvis-config="([^"]*)"', tag)
    return json.loads(html.unescape(config))


def test_the_network_tab_has_a_card_for_the_group_clicked(monkeypatch):
    pytest.importorskip("pyvis.shiny")
    monkeypatch.setattr(network_viz, "HAS_PYVIS_SHINY", True)
    page_html = str(results_page.results_ui())
    assert 'id="foodweb_links"' in page_html
    # the card comes after the network, on the network's tab
    assert page_html.index('id="foodweb_network"') < page_html.index(
        'id="foodweb_links"'
    )


def test_the_network_tells_the_server_only_what_the_server_reads(monkeypatch):
    # Left to itself the output sends every hover, drag and zoom step.
    pytest.importorskip("pyvis.shiny")
    monkeypatch.setattr(network_viz, "HAS_PYVIS_SHINY", True)
    config = _network_config(str(results_page.results_ui()))
    assert config["events"] == ["selectNode", "deselectNode"]


def test_without_the_network_there_is_no_card(monkeypatch):
    monkeypatch.setattr(network_viz, "HAS_PYVIS_SHINY", False)
    assert "foodweb_links" not in str(results_page.results_ui())

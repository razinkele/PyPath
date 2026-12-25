"""The Ecospace wizard's downloads and lookups run off the event loop.

Measured in a browser before the change, with stand-ins of 6 s per
download and 1.5 s per species lookup: the two EMODnet downloads of step 3
kept another session waiting 14.4 s for its page, with neither the
progress line nor "Cancel Download" on the page meanwhile, and choosing
"Auto-suggest" for five groups kept it waiting 9.9 s.

Here: what the worker threads run (``services.wizard_jobs``), what decides
whether a finished job may still land, and that the page calls none of the
blocking functions on the loop.
"""

import ast
import threading
from pathlib import Path

import numpy as np
import pytest
from pypath.io import biodata, marine_data
from pypath.spatial.ecospace_params import EcospaceGrid

import pypath_shiny.pages as pages_pkg
from pypath_shiny.services.wizard_jobs import (
    AreaData,
    StageBoard,
    area_data_is_current,
    download_area_data,
    suggest_group_preferences,
    suggestion_for,
    suggestion_key,
)

PAGE = Path(pages_pkg.__file__).parent / "ecospace_wizard.py"

POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[20.0, 55.5], [20.5, 55.5], [20.5, 55.9], [20.0, 55.9], [20.0, 55.5]]
    ],
}


@pytest.fixture
def grid():
    return EcospaceGrid.from_regular_grid(bounds=(20.0, 55.5, 20.5, 55.9), nx=4, ny=2)


@pytest.fixture
def emodnet(monkeypatch):
    """EMODnet without the network: sediment in the west, deep-sea bed in the east."""
    asked = []

    def habitats(self, bbox, *args, **kwargs):
        import geopandas as gpd
        from shapely.geometry import box

        asked.append(("habitats", tuple(bbox), threading.current_thread().name))
        minx, miny, maxx, maxy = bbox
        middle = (minx + maxx) / 2
        return gpd.GeoDataFrame(
            {"EUNIScomb": ["A5.25", "A6.1"]},
            geometry=[box(minx, miny, middle, maxy), box(middle, miny, maxx, maxy)],
            crs="EPSG:4326",
        )

    def depth(self, bbox, *args, **kwargs):
        asked.append(("depth", tuple(bbox), threading.current_thread().name))
        minx, miny, maxx, maxy = bbox
        raster = np.tile(np.linspace(20.0, 300.0, 10), (10, 1))
        return raster, (minx, (maxx - minx) / 10, 0.0, maxy, 0.0, -(maxy - miny) / 10)

    monkeypatch.setattr(marine_data.EMODnetHabitatsClient, "fetch_euseamap", habitats)
    monkeypatch.setattr(marine_data.EMODnetBathymetryClient, "fetch_depth", depth)
    return asked


# --- the download ---------------------------------------------------------------


def test_a_download_puts_habitats_and_depth_on_the_grid(emodnet, grid):
    data = download_area_data(POLYGON, grid)
    assert isinstance(data, AreaData)
    assert len(data.habitats) == 2
    assert len(data.habitat_types) == grid.n_patches
    assert set(data.habitat_types) == {"A5.25", "A6.1"}
    assert data.depth.shape == (grid.n_patches,)
    assert data.depth.min() >= 20.0 and data.depth.max() <= 300.0
    # both requests are for the area's bounding box
    assert [(what, box) for what, box, _ in emodnet] == [
        ("habitats", (20.0, 55.5, 20.5, 55.9)),
        ("depth", (20.0, 55.5, 20.5, 55.9)),
    ]


def test_a_download_remembers_what_it_was_for(emodnet, grid):
    data = download_area_data(POLYGON, grid)
    assert data.grid is grid
    assert data.polygon == POLYGON


def test_a_download_says_which_part_it_is_at(emodnet, grid):
    seen = []

    class Recording(StageBoard):
        def post(self, message, progress):
            seen.append((message, progress))
            super().post(message, progress)

    board = Recording()
    download_area_data(POLYGON, grid, board)
    assert seen == [("Downloading habitats", 20.0), ("Downloading bathymetry", 65.0)]
    assert board.read() == ("Downloading bathymetry", 65.0)


def test_a_board_nobody_wrote_on_is_empty():
    assert StageBoard().read() == ("", 0.0)


# --- may a finished download still land? ------------------------------------------


def test_data_for_the_area_and_grid_still_on_the_page_are_current(grid):
    data = AreaData(grid, POLYGON, None, None, None)
    assert area_data_is_current(data, POLYGON, grid)
    # an equal polygon read again from a draft is the same area
    assert area_data_is_current(data, {**POLYGON}, grid)


def test_data_for_another_grid_are_not(grid):
    data = AreaData(grid, POLYGON, None, None, None)
    other = EcospaceGrid.from_regular_grid(bounds=(20.0, 55.5, 20.5, 55.9), nx=4, ny=2)
    assert not area_data_is_current(data, POLYGON, other)


def test_data_for_another_area_are_not(grid):
    data = AreaData(grid, POLYGON, None, None, None)
    moved = {"type": "Polygon", "coordinates": [[[1, 1], [2, 1], [2, 2], [1, 1]]]}
    assert not area_data_is_current(data, moved, grid)
    assert not area_data_is_current(data, None, grid)


# --- the automatic preferences ----------------------------------------------------


def test_the_key_is_the_groups_and_the_habitat_types():
    key = suggestion_key(["Cod", "Herring"], ["A5.25", "A6.1"])
    assert key == (("Cod", "Herring"), ("A5.25", "A6.1"))
    assert key == suggestion_key(("Cod", "Herring"), np.array(["A5.25", "A6.1"]))
    assert key != suggestion_key(["Herring", "Cod"], ["A5.25", "A6.1"])


def test_a_suggestion_is_looked_up_once_per_group(monkeypatch):
    asked = []

    def lookup(name, **kwargs):
        asked.append(name)
        raise biodata.SpeciesNotFoundError(name)

    monkeypatch.setattr(biodata, "get_species_info", lookup)
    prefs = suggest_group_preferences(("Cod", "Herring"), ("A5.25", "A6.1"))
    assert asked == ["Cod", "Herring"]
    assert prefs.shape == (2, 2)
    assert (prefs == 0.5).all()  # nothing found: the defaults


def test_a_finished_suggestion_is_used_for_its_own_groups_and_habitats():
    key = suggestion_key(["Cod"], ["A5.25"])
    prefs = np.array([[0.8]])
    assert suggestion_for((key, prefs), key) is prefs


def test_a_suggestion_for_other_groups_is_not_used():
    key = suggestion_key(["Cod"], ["A5.25"])
    other = suggestion_key(["Cod", "Herring"], ["A5.25"])
    assert suggestion_for((key, np.array([[0.8]])), other) is None


def test_nothing_is_used_before_a_suggestion_has_come():
    assert suggestion_for(None, suggestion_key(["Cod"], ["A5.25"])) is None


# --- the page -------------------------------------------------------------------


def _server():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    (server,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "ecospace_wizard_server"
    ]
    return server


def _function(name):
    (found,) = [
        n
        for n in ast.walk(_server())
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == name
    ]
    return found


def test_the_page_calls_no_download_or_lookup_on_the_loop():
    """Everything in the server function runs on the event loop."""
    blocking = {"fetch_euseamap", "fetch_depth", "suggest_preferences"}
    names = {"download_area_data", "suggest_group_preferences"}
    called = sorted(
        {
            n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
            for n in ast.walk(_server())
            if isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and n.func.attr in blocking)
                or (isinstance(n.func, ast.Name) and n.func.id in names)
            )
        }
    )
    assert called == []


def test_the_page_hands_both_jobs_to_a_worker_thread():
    handed = {
        n.args[0].id
        for n in ast.walk(_server())
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "blocking_task"
        and n.args
        and isinstance(n.args[0], ast.Name)
    }
    assert handed == {"download_area_data", "suggest_group_preferences"}


def test_cancel_stops_the_page_waiting_for_the_download():
    assert ".cancel()" in ast.unparse(_function("_cancel_download"))


def test_a_finished_download_lands_only_for_the_area_it_was_for():
    assert "area_data_is_current(" in ast.unparse(_function("_land_download"))


def test_the_model_is_not_created_from_defaults_while_the_lookups_run():
    create = ast.unparse(_function("_create_ecospace_model"))
    assert "_suggestion_pending()" in create

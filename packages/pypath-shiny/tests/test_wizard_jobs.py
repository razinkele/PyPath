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
    LookupsUnavailable,
    StageBoard,
    area_data_is_current,
    download_area_data,
    grid_request,
    lookup_can_be_retried,
    made_for_area,
    suggest_group_preferences,
    suggestion_for,
    suggestion_key,
    suggestion_state,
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


def test_the_key_is_the_groups_the_habitat_types_and_which_are_looked_up():
    key = suggestion_key(["Cod", "Herring"], ["A5.25", "A6.1"])
    assert key == (("Cod", "Herring"), ("A5.25", "A6.1"), (True, True))
    assert key == suggestion_key(("Cod", "Herring"), np.array(["A5.25", "A6.1"]))
    assert key != suggestion_key(["Herring", "Cod"], ["A5.25", "A6.1"])


@pytest.fixture
def libraries(monkeypatch):
    """The libraries the lookups need count as installed; the lookup is replaced."""
    for library in ("HAS_REQUESTS", "HAS_PYWORMS", "HAS_PYOBIS"):
        monkeypatch.setattr(biodata, library, True)


def test_a_suggestion_is_looked_up_once_per_group(monkeypatch, libraries):
    asked = []

    def lookup(name, **kwargs):
        asked.append(name)
        raise biodata.SpeciesNotFoundError(name)

    monkeypatch.setattr(biodata, "get_species_info", lookup)
    prefs = suggest_group_preferences(("Cod", "Herring"), ("A5.25", "A6.1"))
    assert asked == ["Cod", "Herring"]
    assert prefs.shape == (2, 2)
    assert (prefs == 0.5).all()  # nothing found: the defaults


@pytest.mark.parametrize("library", ["requests", "pyworms", "pyobis"])
def test_a_missing_library_is_reported_and_nothing_is_looked_up(
    monkeypatch, libraries, library
):
    """On a server without them every lookup fails the same way: say so once,
    in the page's words, whatever the library underneath does with it."""
    asked = []
    monkeypatch.setattr(
        biodata, "get_species_info", lambda name, **kwargs: asked.append(name)
    )
    monkeypatch.setattr(biodata, f"HAS_{library.upper()}", False)

    with pytest.raises(LookupsUnavailable, match=library) as failure:
        suggest_group_preferences(("Cod", "Herring"), ("A5.25", "A6.1"))

    assert asked == []
    assert "not installed on this server" in str(failure.value)


def test_a_missing_library_the_lookup_itself_reports_is_the_same_failure(
    monkeypatch, libraries
):
    """What pypath-ewe raises for it is not left to read as a broken lookup."""

    def refuse(self, group_names, habitat_types, *args, **kwargs):
        raise ImportError("the species lookups need pyobis, not installed here")

    monkeypatch.setattr(
        marine_data.HabitatPreferenceBuilder, "suggest_preferences", refuse
    )

    with pytest.raises(LookupsUnavailable, match="pyobis"):
        suggest_group_preferences(("Cod",), ("A5.25",))


def test_another_try_cannot_cure_a_missing_library():
    assert lookup_can_be_retried(LookupsUnavailable("needs pyobis")) is False


@pytest.mark.parametrize(
    "error",
    [
        biodata.APIConnectionError("no answer for 'Cod' (group 1 of 2)"),
        RuntimeError("anything else"),
    ],
)
def test_another_try_may_cure_what_else_fails(error):
    assert lookup_can_be_retried(error) is True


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


# --- lookups that failed can be tried again ------------------------------------------
#
# A failed lookup was stored as if it had answered with the defaults. Seen
# in a browser: after one failure, choosing "Auto-suggest" again looked
# nothing up for the rest of the session, and the note blamed the group
# names ("A suggestion needs a group named as a species name ...").

KEY = suggestion_key(["Cod", "Sprat"], ["A5.25", "A6.1"])
OTHER_KEY = suggestion_key(["Cod", "Herring"], ["A5.25", "A6.1"])
MATRIX = np.full((2, 2), 0.8)


def test_nothing_is_wanted_without_the_automatic_preset():
    assert suggestion_state(None, (KEY, MATRIX), None) == "idle"


def test_a_suggestion_that_has_come_is_ready():
    assert suggestion_state(KEY, (KEY, MATRIX), None) == "ready"


def test_a_suggestion_not_yet_here_is_pending():
    assert suggestion_state(KEY, None, None) == "pending"
    assert suggestion_state(KEY, (OTHER_KEY, MATRIX), None) == "pending"


def test_lookups_that_failed_are_neither_ready_nor_pending():
    assert suggestion_state(KEY, None, (KEY, "no answer")) == "failed"


def test_the_failure_of_other_groups_lookups_is_not_this_ones():
    assert suggestion_state(KEY, None, (OTHER_KEY, "no answer")) == "pending"


def test_a_result_counts_whatever_failed_before_it():
    assert suggestion_state(KEY, (KEY, MATRIX), (KEY, "no answer")) == "ready"


# --- one grid for one area and one choice of cells --------------------------------
#
# The grid was made again at every arrival on step 3, and nothing downloaded
# for the grid before it was dropped. Seen in a browser: after a download
# for 10 km cells, Back, 5 km cells and Next, step 3 still said "Done!",
# step 4 reported 20 patches for a grid of 88, and Create failed with "index
# 20 is out of bounds for axis 0 with size 20".

OTHER_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[21.0, 55.5], [21.5, 55.5], [21.5, 55.9], [21.0, 55.9], [21.0, 55.5]]
    ],
}


def test_the_same_area_and_cells_ask_for_the_same_grid():
    again = {"coordinates": POLYGON["coordinates"], "type": "Polygon"}
    assert grid_request(POLYGON, "regular", 10) == grid_request(again, "regular", 10.0)


@pytest.mark.parametrize(
    "other",
    [
        (POLYGON, "regular", 5),
        (POLYGON, "hexagonal", 10),
        (OTHER_POLYGON, "regular", 10),
    ],
)
def test_another_area_kind_or_size_of_cells_asks_for_another_grid(other):
    assert grid_request(*other) != grid_request(POLYGON, "regular", 10)


def test_a_grid_is_for_the_area_it_was_made_from():
    request = grid_request(POLYGON, "regular", 10)
    assert made_for_area(request, POLYGON)
    assert not made_for_area(request, OTHER_POLYGON)
    assert not made_for_area(request, None)  # the area was removed


def test_no_grid_made_is_for_no_area():
    assert not made_for_area(None, POLYGON)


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


def test_a_grid_is_made_again_only_for_another_area_or_other_cells():
    ensure = ast.unparse(_function("_ensure_grid"))
    assert "grid_request(" in ensure
    assert "_forget_area_data(" in ensure, "a new grid keeps the old grid's data"


def test_step_three_and_the_download_use_the_grid_for_what_is_on_the_page():
    """Stepping back and forth changes nothing; a download never runs on a
    grid made for other settings."""
    assert "_ensure_grid()" in ast.unparse(_function("_create_grid_on_step3"))
    assert "_ensure_grid()" in ast.unparse(_function("_download_data"))


def test_what_was_downloaded_for_a_grid_goes_with_it():
    forget = ast.unparse(_function("_forget_area_data"))
    for value in ("habitat_gdf", "habitat_types_arr", "depth_per_patch"):
        assert f"{value}.set(None)" in forget
    assert "salinity_layer.set(None)" in forget


def test_a_grid_does_not_outlive_its_study_area():
    watch = ast.unparse(_function("_forget_the_grid_of_another_area"))
    assert "drawn_polygon.get()" in watch
    assert "made_for_area(" in watch
    assert "ecospace_grid.set(None)" in watch


def test_failed_lookups_are_not_kept_as_an_answer():
    """Kept as an answer, they were never tried again."""
    land = ast.unparse(_function("_land_suggestion"))
    assert "suggest_failed.set(" in land
    assert "np.full" not in land, "a failure is stored as the defaults again"


def test_a_new_try_forgets_the_failure_before_it():
    start = ast.unparse(_function("_start_suggestion"))
    assert "suggest_failed.set(None)" in start


def test_the_page_tells_failed_lookups_from_groups_nothing_was_found_for():
    """The editor's note goes by the state of the lookups, and says why
    they failed."""
    assert "suggestion_state(" in ast.unparse(_function("_suggestion_state"))
    editor = ast.unparse(_function("wizard_preference_editor"))
    assert "auto_preset_note(" in editor
    assert "_suggestion_state()" in editor
    assert "suggest_failed.get()" in editor


def test_the_page_keeps_whether_another_try_can_help():
    """A missing library is not answered with "try once more"."""
    land = ast.unparse(_function("_land_suggestion"))
    assert "lookup_can_be_retried(value)" in land
    editor = ast.unparse(_function("wizard_preference_editor"))
    assert "retry=" in editor


def test_only_the_wizard_itself_makes_or_drops_its_grid():
    """The record of what the grid was made for is true only if every
    change of the grid goes with a change of the record."""
    server = _server()
    writers = sorted(
        f.name
        for f in ast.walk(server)
        if isinstance(f, ast.FunctionDef)
        and f is not server
        and any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "set"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "ecospace_grid"
            for n in ast.walk(f)
        )
    )
    assert writers == ["_ensure_grid", "_forget_the_grid_of_another_area"]

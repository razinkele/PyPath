"""Tests for the deck.gl (shiny-deckgl) Ecospace map builders."""

import html
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from pypath_shiny.services import deckgl_maps as d

gpd = pytest.importorskip("geopandas")
shapely_geometry = pytest.importorskip("shapely.geometry")
Polygon = shapely_geometry.Polygon
MultiPolygon = shapely_geometry.MultiPolygon


def _regular_grid():
    from pypath.spatial import create_regular_grid

    return create_regular_grid(bounds=(0, 0, 3, 2), nx=3, ny=2)


def _polygon_grid():
    """Two cells; the second is a MultiPolygon (cell plus an island)."""
    a = Polygon([(21, 55), (21.5, 55), (21.5, 55.5), (21, 55.5)])
    b = MultiPolygon(
        [
            Polygon([(21.5, 55), (22, 55), (22, 55.5), (21.5, 55.5)]),
            Polygon([(22.2, 55.8), (22.3, 55.8), (22.3, 55.9), (22.2, 55.9)]),
        ]
    )
    gdf = gpd.GeoDataFrame(geometry=[a, b], crs="EPSG:4326")
    return SimpleNamespace(
        geometry=gdf,
        n_patches=2,
        patch_centroids=np.array([[21.25, 55.25], [21.75, 55.25]]),
        patch_areas=np.array([1.5, 2.5]),
        adjacency_matrix=None,
    )


def _layer_types(layers):
    return [layer["type"] for layer in layers]


def test_values_to_colors_runs_along_the_palette_and_clips():
    palette = [[0, 0, 0], [200, 100, 50]]
    c = d.values_to_colors([-1.0, 0.0, 0.5, 1.0, 9.0], palette, 0.0, 1.0, alpha=255)
    assert c[0] == c[1] == [0, 0, 0, 255]
    assert c[2] == [100, 50, 25, 255]
    assert c[3] == c[4] == [200, 100, 50, 255]


def test_values_to_colors_survives_a_flat_range_and_nan():
    c = d.values_to_colors([float("nan"), 2.0], [[0, 0, 0], [255, 255, 255]], 2, 2)
    assert len(c) == 2 and all(len(x) == 4 for x in c)


def test_polygon_grid_is_a_geojson_layer_with_one_feature_per_part():
    g = _polygon_grid()
    layers = d.patch_value_layers(
        "habitat",
        g,
        [0.0, 1.0],
        palette=d.HABITAT_PALETTE,
        vmin=0,
        vmax=1,
        value_name="Habitat quality",
        labels=True,
    )
    assert _layer_types(layers) == ["GeoJsonLayer", "TextLayer"]
    features = layers[0]["data"]["features"]
    assert len(features) == 3  # MultiPolygon -> two parts
    assert [f["properties"]["patch_id"] for f in features] == [0, 1, 1]
    # Both parts of patch 1 share its colour; patch 0 differs
    assert features[1]["properties"]["fill"] == features[2]["properties"]["fill"]
    assert features[0]["properties"]["fill"] != features[1]["properties"]["fill"]
    assert layers[0]["getFillColor"] == "@@=d.properties.fill"
    assert "Habitat quality: 1" in features[1]["properties"]["detail"]


def _accessor_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _accessor_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _accessor_strings(v)
    elif isinstance(obj, str) and obj.startswith("@@"):
        yield obj


def test_nested_accessors_use_the_expression_form():
    """shiny-deckgl's ``@@d.x`` shorthand reads one key: ``@@d.a.b`` is
    ``d["a.b"]`` (undefined, so polygons drew black). Paths need ``@@=d.a.b``."""
    g = _polygon_grid()
    layers = d.patch_value_layers(
        "habitat",
        g,
        [0.0, 1.0],
        palette=d.HABITAT_PALETTE,
        vmin=0,
        vmax=1,
        value_name="Habitat quality",
        labels=True,
    )
    layers += d.grid_overview_layers(g) + d.grid_overview_layers(_regular_grid())
    layers += d.effort_layers("effort", _regular_grid(), np.ones(6))
    for layer in layers:
        for acc in _accessor_strings({k: v for k, v in layer.items() if k != "data"}):
            if acc.startswith("@@d."):
                assert "." not in acc[len("@@d.") :], (layer["id"], acc)


def test_regular_grid_values_are_centroid_points():
    g = _regular_grid()
    layers = d.patch_value_layers(
        "biomass",
        g,
        np.arange(g.n_patches, dtype=float),
        palette=d.BIOMASS_PALETTE,
        vmin=0,
        vmax=g.n_patches - 1,
        value_name="Biomass",
    )
    assert _layer_types(layers) == ["ScatterplotLayer"]  # labels off by default
    data = layers[0]["data"]
    assert len(data) == g.n_patches
    assert data[0]["position"] == [0.5, 0.5]
    assert layers[0]["getFillColor"] == "@@d.fill"


def test_effort_marker_area_follows_effort():
    g = _regular_grid()
    effort = np.array([0.0, 1.0, 4.0, 4.0, 1.0, 0.0])
    (layer,) = d.effort_layers("effort", g, effort)
    radii = [p["radius"] for p in layer["data"]]
    # Area (radius squared) is proportional to effort; busiest patch is 12 px
    assert radii[2] == pytest.approx(12.0)
    assert radii[1] ** 2 / radii[2] ** 2 == pytest.approx(0.25)
    assert radii[0] == 0.0
    assert layer["radiusUnits"] == "pixels"


def test_effort_with_no_effort_does_not_divide_by_zero():
    (layer,) = d.effort_layers("effort", _regular_grid(), np.zeros(6))
    assert all(p["radius"] == 0.0 for p in layer["data"])


def test_regular_grid_overview_has_connections_points_and_labels():
    g = _regular_grid()
    layers = d.grid_overview_layers(g)
    assert [layer["id"] for layer in layers] == [
        "grid-connections",
        "grid-cells",
        "grid-labels",
    ]
    rows, cols = g.adjacency_matrix.nonzero()
    n_edges = int(sum(1 for i, j in zip(rows, cols) if i < j))
    assert len(layers[0]["data"]) == n_edges


def test_polygon_grid_overview_with_boundary():
    g = _polygon_grid()
    boundary = gpd.GeoDataFrame(
        geometry=[Polygon([(20.9, 54.9), (22.4, 54.9), (22.4, 56), (20.9, 56)])],
        crs="EPSG:4326",
    ).__geo_interface__
    layers = d.grid_overview_layers(g, boundary)
    assert [layer["id"] for layer in layers] == [
        "grid-cells",
        "grid-labels",
        "study-boundary",
    ]
    assert "Area: 2.50 km²" in layers[0]["data"]["features"][1]["properties"]["detail"]
    assert layers[2]["filled"] is False


def test_boundary_alone_is_drawn():
    boundary = {"type": "FeatureCollection", "features": []}
    assert [layer["id"] for layer in d.grid_overview_layers(None, boundary)] == [
        "study-boundary"
    ]


def test_grid_bounds_cover_grid_and_boundary():
    g = _polygon_grid()
    west_south, east_north = d.grid_bounds(g)
    assert west_south == [21.0, 55.0] and east_north == [22.3, 55.9]
    west_south, east_north = d.grid_bounds(g, [20.0, 54.0, 21.0, 55.0])
    assert west_south == [20.0, 54.0] and east_north == [22.3, 55.9]
    assert d.grid_bounds(None) is None


def test_grid_bounds_pad_a_transect():
    from pypath.spatial import create_1d_grid

    (w, s), (e, n) = d.grid_bounds(create_1d_grid(n_patches=4, spacing=1.0))
    assert e > w and n > s


def test_gradient_legend_lists_the_range():
    legend = d.gradient_legend("Biomass", d.BIOMASS_PALETTE, 0.0, 12.5, "biomass")
    (entry,) = legend["entries"]
    assert entry["shape"] == "gradient"
    assert entry["layer_id"] == "biomass"
    assert entry["label"] == "0 – 12.5"
    assert len(entry["colors"]) == 6


# --- a run's time steps sent once, then shown one at a time ------------------


@pytest.mark.parametrize(
    "n_steps, n_patches, budget",
    [(121, 1576, 200_000), (601, 1576, 200_000), (601, 267, 200_000), (25, 6, 40)],
)
def test_frame_blocks_tile_the_run_inside_the_budget(n_steps, n_patches, budget):
    blocks = {
        step: d.frame_block(step, n_steps, n_patches, budget) for step in range(n_steps)
    }
    for step, block in blocks.items():
        assert step in block
        assert len(block) * n_patches <= budget
        # every step of a block gets that same block: no new data inside it
        assert all(blocks[other] == block for other in block)
    covered = sorted({s for block in blocks.values() for s in block})
    assert covered == list(range(n_steps))


def test_a_grid_past_the_budget_gets_one_step_at_a_time():
    assert d.frame_block(7, 50, n_patches=500, budget=499) == range(7, 8)


def test_a_short_run_is_one_block():
    assert d.frame_block(3, 25, n_patches=267) == range(0, 25)


def test_the_budget_is_the_default_unless_the_environment_names_another(monkeypatch):
    monkeypatch.delenv(d.FRAME_BUDGET_ENV, raising=False)
    assert d.frame_budget() == d.FRAME_BUDGET
    monkeypatch.setenv(d.FRAME_BUDGET_ENV, "348")
    assert d.frame_budget() == 348


@pytest.mark.parametrize("value", ["", "many", "0", "-5", "1.5"])
def test_an_unreadable_budget_means_the_default(monkeypatch, value):
    monkeypatch.setenv(d.FRAME_BUDGET_ENV, value)
    assert d.frame_budget() == d.FRAME_BUDGET


def _frames():
    # three time steps, two patches
    return np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])


def test_frame_layers_carry_every_step_of_a_cell_once():
    g = _polygon_grid()
    (layer,) = d.patch_frame_layers(
        "biomass",
        g,
        _frames(),
        palette=d.BIOMASS_PALETTE,
        vmin=0.0,
        vmax=1.0,
        value_name="Cod biomass",
        show=1,
    )
    assert layer["type"] == "GeoJsonLayer"
    assert layer["getFillColor"] == "@@=d.properties.c[1]"
    features = layer["data"]["features"]
    assert [f["properties"]["patch_id"] for f in features] == [0, 1, 1]
    for feature in features:
        props = feature["properties"]
        i = props["patch_id"]
        # the colours are the ones a map of that one step would draw
        assert props["c"] == [
            d.values_to_colors(step, d.BIOMASS_PALETTE, 0.0, 1.0)[i]
            for step in _frames()
        ]
        assert props["v"] == [f"{step[i]:.3g}" for step in _frames()]
        assert props["name"] == "Cod biomass"
        assert props["label"] == f"Patch {i}"
        assert "fill" not in props and "detail" not in props


def test_frame_layers_of_a_grid_without_outlines_are_points():
    g = _regular_grid()
    values = np.arange(3 * g.n_patches, dtype=float).reshape(3, g.n_patches)
    (layer,) = d.patch_frame_layers(
        "biomass",
        g,
        values,
        palette=d.BIOMASS_PALETTE,
        vmin=0.0,
        vmax=float(values.max()),
        value_name="Cod biomass",
    )
    assert layer["type"] == "ScatterplotLayer"
    assert layer["getFillColor"] == "@@=d.c[0]"
    assert len(layer["data"]) == g.n_patches
    assert all(len(row["c"]) == 3 and len(row["v"]) == 3 for row in layer["data"])


def test_showing_another_step_sends_no_data():
    polygons = d.frame_patch("biomass", _polygon_grid(), 2)
    assert polygons == {
        "id": "biomass",
        "getFillColor": "@@=d.properties.c[2]",
        "updateTriggers": {"getFillColor": 2},
    }
    points = d.frame_patch("biomass", _regular_grid(), 2)
    assert points["getFillColor"] == "@@=d.c[2]"
    assert "data" not in points


def test_the_layer_shown_first_and_a_later_patch_agree():
    g = _polygon_grid()
    (layer,) = d.patch_frame_layers(
        "biomass",
        g,
        _frames(),
        palette=d.BIOMASS_PALETTE,
        vmin=0.0,
        vmax=1.0,
        value_name="Cod biomass",
        show=2,
    )
    patch = d.frame_patch("biomass", g, 2)
    assert layer["getFillColor"] == patch["getFillColor"]
    assert layer["updateTriggers"] == patch["updateTriggers"]


def test_the_tooltip_reads_the_value_of_the_step_shown():
    tooltip = d.frame_tooltip(show=4, step=124)
    assert tooltip["html"] == "<b>{label}</b><br/>{name} (t=124): {v.4}"
    assert tooltip["style"] == d.MAP_TOOLTIP["style"]


# --- a map as a file of its own ----------------------------------------------


def _page_of(grid, values, **wishes):
    layers = d.patch_value_layers(
        "biomass",
        grid,
        values,
        palette=d.BIOMASS_PALETTE,
        vmin=0.0,
        vmax=1.0,
        value_name="Cod biomass",
    )
    wanted = {
        "title": "Cod biomass",
        "notes": ["Time step 3 of 12"],
        "palette": d.BIOMASS_PALETTE,
        "vmin": 0.0,
        "vmax": 1.0,
    }
    wanted.update(wishes)
    return d.map_page(grid, layers, **wanted)


def _key_of(page):
    """The text of the page's colour key, tags removed."""
    found = re.search(r'<div id="pypath-map-key".*?</div>\s*</div>', page, re.DOTALL)
    assert found, "the page has no colour key"
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", found.group(0))).split())


def test_a_map_page_is_a_document_that_holds_its_cells():
    page = _page_of(_polygon_grid(), [0.0, 1.0])
    assert page.lstrip().lower().startswith("<!doctype html>")
    # the cells travel in the file: no app is asked for them
    assert "Cod biomass: 0" in page and "Cod biomass: 1" in page
    assert "<title>Cod biomass</title>" in page


def test_a_map_page_opens_on_its_grid():
    grid = _polygon_grid()
    page = _page_of(grid, [0.0, 1.0])
    options = re.search(r'data-map-options="([^"]*)"', page)
    assert options, "the map is given no options"
    options = json.loads(html.unescape(options.group(1)))
    assert options["bounds"] == d.grid_bounds(grid)
    assert options["fitBoundsOptions"]["padding"] == d.MAP_FIT_PADDING


def test_a_map_page_says_what_it_shows_and_what_the_colours_mean():
    page = _page_of(_polygon_grid(), [0.0, 1.0], vmax=3.21987)
    assert _key_of(page) == "Cod biomass Time step 3 of 12 0 3.22"
    low, high = d.BIOMASS_PALETTE[0][:3], d.BIOMASS_PALETTE[-1][:3]
    ramp = re.search(r"linear-gradient\(to right, ([^;]*)\);", page).group(1)
    stops = re.findall(r"rgb\((\d+), (\d+), (\d+)\)", ramp)
    assert [int(x) for x in stops[0]] == low
    assert [int(x) for x in stops[-1]] == high
    assert len(stops) == len(d.BIOMASS_PALETTE)


def test_a_map_page_shows_a_name_as_text():
    name = "Cod <b>&</b> <script>alert(1)</script>"
    page = _page_of(_polygon_grid(), [0.0, 1.0], title=name, notes=[name])
    assert "<script>alert(1)</script>" not in page
    assert "<b>&</b>" not in page
    assert _key_of(page) == f"{name} {name} 0 1"


def test_a_map_page_of_points_holds_the_points():
    grid = SimpleNamespace(
        geometry=None,
        n_patches=2,
        patch_centroids=np.array([[21.25, 55.25], [21.75, 55.25]]),
        patch_areas=None,
    )
    page = _page_of(grid, [0.0, 1.0])
    assert "ScatterplotLayer" in page
    options = json.loads(
        html.unescape(re.search(r'data-map-options="([^"]*)"', page).group(1))
    )
    assert options["bounds"] == d.grid_bounds(grid)


@pytest.mark.parametrize(
    "what, step, name",
    [
        ("Cod biomass", 3, "cod_biomass_t3.html"),
        ("Cod biomass", None, "cod_biomass.html"),
        ("  Détritus / POM (large)  ", 0, "detritus_pom_large_t0.html"),
        ("../../etc/passwd", 7, "etc_passwd_t7.html"),
        ("", 2, "map_t2.html"),
        ("???", None, "map.html"),
    ],
)
def test_a_map_file_is_named_for_what_it_shows(what, step, name):
    assert d.map_file_name(what, step) == name


# --- the biomass map of a run, as a file -------------------------------------

# [time step, patch]
_RUN = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.25]])


def _fills_of(page):
    """The fill colours of a page's cells, in patch order."""
    found = re.findall(r'"fill": \[\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\]', page)
    return [[int(x) for x in colour] for colour in found]


def test_a_biomass_map_runs_its_colours_from_nothing_to_the_largest_of_the_run():
    assert d.biomass_range(_RUN) == (0.0, 1.0)
    assert d.biomass_range(_RUN * 3.5) == (0.0, 3.5)
    # a group that is nowhere still has a range to draw on
    low, high = d.biomass_range(np.zeros((3, 2)))
    assert low == 0.0 and 0.0 < high < 1e-6


def test_a_biomass_map_file_shows_the_time_step_asked_for():
    page = d.biomass_map_page(_polygon_grid(), _RUN, "Cod", 2)
    assert "Cod biomass: 0.5" in page and "Cod biomass: 0.25" in page
    assert "Cod biomass: 1" not in page
    assert _key_of(page) == "Cod biomass Time step 2 of 2 0 1"


def test_a_biomass_map_file_is_coloured_as_the_animated_map_is():
    grid = _polygon_grid()
    low, high = d.biomass_range(_RUN)
    frames = d.patch_frame_layers(
        "biomass",
        grid,
        _RUN,
        palette=d.BIOMASS_PALETTE,
        vmin=low,
        vmax=high,
        value_name="Cod biomass",
    )
    cells = frames[0]["data"]["features"]
    for step in range(len(_RUN)):
        on_the_map = [cells[0]["properties"]["c"][step]]
        # the second patch is two parts: a cell and its island
        on_the_map += [cells[1]["properties"]["c"][step]] * 2
        page = d.biomass_map_page(grid, _RUN, "Cod", step)
        assert _fills_of(page) == on_the_map, step


def test_a_biomass_map_file_of_a_step_past_the_run_shows_the_last_step():
    last = d.biomass_map_page(_polygon_grid(), _RUN, "Cod", 2)
    assert d.biomass_map_page(_polygon_grid(), _RUN, "Cod", 99) == last

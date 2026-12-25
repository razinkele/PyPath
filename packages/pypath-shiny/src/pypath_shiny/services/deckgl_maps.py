"""deck.gl layer builders for the Ecospace maps (shiny-deckgl).

Everything here is pure: functions take an Ecospace grid (and values) and
return shiny-deckgl layer / widget dicts. The page pushes them with
``MapWidget.update``. Keeping the session out makes the builders testable.

Grids with polygon geometry (uploaded shapefiles, hexagons in a boundary)
are drawn as GeoJSON cells. Regular and transect grids have no geometry, so
their patches are drawn as points at the centroids, as the folium map did.
Coordinates are used as WGS 84 longitude/latitude for every grid.
"""

from __future__ import annotations

import html
import logging
import os
import re
import unicodedata
from collections.abc import Sequence

import numpy as np
from shiny_deckgl import (
    PALETTE_GREENS,
    PALETTE_REDS,
    PALETTE_YELLOW_RED,
    MapWidget,
    color_range,
    geojson_layer,
    layer_legend_widget,
    line_layer,
    scatterplot_layer,
    text_layer,
)

__all__ = [
    "HABITAT_PALETTE",
    "BIOMASS_PALETTE",
    "EFFORT_PALETTE",
    "values_to_colors",
    "patch_value_layers",
    "FRAME_BUDGET",
    "FRAME_BUDGET_ENV",
    "frame_budget",
    "frame_block",
    "patch_frame_layers",
    "frame_patch",
    "frame_tooltip",
    "effort_layers",
    "grid_overview_layers",
    "gradient_legend",
    "grid_bounds",
    "map_page",
    "map_file_name",
    "biomass_range",
    "biomass_map_page",
    "drawn_polygon_geometry",
    "polygon_area_km2",
    "study_area_layers",
    "MAP_TOOLTIP",
    "MAP_FIT_PADDING",
]

logger = logging.getLogger(__name__)

HABITAT_PALETTE = PALETTE_GREENS
BIOMASS_PALETTE = PALETTE_YELLOW_RED
EFFORT_PALETTE = PALETTE_REDS

# Tooltip template shared by the maps; fields missing from a feature render
# empty, so one template fits cells, points and the boundary.
# {label} and {detail} can carry group names from uploaded EwE files. They are
# safe here because shiny-deckgl's interpolateTemplate() HTML-escapes every
# interpolated value (and the legend sets title/labels with textContent). Do
# not pre-escape them in Python: that would show "&amp;" in the tooltip.
MAP_TOOLTIP = {
    "html": "<b>{label}</b><br/>{detail}",
    "style": {"backgroundColor": "white", "color": "black", "fontSize": "12px"},
}

# fit_bounds padding (px): the legend sits bottom-left (~75 px tall) and the
# basemap attribution bottom-right, so keep the grid clear of the bottom edge.
MAP_FIT_PADDING = {"top": 40, "bottom": 110, "left": 40, "right": 60}

_LIGHT_BLUE = [173, 216, 230, 110]
_STEEL_BLUE = [70, 130, 180, 255]
_BOUNDARY_RED = [220, 30, 30, 255]
_EDGE_GREY = [128, 128, 128, 80]
_LABEL_LIMIT = 200  # patches; above this, labels only clutter the map


def values_to_colors(
    values: Sequence[float],
    palette: list[list[int]],
    vmin: float,
    vmax: float,
    alpha: int = 220,
) -> list[list[int]]:
    """RGBA colours by linear interpolation along *palette*, clipped to [vmin, vmax]."""
    v = np.asarray(values, dtype=float)
    span = vmax - vmin if vmax > vmin else 1.0
    t = np.clip((v - vmin) / span, 0.0, 1.0)
    t = np.where(np.isfinite(t), t, 0.0)
    stops = np.asarray([c[:3] for c in palette], dtype=float)
    pos = np.linspace(0.0, 1.0, len(stops))
    rgb = np.column_stack([np.interp(t, pos, stops[:, k]) for k in range(3)])
    return [[int(round(r)), int(round(g)), int(round(b)), alpha] for r, g, b in rgb]


def _iter_parts(geom):
    """Polygon parts of a (Multi)Polygon; other geometry types are skipped."""
    if geom is None:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif geom.geom_type == "MultiPolygon":
        yield from geom.geoms


def _cell_features(grid, props_for) -> dict:
    """GeoJSON FeatureCollection with one feature per polygon part.

    ``props_for(i)`` returns the properties of patch ``i`` (its position in the
    grid, which is how every per-patch array is indexed).
    """
    features = []
    for i, geom in enumerate(grid.geometry.geometry):
        props = props_for(i)
        for part in _iter_parts(geom):
            features.append(
                {
                    "type": "Feature",
                    "geometry": part.__geo_interface__,
                    "properties": props,
                }
            )
    return {"type": "FeatureCollection", "features": features}


def _centroid_points(grid, props_for) -> list[dict]:
    return [
        {"position": [float(x), float(y)], **props_for(i)}
        for i, (x, y) in enumerate(np.asarray(grid.patch_centroids, dtype=float))
    ]


def _label_layer(layer_id: str, grid, texts: Sequence[str]) -> dict:
    data = [
        {"position": [float(x), float(y)], "text": t}
        for (x, y), t in zip(np.asarray(grid.patch_centroids, dtype=float), texts)
    ]
    return text_layer(
        layer_id,
        data,
        getPosition="@@d.position",
        getText="@@d.text",
        getSize=11,
        getColor=[20, 20, 20, 255],
        fontWeight="bold",
        outlineWidth=2,
        outlineColor=[255, 255, 255, 255],
        fontSettings={"sdf": True},
        pickable=False,
    )


def _area(grid, i: int) -> float:
    areas = getattr(grid, "patch_areas", None)
    return float(areas[i]) if areas is not None else float("nan")


def patch_value_layers(
    layer_id: str,
    grid,
    values: Sequence[float],
    *,
    palette: list[list[int]],
    vmin: float,
    vmax: float,
    value_name: str,
    value_format: str = ".3g",
    labels: bool = False,
    outline: list[int] | None = None,
) -> list[dict]:
    """Patches coloured by *values* (habitat quality, biomass, ...)."""
    values = np.asarray(values, dtype=float)
    colors = values_to_colors(values, palette, vmin, vmax)

    def props(i):
        return {
            "patch_id": i,
            "label": f"Patch {i}",
            "detail": f"{value_name}: {values[i]:{value_format}}",
            "fill": colors[i],
        }

    if grid.geometry is not None:
        layers = [
            geojson_layer(
                layer_id,
                _cell_features(grid, props),
                # "@@=" expression form: the "@@d.x" shorthand reads a single
                # key, so "@@d.properties.fill" would be d["properties.fill"]
                # (undefined -> deck.gl draws the cells black).
                getFillColor="@@=d.properties.fill",
                getLineColor=outline or [90, 90, 90, 200],
                lineWidthMinPixels=1,
                stroked=True,
                filled=True,
                pickable=True,
                updateTriggers={"getFillColor": [vmin, vmax, len(values)]},
            )
        ]
    else:
        layers = [
            scatterplot_layer(
                layer_id,
                _centroid_points(grid, props),
                getPosition="@@d.position",
                getFillColor="@@d.fill",
                getLineColor=[0, 0, 0, 160],
                radiusUnits="pixels",
                getRadius=9,
                stroked=True,
                lineWidthMinPixels=1,
                pickable=True,
            )
        ]
    if labels and len(values) <= _LABEL_LIMIT:
        layers.append(
            _label_layer(f"{layer_id}-labels", grid, [f"{v:.2f}" for v in values])
        )
    return layers


#: Cells times time steps that travel to the browser in one message. The
#: shipped Curonian grid (1,576 cells) gets about ten years of months at once.
FRAME_BUDGET = 200_000
FRAME_BUDGET_ENV = "PYPATH_MAP_FRAME_BUDGET"


def frame_budget() -> int:
    """``FRAME_BUDGET``, or the whole number above 0 in the environment
    variable ``PYPATH_MAP_FRAME_BUDGET``: a smaller one for a slow line, where
    ten years of a large grid in one message take long to arrive. Anything
    unreadable in the variable means the default.
    """
    try:
        wanted = int(os.environ.get(FRAME_BUDGET_ENV, ""))
    except ValueError:
        return FRAME_BUDGET
    return wanted if wanted > 0 else FRAME_BUDGET


def frame_block(
    step: int, n_steps: int, n_patches: int, budget: int = FRAME_BUDGET
) -> range:
    """The time steps that are sent to the browser together with *step*.

    A run's steps are cut into blocks of one length, as long as the budget of
    cells times steps allows. While the step shown stays inside a block the
    map needs no new data, only :func:`frame_patch`. A grid with more cells
    than the budget gets blocks of one step: a whole map for every step, as
    before there were blocks.
    """
    size = max(1, int(budget) // max(int(n_patches), 1))
    start = (int(step) // size) * size
    return range(start, min(start + size, int(n_steps)))


def _frame_accessor(grid, show: int) -> str:
    row = "d.properties" if grid.geometry is not None else "d"
    return f"@@={row}.c[{int(show)}]"


def patch_frame_layers(
    layer_id: str,
    grid,
    values,
    *,
    palette: list[list[int]],
    vmin: float,
    vmax: float,
    value_name: str,
    show: int = 0,
    value_format: str = ".3g",
    outline: list[int] | None = None,
) -> list[dict]:
    """Patches that carry their colour at every time step of *values*.

    *values* is ``[n_steps, n_patches]``. The layer draws step *show*; to draw
    another one send :func:`frame_patch`, which carries no data. Each patch
    also holds its values as text (``v``), for :func:`frame_tooltip`.
    """
    values = np.asarray(values, dtype=float)
    n_patches = values.shape[1]
    # one colour per step and patch, step after step
    colors = values_to_colors(values.ravel(), palette, vmin, vmax)

    def props(i):
        return {
            "patch_id": i,
            "label": f"Patch {i}",
            "name": value_name,
            "c": colors[i::n_patches],
            "v": [f"{v:{value_format}}" for v in values[:, i]],
        }

    accessor = _frame_accessor(grid, show)
    trigger = {"getFillColor": int(show)}
    if grid.geometry is not None:
        return [
            geojson_layer(
                layer_id,
                _cell_features(grid, props),
                getFillColor=accessor,
                getLineColor=outline or [90, 90, 90, 200],
                lineWidthMinPixels=1,
                stroked=True,
                filled=True,
                pickable=True,
                updateTriggers=trigger,
            )
        ]
    return [
        scatterplot_layer(
            layer_id,
            _centroid_points(grid, props),
            getPosition="@@d.position",
            getFillColor=accessor,
            getLineColor=[0, 0, 0, 160],
            radiusUnits="pixels",
            getRadius=9,
            stroked=True,
            lineWidthMinPixels=1,
            pickable=True,
            updateTriggers=trigger,
        )
    ]


def frame_patch(layer_id: str, grid, show: int) -> dict:
    """The change that makes a :func:`patch_frame_layers` layer draw step *show*.

    It names the accessor and the trigger deck.gl asks for when an accessor
    changes and the data does not. shiny-deckgl 1.16.1 and 1.21.0 redraw
    without the trigger as well.
    """
    return {
        "id": layer_id,
        "getFillColor": _frame_accessor(grid, show),
        "updateTriggers": {"getFillColor": int(show)},
    }


def frame_tooltip(show: int, step: int) -> dict:
    """The maps' tooltip while frame *show* is drawn, which is time step *step*.

    The template reads the patch's value out of its list (``{v.4}``); the
    browser escapes what it reads, so a group name needs no escaping here.
    """
    return {
        **MAP_TOOLTIP,
        "html": f"<b>{{label}}</b><br/>{{name}} (t={int(step)}): {{v.{int(show)}}}",
    }


def effort_layers(layer_id: str, grid, effort: Sequence[float]) -> list[dict]:
    """Fishing effort per patch: colour and marker area both follow effort."""
    effort = np.asarray(effort, dtype=float)
    peak = float(effort.max()) if effort.size else 0.0
    colors = values_to_colors(effort, EFFORT_PALETTE, 0.0, peak if peak > 0 else 1.0)
    # Radius in pixels proportional to sqrt(effort), so marker *area* follows
    # effort (as the matplotlib scatter(s=...) did); the busiest patch is 12 px.
    radii = 12.0 * np.sqrt(effort / peak) if peak > 0 else np.zeros_like(effort)
    data = [
        {
            "position": [float(x), float(y)],
            "patch_id": i,
            "label": f"Patch {i}",
            "detail": f"Effort: {effort[i]:.3g}",
            "fill": colors[i],
            "radius": float(radii[i]),
        }
        for i, (x, y) in enumerate(np.asarray(grid.patch_centroids, dtype=float))
    ]
    return [
        scatterplot_layer(
            layer_id,
            data,
            getPosition="@@d.position",
            getFillColor="@@d.fill",
            getRadius="@@d.radius",
            getLineColor=[0, 0, 0, 160],
            radiusUnits="pixels",
            radiusMinPixels=2,
            stroked=True,
            lineWidthMinPixels=1,
            pickable=True,
        )
    ]


def grid_overview_layers(grid, boundary: dict | None = None) -> list[dict]:
    """The grid itself: cells (or centroids + connections) and the study boundary.

    *boundary* is a GeoJSON dict (``GeoDataFrame.__geo_interface__``).
    """
    layers: list[dict] = []
    if grid is not None:
        n = grid.n_patches

        def props(i):
            return {
                "patch_id": i,
                "label": f"Patch {i}",
                "detail": f"Area: {_area(grid, i):.2f} km²",
            }

        if grid.geometry is not None:
            layers.append(
                geojson_layer(
                    "grid-cells",
                    _cell_features(grid, props),
                    getFillColor=_LIGHT_BLUE,
                    getLineColor=_STEEL_BLUE,
                    lineWidthMinPixels=1,
                    stroked=True,
                    filled=True,
                    pickable=True,
                )
            )
        else:
            adjacency = getattr(grid, "adjacency_matrix", None)
            if adjacency is not None:
                rows, cols = adjacency.nonzero()
                c = np.asarray(grid.patch_centroids, dtype=float)
                edges = [
                    {
                        "sourcePosition": [float(c[i, 0]), float(c[i, 1])],
                        "targetPosition": [float(c[j, 0]), float(c[j, 1])],
                    }
                    for i, j in zip(rows, cols)
                    if i < j
                ]
                layers.append(
                    line_layer(
                        "grid-connections",
                        edges,
                        getSourcePosition="@@d.sourcePosition",
                        getTargetPosition="@@d.targetPosition",
                        getColor=_EDGE_GREY,
                        getWidth=1,
                        widthUnits="pixels",
                        pickable=False,
                    )
                )
            layers.append(
                scatterplot_layer(
                    "grid-cells",
                    _centroid_points(grid, props),
                    getPosition="@@d.position",
                    getFillColor=_STEEL_BLUE,
                    radiusUnits="pixels",
                    getRadius=7,
                    pickable=True,
                )
            )
        if n <= _LABEL_LIMIT:
            layers.append(_label_layer("grid-labels", grid, [str(i) for i in range(n)]))
    if boundary is not None:
        layers.append(
            geojson_layer(
                "study-boundary",
                boundary,
                filled=False,
                stroked=True,
                getLineColor=_BOUNDARY_RED,
                lineWidthMinPixels=2,
                pickable=False,
            )
        )
    return layers


def gradient_legend(
    title: str, palette: list[list[int]], vmin: float, vmax: float, layer_id: str
) -> dict:
    """A deck.gl legend with a colour ramp for one value layer."""
    return layer_legend_widget(
        entries=[
            {
                "layer_id": layer_id,
                "label": f"{vmin:.3g} – {vmax:.3g}",
                "shape": "gradient",
                "colors": color_range(6, palette),
            }
        ],
        placement="bottom-left",
        title=title,
        show_checkbox=False,
    )


def grid_bounds(grid, boundary_bounds: Sequence[float] | None = None):
    """``[[west, south], [east, north]]`` around the grid and the boundary."""
    boxes = []
    if grid is not None:
        if grid.geometry is not None:
            boxes.append(np.asarray(grid.geometry.total_bounds, dtype=float))
        else:
            c = np.asarray(grid.patch_centroids, dtype=float)
            boxes.append(
                np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()])
            )
    if boundary_bounds is not None:
        boxes.append(np.asarray(boundary_bounds, dtype=float))
    if not boxes:
        return None
    b = np.vstack(boxes)
    west, south = b[:, 0].min(), b[:, 1].min()
    east, north = b[:, 2].max(), b[:, 3].max()
    # A single point or a transect would give a zero-area box
    pad = 0.01 if (east - west) < 1e-9 or (north - south) < 1e-9 else 0.0
    return [
        [float(west - pad), float(south - pad)],
        [float(east + pad), float(north + pad)],
    ]


# --- a map as a file of its own ----------------------------------------

_MAP_PAGE_ID = "pypath_map"
_KEY_BOX = (
    "position:fixed;left:10px;bottom:10px;z-index:5;max-width:24em;"
    "padding:8px 10px;border-radius:4px;background:rgba(255,255,255,.93);"
    "color:#222;font:13px/1.35 sans-serif;box-shadow:0 0 4px rgba(0,0,0,.35)"
)


def _colour_key(
    title: str, notes: Sequence[str], palette: list[list[int]], vmin: float, vmax: float
) -> str:
    """The box that says what a map page shows and what its colours mean."""
    # values_to_colors() runs evenly along the palette, as this ramp does
    ramp = ", ".join("rgb({}, {}, {})".format(*stop[:3]) for stop in palette)
    lines = "".join(f"<div>{html.escape(str(note))}</div>" for note in notes)
    return (
        f'<div id="pypath-map-key" style="{_KEY_BOX}">'
        f'<div style="font-weight:600">{html.escape(str(title))}</div>{lines}'
        f'<div style="height:10px;margin:6px 0 2px;'
        f'background:linear-gradient(to right, {ramp});"></div>'
        '<div style="display:flex;justify-content:space-between">'
        f"<span>{vmin:.3g}</span><span>{vmax:.3g}</span></div>"
        "</div>"
    )


def map_page(
    grid,
    layers: list[dict],
    *,
    title: str,
    notes: Sequence[str] = (),
    palette: list[list[int]],
    vmin: float,
    vmax: float,
) -> str:
    """An HTML page that shows *layers* on a map of its own, opened on *grid*.

    The page carries the cells and their colours, so it needs no app. It does
    need the web: the map library and the basemap are fetched when it opens.

    *title* and *notes* are written into a box in the map's corner with the
    colour ramp of *palette* between *vmin* and *vmax*. The box is this
    module's own, because shiny-deckgl puts a legend into an exported page
    only from 1.18.0 on.
    """
    options = {}
    bounds = grid_bounds(grid)
    if bounds is not None:
        options = {
            "bounds": bounds,
            "fitBoundsOptions": {"padding": MAP_FIT_PADDING, "maxZoom": 12},
        }
    widget = MapWidget(_MAP_PAGE_ID, tooltip=MAP_TOOLTIP, map_options=options)
    page = widget.to_html(layers, title=title)
    key = _colour_key(title, notes, palette, vmin, vmax)
    page, placed = re.subn(
        r"<body[^>]*>", lambda body: body.group(0) + "\n" + key, page, count=1
    )
    if not placed:
        logger.warning("The map page has no <body> tag: it goes without its key.")
    return page


def biomass_range(biomass) -> tuple[float, float]:
    """The colour range of a group's biomass map: nothing to its largest value.

    *biomass* is the group's biomass by time step and patch. The range is
    that of the whole run, so the colours of two time steps compare.
    """
    return 0.0, max(float(np.max(biomass)), 1e-10)


def biomass_map_page(grid, biomass, group_name: str, step: int) -> str:
    """A group's biomass at one time step of a run, as a :func:`map_page`.

    *biomass* is the group's biomass by time step and patch. The cells have
    the colours the animated map gives them at that time step.
    """
    biomass = np.asarray(biomass, dtype=float)
    last = biomass.shape[0] - 1
    step = min(max(int(step), 0), last)
    vmin, vmax = biomass_range(biomass)
    name = f"{group_name} biomass"
    layers = patch_value_layers(
        "biomass",
        grid,
        biomass[step],
        palette=BIOMASS_PALETTE,
        vmin=vmin,
        vmax=vmax,
        value_name=name,
    )
    return map_page(
        grid,
        layers,
        title=name,
        notes=[f"Time step {step} of {last}"],
        palette=BIOMASS_PALETTE,
        vmin=vmin,
        vmax=vmax,
    )


def map_file_name(what: str, step: int | None = None) -> str:
    """A file name for a map of *what*, at time step *step* when given."""
    plain = unicodedata.normalize("NFKD", str(what))
    plain = plain.encode("ascii", "ignore").decode("ascii").lower()
    stem = re.sub(r"[^a-z0-9]+", "_", plain).strip("_") or "map"
    return f"{stem}.html" if step is None else f"{stem}_t{int(step)}.html"


# --- a study area drawn on a map ---------------------------------------

_EARTH_RADIUS_KM = 6371.0


def drawn_polygon_geometry(drawn) -> dict | None:
    """The study area among a map's drawn features: the last polygon's geometry.

    *drawn* is the GeoJSON FeatureCollection a ``MapWidget`` reports through
    its ``drawn_features`` input, or None. A polygon needs three distinct
    corners (its ring repeats the first as the last).
    """
    features = (drawn or {}).get("features") or []
    for feature in reversed(features):
        geometry = (feature or {}).get("geometry") or {}
        if geometry.get("type") != "Polygon":
            continue
        rings = geometry.get("coordinates") or []
        if rings and len(rings[0]) >= 4:
            return geometry
    return None


def polygon_area_km2(geometry: dict) -> float:
    """Area of a GeoJSON polygon's outer ring on the sphere, in km².

    Longitude and latitude in degrees. Good to about half a percent, which
    is enough to tell the user how large the area they drew is.
    """
    ring = np.radians(np.asarray(geometry["coordinates"][0], dtype=float)[:, :2])
    lon, lat = ring[:, 0], ring[:, 1]
    lon_next, lat_next = np.roll(lon, -1), np.roll(lat, -1)
    # An edge takes the short way round: 179 E to 179 W is 2 degrees.
    step = (lon_next - lon + np.pi) % (2 * np.pi) - np.pi
    total = np.sum(step * (2 + np.sin(lat) + np.sin(lat_next)))
    return float(abs(total) * _EARTH_RADIUS_KM**2 / 2)


def study_area_layers(geometry: dict | None) -> list[dict]:
    """The study area's outline, for a map that shows one already chosen."""
    if geometry is None:
        return []
    return [
        geojson_layer(
            "study-area",
            {"type": "Feature", "properties": {}, "geometry": geometry},
            filled=True,
            stroked=True,
            getFillColor=_LIGHT_BLUE,
            getLineColor=_STEEL_BLUE,
            lineWidthMinPixels=2,
            pickable=False,
        )
    ]

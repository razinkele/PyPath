"""What the Ecospace wizard's worker threads run, and what may land.

The wizard's two EMODnet downloads and its one species lookup per group
wait for other servers. The page hands them to a worker thread
(``services.io_tasks.blocking_task``), so they read no input and show
nothing; the checks here decide whether a finished job still belongs to
what is on the page. This module imports no Shiny.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

__all__ = [
    "AreaData",
    "StageBoard",
    "area_data_is_current",
    "download_area_data",
    "grid_request",
    "made_for_area",
    "suggest_group_preferences",
    "suggestion_state",
    "suggestion_for",
    "suggestion_key",
]


class StageBoard:
    """Where a worker thread writes what it is doing, for the page to read.

    The thread calls only :meth:`post`; the event loop calls :meth:`read`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stage: tuple[str, float] = ("", 0.0)

    def post(self, message: str, progress: float) -> None:
        """Record the part of the work that starts now, and how far it is (%)."""
        with self._lock:
            self._stage = (message, float(progress))

    def read(self) -> tuple[str, float]:
        """The last ``(message, progress)`` posted; ``("", 0.0)`` before any."""
        with self._lock:
            return self._stage


@dataclass(frozen=True)
class AreaData:
    """A finished download, as the wizard's task returns it.

    Parameters
    ----------
    grid : EcospaceGrid
        The grid the data were put on.
    polygon : dict
        The study area (GeoJSON geometry) they were downloaded for.
    habitats : geopandas.GeoDataFrame
        The EUSeaMap habitat polygons of the area's bounding box.
    habitat_types : numpy.ndarray
        The EUNIS habitat type of each patch of ``grid``.
    depth : numpy.ndarray
        The depth of each patch of ``grid``.
    """

    grid: Any
    polygon: Any
    habitats: Any
    habitat_types: Any
    depth: Any


def download_area_data(
    polygon: dict, grid: Any, board: Optional[StageBoard] = None
) -> AreaData:
    """EMODnet seabed habitats and bathymetry for an area, on a grid's patches.

    Two downloads for the bounding box of ``polygon``. ``board``, when
    given, is told which of the two is under way.
    """
    from pypath.io.marine_data import (
        EMODnetBathymetryClient,
        EMODnetHabitatsClient,
        MarineDataCache,
    )
    from shapely.geometry import shape

    bbox = shape(polygon).bounds  # (minx, miny, maxx, maxy)
    cache = MarineDataCache()

    if board is not None:
        board.post("Downloading habitats", 20.0)
    habitat_client = EMODnetHabitatsClient(cache=cache)
    habitats = habitat_client.fetch_euseamap(bbox=bbox)
    habitat_types = habitat_client.rasterize_habitats(habitats, grid)

    if board is not None:
        board.post("Downloading bathymetry", 65.0)
    bathymetry_client = EMODnetBathymetryClient(cache=cache)
    raster, transform = bathymetry_client.fetch_depth(bbox=bbox)
    depth = bathymetry_client.sample_to_grid(raster, transform, grid)

    return AreaData(grid, polygon, habitats, habitat_types, depth)


def area_data_is_current(data: AreaData, polygon: Any, grid: Any) -> bool:
    """Whether a finished download is for the area and grid now on the page.

    The area can be redrawn and the grid remade while a download runs; its
    per-patch arrays then belong to a grid that is gone.
    """
    return data.grid is grid and polygon is not None and data.polygon == polygon


def suggestion_key(group_names, habitat_types) -> tuple[tuple, tuple]:
    """What a set of automatic preferences is for: the groups and the habitats."""
    return (
        tuple(str(name) for name in group_names),
        tuple(str(code) for code in habitat_types),
    )


def suggest_group_preferences(group_names, habitat_types) -> np.ndarray:
    """Automatic habitat preferences: one online lookup per group.

    Returns the matrix ``[n_groups, n_habitat_types]``; a group that is not
    found, or has no depth records, keeps the default.
    """
    from pypath.io.marine_data import HabitatPreferenceBuilder

    return HabitatPreferenceBuilder().suggest_preferences(
        list(group_names), list(habitat_types)
    )


def suggestion_for(suggested: Optional[tuple], key: tuple) -> Optional[np.ndarray]:
    """The finished automatic preferences for ``key``, or None without them.

    ``suggested`` is ``(key, matrix)`` of the last finished lookup, or None.
    Preferences looked up for other groups or other habitat types are not
    used.
    """
    if suggested is None or suggested[0] != key:
        return None
    return suggested[1]


def _area_key(polygon: Any) -> Optional[str]:
    """A study area as text that is equal for equal polygons."""
    if polygon is None:
        return None
    return json.dumps(polygon, sort_keys=True)


def grid_request(polygon: Any, grid_type: str, cell_size_km: float) -> tuple:
    """What a grid is made from: the area, the kind of cells and their size.

    Equal requests need one grid. The wizard keeps the request its grid was
    made for, so stepping back and forth does not replace the grid (and
    orphan what was downloaded for it), and another request does.
    """
    return (_area_key(polygon), str(grid_type), float(cell_size_km))


def made_for_area(request: Optional[tuple], polygon: Any) -> bool:
    """Whether the grid of ``request`` was made for the study area ``polygon``."""
    return (
        request is not None and polygon is not None and request[0] == _area_key(polygon)
    )


def suggestion_state(
    wanted: Optional[tuple], suggested: Optional[tuple], failed: Optional[tuple]
) -> str:
    """Where the automatic preferences for the key ``wanted`` stand.

    ``"idle"``: none are wanted (another preset, or no habitats yet).
    ``"ready"``: the lookups answered (``suggested`` is ``(key, matrix)``).
    ``"failed"``: they broke (``failed`` is ``(key, reason)``); nothing is
    kept as their answer, so they can be tried again.
    ``"pending"``: not here yet.
    """
    if wanted is None:
        return "idle"
    if suggestion_for(suggested, wanted) is not None:
        return "ready"
    if failed is not None and failed[0] == wanted:
        return "failed"
    return "pending"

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

from pypath_shiny.services.habitat_suggestions import DEFAULT_PREFERENCE

__all__ = [
    "AreaData",
    "LookupsUnavailable",
    "StageBoard",
    "area_data_is_current",
    "download_area_data",
    "grid_request",
    "lookup_can_be_retried",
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


def suggestion_key(group_names, habitat_types, living=None) -> tuple[tuple, ...]:
    """What a set of automatic preferences is for.

    The groups, the habitats, and which of the groups are looked up
    (``living``, one mark per group; all of them when it is not given). It
    is also what the lookups are started with (``suggest_group_preferences``).
    """
    names = tuple(str(name) for name in group_names)
    marks = (True,) * len(names) if living is None else tuple(bool(m) for m in living)
    return (names, tuple(str(code) for code in habitat_types), marks)


class LookupsUnavailable(RuntimeError):
    """The online lookups cannot be made on this installation.

    Another try ends the same way until what is missing is put right.
    """


def lookup_can_be_retried(error: BaseException) -> bool:
    """Whether trying failed lookups again could end otherwise.

    A service that gave no answer may give one next time; a library that is
    not installed will still not be there.
    """
    return not isinstance(error, LookupsUnavailable)


def suggest_group_preferences(group_names, habitat_types, living=None) -> np.ndarray:
    """Automatic habitat preferences: one online lookup per living group.

    ``living`` marks the groups to look up, one mark per group; without it
    every group is. Detritus and fleets are on a model's group list and are
    no species: nothing is asked about them.

    Returns the matrix ``[n_groups, n_habitat_types]``, a row for every
    group; a group that is not looked up, is not found, or has no depth
    records keeps the default.

    Raises
    ------
    LookupsUnavailable
        If a library the lookups need is not installed. It is checked here,
        before any lookup, so that the page says it in its own words with
        any pypath-ewe underneath: one that raises for it, and an earlier
        one that returned the defaults.
    pypath.io.biodata.APIConnectionError
        If a service gave no answer (from a pypath-ewe that reports it).
    """
    from pypath.io import biodata
    from pypath.io.marine_data import HabitatPreferenceBuilder

    missing = [
        library
        for library, installed in (
            ("requests", biodata.HAS_REQUESTS),
            ("pyworms", biodata.HAS_PYWORMS),
            ("pyobis", biodata.HAS_PYOBIS),
        )
        if not installed
    ]
    if missing:
        raise LookupsUnavailable(
            f"the species lookups need {' and '.join(missing)}, "
            "not installed on this server"
        )
    names = list(group_names)
    marks = np.ones(len(names), dtype=bool)
    if living is not None:
        marks = np.asarray(list(living), dtype=bool)
        if marks.shape != (len(names),):
            raise ValueError(
                f"{len(names)} groups and {marks.size} marks of which to look up"
            )
    prefs = np.full((len(names), len(habitat_types)), DEFAULT_PREFERENCE)
    asked = [name for name, mark in zip(names, marks) if mark]
    if not asked:
        return prefs
    try:
        prefs[marks] = HabitatPreferenceBuilder().suggest_preferences(
            asked, list(habitat_types)
        )
    except ImportError as error:  # a library the check above does not know of
        raise LookupsUnavailable(str(error)) from error
    return prefs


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
    ``"failed"``: they broke (``failed`` is ``(key, reason, whether another
    try may help)``; only its key is read here); nothing is kept as their
    answer, so they can be tried again.
    ``"pending"``: not here yet.
    """
    if wanted is None:
        return "idle"
    if suggestion_for(suggested, wanted) is not None:
        return "ready"
    if failed is not None and failed[0] == wanted:
        return "failed"
    return "pending"

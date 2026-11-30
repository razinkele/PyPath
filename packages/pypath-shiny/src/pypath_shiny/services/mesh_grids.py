"""SHYFEM meshes for the Ecospace page: what an uploaded ``.grd`` holds, and
the grid built from it.

A ``.grd`` file names no coordinate system. The page shows what was read
(units as detected, area, depth) before a grid is made, and a mesh in metres
needs an EPSG code: the maps are drawn in longitude and latitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pypath.io.shyfem import ShyfemMesh, read_grd
from pypath.spatial import EcospaceGrid
from pypath.spatial.mesh import mesh_units

__all__ = [
    "MAX_MESH_BYTES",
    "MAX_MESH_ELEMENTS",
    "MeshSummary",
    "build_mesh_grid",
    "estimated_run_seconds",
    "mesh_crs",
    "read_uploaded_mesh",
    "summarise_mesh",
]

# Limits on an uploaded mesh. The largest SHYFEM grids in use have a few
# hundred thousand elements and take some tens of MB as text; a spatial run
# on more patches than this would not finish in the app anyway.
MAX_MESH_BYTES = 64 * 1024 * 1024
MAX_MESH_ELEMENTS = 500_000

# Seconds of a spatial run on the server, compiled Ecospace (pypath-ewe
# 1.26.4, measured 2026-11-30 on 5 to 45 groups, 29 to 2,027 patches). Per
# patch and RK4 sub-step a month, a part that grows with the groups and
# faster than linearly (the links): _K0 + _K1 g + _K2 g^2; and per month a
# part that does not depend on the patches (_M0 + _M1 g), which is most of a
# run on a few dozen boxes. The estimate is at most half above each run it
# was fitted to (test_mesh_grids) and never below one.
_K0 = 2.6e-7
_K1 = 5.2e-7
_K2 = 1.13e-8
_M0 = 4.5e-4
_M1 = 1.0e-5
# Under the Rpath rule, which has no groups to solve at equilibrium in every
# stage, a sub-step costs less: its 4 sub-steps took 3.1 times the EwE rule's
# one.
_RPATH_RULE_SUBSTEP_COST = 0.78

UNIT_LABELS = {"degrees": "degrees (longitude, latitude)", "m": "metres", "km": "km"}


@dataclass
class MeshSummary:
    """What a ``.grd`` file holds, for the user to check before making a grid."""

    n_nodes: int
    n_elements: int
    n_types: int
    units: str  # "degrees", "m" or "km": as named, or as detected
    detected_units: str
    area_km2: float
    depth_min: Optional[float]
    depth_max: Optional[float]
    x_range: tuple[float, float]
    y_range: tuple[float, float]


def mesh_crs(units: str, epsg: Optional[str]) -> Optional[str]:
    """The coordinate system to build the grid with, or None for degrees.

    Raises ValueError for a mesh in metres or km without a usable EPSG code.
    """
    if units == "degrees":
        return None
    text = str(epsg or "").strip().upper().replace("EPSG:", "").strip()
    if not text.isdigit():
        raise ValueError(
            "This mesh is in metres or km. Enter the EPSG code of its "
            "coordinate system (for example 32634 for UTM zone 34N), so the "
            "map can place it."
        )
    return f"EPSG:{int(text)}"


def read_uploaded_mesh(path) -> ShyfemMesh:
    """Read an uploaded ``.grd``, refusing one that is too large to use.

    Raises ValueError for a file over ``MAX_MESH_BYTES``, a mesh over
    ``MAX_MESH_ELEMENTS`` elements, or a file ``read_grd`` cannot read.
    """
    import os

    size = os.path.getsize(path)
    if size > MAX_MESH_BYTES:
        raise ValueError(
            f"the file is {size / 1e6:,.0f} MB; meshes of up to "
            f"{MAX_MESH_BYTES / 1e6:,.0f} MB are read"
        )
    mesh = read_grd(path)
    if mesh.n_elements > MAX_MESH_ELEMENTS:
        raise ValueError(
            f"the mesh has {mesh.n_elements:,} elements; up to "
            f"{MAX_MESH_ELEMENTS:,} are read"
        )
    return mesh


def summarise_mesh(mesh: ShyfemMesh, units: str = "auto") -> MeshSummary:
    """Counts, units, area and depth range of a mesh."""
    detected = mesh_units(mesh.xy)
    used = detected if units == "auto" else units
    grid = EcospaceGrid.from_shyfem_grd(mesh, patches="type", units=used)
    depth = (
        grid.cell_metadata["depth"].to_numpy(dtype=float)
        if "depth" in grid.cell_metadata
        else np.array([np.nan])
    )
    known = np.isfinite(depth)
    return MeshSummary(
        n_nodes=mesh.n_nodes,
        n_elements=mesh.n_elements,
        n_types=int(len(np.unique(mesh.element_type))),
        units=used,
        detected_units=detected,
        area_km2=float(grid.patch_areas.sum()),
        depth_min=float(depth[known].min()) if known.any() else None,
        depth_max=float(depth[known].max()) if known.any() else None,
        x_range=(float(mesh.xy[:, 0].min()), float(mesh.xy[:, 0].max())),
        y_range=(float(mesh.xy[:, 1].min()), float(mesh.xy[:, 1].max())),
    )


def build_mesh_grid(
    path_or_mesh,
    patches: str = "type",
    units: str = "auto",
    epsg: Optional[str] = None,
) -> EcospaceGrid:
    """The Ecospace grid of an uploaded mesh, with polygons for the maps.

    ``patches`` is "type" (one patch per element type, the boxes of a SHYFEM
    box model) or "element". Raises ValueError when the mesh is in metres or
    km and no EPSG code is given.
    """
    mesh = (
        path_or_mesh
        if isinstance(path_or_mesh, ShyfemMesh)
        else read_uploaded_mesh(path_or_mesh)
    )
    used = mesh_units(mesh.xy) if units == "auto" else units
    return EcospaceGrid.from_shyfem_grd(
        mesh, patches=patches, units=used, crs=mesh_crs(used, epsg), geometry=True
    )


def estimated_run_seconds(
    n_patches: int,
    n_groups: int,
    years: float,
    substeps: int = 1,
    fast_equilibrium: bool = True,
) -> float:
    """A rough run time of a spatial simulation on this many patches.

    ``substeps`` are the scenario's RK4 sub-steps a month (``RK4_STEPS``: 1
    under the EwE rule, 4 under the Rpath rule, more when fast groups are
    integrated) and ``fast_equilibrium`` whether it solves fast groups at
    equilibrium (``RK4_FAST_EQUILIBRIUM``, the EwE rule). The defaults are a
    model under the EwE rule.
    """
    g = float(n_groups)
    per_patch_substep = _K0 + _K1 * g + _K2 * g * g
    per_month = _M0 + _M1 * g
    substep_cost = 1.0 if fast_equilibrium else _RPATH_RULE_SUBSTEP_COST
    substep_cost *= max(int(substeps), 1)
    return 12.0 * years * (per_month + n_patches * per_patch_substep * substep_cost)

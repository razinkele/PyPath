"""
GIS utilities for ECOSPACE spatial grids.

Functions for loading spatial grids from shapefiles/GeoJSON and creating
regular grids for testing.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from pypath.spatial.ecospace_params import EcospaceGrid
import scipy.sparse

# Optional GIS support
try:
    import geopandas as gpd
    from shapely.geometry import Polygon

    _GIS_AVAILABLE = True
except ImportError:
    _GIS_AVAILABLE = False
    gpd = None
    Polygon = None

logger = logging.getLogger(__name__)


def load_spatial_grid(
    filepath: str,
    id_field: str = "id",
    area_field: Optional[str] = None,
    crs: Optional[str] = None,
) -> "EcospaceGrid":
    """Load spatial grid from shapefile or GeoJSON.

    Parameters
    ----------
    filepath : str
        Path to .shp, .geojson, or .gpkg file
    id_field : str
        Field containing unique patch IDs
    area_field : str, optional
        Field with pre-computed areas in km²
        If None, calculates from geometry
    crs : str, optional
        Force coordinate reference system (e.g., "EPSG:4326")

    Returns
    -------
    EcospaceGrid

    Raises
    ------
    ImportError
        If geopandas is not installed
    FileNotFoundError
        If filepath does not exist
    ValueError
        If required fields are missing
    """
    if not _GIS_AVAILABLE:
        raise ImportError(
            "geopandas is required for shapefile support. "
            "Install with: pip install geopandas shapely rtree"
        )

    # Import here to avoid circular imports
    from pypath.spatial.connectivity import build_adjacency_from_gdf
    from pypath.spatial.ecospace_params import EcospaceGrid

    # Load GeoDataFrame
    gdf = gpd.read_file(filepath)

    # Force CRS if specified
    if crs is not None:
        gdf = gdf.to_crs(crs)

    # Check for required fields
    if id_field not in gdf.columns:
        raise ValueError(
            f"Field '{id_field}' not found in shapefile. Available: {list(gdf.columns)}"
        )

    n_patches = len(gdf)
    patch_ids = gdf[id_field].values

    # Calculate areas if not provided
    if area_field is None:
        # Project to equal-area CRS for accurate area calculation
        # EPSG:3857 (Web Mercator) is reasonable for most applications
        # For global datasets, use appropriate equal-area projection
        gdf_area = gdf.to_crs("EPSG:3857")  # Units: meters
        areas_m2 = gdf_area.geometry.area
        patch_areas = areas_m2 / 1e6  # Convert to km²
    else:
        if area_field not in gdf.columns:
            raise ValueError(
                f"Area field '{area_field}' not found. Available: {list(gdf.columns)}"
            )
        patch_areas = gdf[area_field].values

    # Calculate centroids
    centroids = gdf.geometry.centroid
    patch_centroids = np.array([[c.x, c.y] for c in centroids])

    # Build adjacency matrix
    adjacency, edge_metadata = build_adjacency_from_gdf(gdf)

    return EcospaceGrid(
        n_patches=n_patches,
        patch_ids=patch_ids,
        patch_areas=patch_areas,
        patch_centroids=patch_centroids,
        adjacency_matrix=adjacency,
        edge_lengths=edge_metadata["border_lengths"],
        crs=gdf.crs.to_string() if gdf.crs else "EPSG:4326",
        geometry=gdf,
    )


#: kilometres to a degree of latitude, and to one of longitude at the equator
KM_PER_DEGREE = 111.0


def create_regular_grid(
    bounds: Tuple[float, float, float, float],
    nx: int,
    ny: int,
    *,
    planar: bool = False,
) -> "EcospaceGrid":
    """Create a regular rectangular grid of equal cells.

    By default the bounds are longitude and latitude. A degree of latitude
    is 111 km and a degree of longitude 111 km x the cosine of the grid's
    middle latitude, so the cells are as wide on the grid as on the ground
    (at 55 N a degree of longitude is 64 km). The one scale for the whole
    grid keeps its cells equal; over a few degrees of latitude it is within
    a few percent of each row's own. The grid carries its centroids on that
    plane in km (``centroid_km``), which is what dispersal, the connectivity
    matrices and effort by distance from port measure with.

    ``planar=True`` is a lattice that stands for no place: a unit of the
    bounds is 111 km both ways, wherever they lie. It is what this function
    built for every grid before, also for one given real coordinates.
    Bounds that cannot be latitudes (beyond -90 to 90) are refused unless
    the lattice is asked for.

    Parameters
    ----------
    bounds : Tuple[float, float, float, float]
        (min_lon, min_lat, max_lon, max_lat)
    nx : int
        Number of grid cells in x direction
    ny : int
        Number of grid cells in y direction
    planar : bool
        Count 111 km to a unit both ways (a schematic lattice) instead of
        reading the bounds as longitude and latitude

    Returns
    -------
    EcospaceGrid
        Patches are numbered row by row from the south-west corner;
        ``patch_centroids`` are in the units of the bounds.
    """
    # Import here to avoid circular imports
    from pypath.spatial.ecospace_params import EcospaceGrid

    min_lon, min_lat, max_lon, max_lat = bounds
    if not planar and not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
        raise ValueError(
            f"bounds {tuple(bounds)} are read as (min_lon, min_lat, max_lon, "
            f"max_lat), and {min_lat} to {max_lat} are not latitudes. For a "
            "lattice that stands for no place pass planar=True."
        )

    # Grid spacing, in the units of the bounds and in km
    dx = (max_lon - min_lon) / nx
    dy = (max_lat - min_lat) / ny
    if planar:
        km_x = km_y = KM_PER_DEGREE
    else:
        km_y = KM_PER_DEGREE
        km_x = KM_PER_DEGREE * float(np.cos(np.radians(0.5 * (min_lat + max_lat))))

    # Create grid cells
    n_patches = nx * ny
    patch_ids = np.arange(n_patches)
    if planar:
        patch_areas = np.full(n_patches, dx * dy * 111 * 111)
    else:
        patch_areas = np.full(n_patches, (dx * km_x) * (dy * km_y))
    patch_centroids = np.zeros((n_patches, 2))

    # Build adjacency matrix for regular grid
    # Patches are indexed row-major: patch_idx = iy * nx + ix
    rows = []
    cols = []
    edge_lengths = {}

    for iy in range(ny):
        for ix in range(nx):
            patch_idx = iy * nx + ix

            # Calculate centroid
            lon = min_lon + (ix + 0.5) * dx
            lat = min_lat + (iy + 0.5) * dy
            patch_centroids[patch_idx] = [lon, lat]

            # Add neighbors (rook adjacency: 4-connected)
            # Right neighbor: the shared border is a cell's height
            if ix < nx - 1:
                neighbor_idx = iy * nx + (ix + 1)
                rows.extend([patch_idx, neighbor_idx])
                cols.extend([neighbor_idx, patch_idx])
                edge_key = (min(patch_idx, neighbor_idx), max(patch_idx, neighbor_idx))
                edge_lengths[edge_key] = dy * km_y

            # Top neighbor: the shared border is a cell's width
            if iy < ny - 1:
                neighbor_idx = (iy + 1) * nx + ix
                rows.extend([patch_idx, neighbor_idx])
                cols.extend([neighbor_idx, patch_idx])
                edge_key = (min(patch_idx, neighbor_idx), max(patch_idx, neighbor_idx))
                edge_lengths[edge_key] = dx * km_x

    # Create sparse adjacency matrix
    data = np.ones(len(rows))
    adjacency_matrix = scipy.sparse.csr_matrix(
        (data, (rows, cols)), shape=(n_patches, n_patches)
    )

    # A lattice has no plane of its own: its centroids are read as degrees
    # at 111 km each, as before. A geographic grid says where its cells are
    # in km, from its south-west corner.
    centroid_km = None
    if not planar:
        centroid_km = (patch_centroids - np.array([min_lon, min_lat])) * np.array(
            [km_x, km_y]
        )

    return EcospaceGrid(
        n_patches=n_patches,
        patch_ids=patch_ids,
        patch_areas=patch_areas,
        patch_centroids=patch_centroids,
        adjacency_matrix=adjacency_matrix,
        edge_lengths=edge_lengths,
        crs="EPSG:4326",
        geometry=None,
        centroid_km=centroid_km,
    )


def create_1d_grid(n_patches: int, spacing: float = 1.0) -> "EcospaceGrid":
    """Create 1D chain of patches for testing.

    Each patch is 1 km2 and shares a 1 km border with its neighbours. The
    centroids are in kilometres along the chain, and the grid says so
    (``centroid_km``): a grid that does not is read as degrees, at 111 km
    each.

    Parameters
    ----------
    n_patches : int
        Number of patches
    spacing : float
        Distance between patch centers (km)

    Returns
    -------
    EcospaceGrid
    """
    # Import here to avoid circular imports
    from pypath.spatial.ecospace_params import EcospaceGrid

    patch_ids = np.arange(n_patches)
    patch_areas = np.ones(n_patches)  # 1 km² each
    patch_centroids = np.column_stack(
        [
            np.arange(n_patches) * spacing,  # x coordinates
            np.zeros(n_patches),  # y coordinates (all at y=0)
        ]
    )

    # Build adjacency for 1D chain
    rows = []
    cols = []
    edge_lengths = {}

    for i in range(n_patches - 1):
        rows.extend([i, i + 1])
        cols.extend([i + 1, i])
        edge_lengths[(i, i + 1)] = 1.0  # Unit border length

    # Create sparse adjacency matrix
    data = np.ones(len(rows))
    adjacency_matrix = scipy.sparse.csr_matrix(
        (data, (rows, cols)), shape=(n_patches, n_patches)
    )

    return EcospaceGrid(
        n_patches=n_patches,
        patch_ids=patch_ids,
        patch_areas=patch_areas,
        patch_centroids=patch_centroids,
        adjacency_matrix=adjacency_matrix,
        edge_lengths=edge_lengths,
        crs="EPSG:4326",
        geometry=None,
        centroid_km=patch_centroids.copy(),
    )

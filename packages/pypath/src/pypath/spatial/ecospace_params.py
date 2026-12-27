"""
ECOSPACE spatial parameter data structures.

This module defines the core data structures for spatial-temporal ecosystem modeling:
- EcospaceGrid: Spatial grid configuration (irregular polygons)
- EcospaceParams: Spatial parameters (habitat, dispersal, external flux)
- SpatialState: Extended state for spatial simulation
- ExternalFluxTimeseries: External flux data from ocean models
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import numpy as np
import scipy.sparse

# Optional GIS support
try:
    import geopandas as gpd

    _GIS_AVAILABLE = True
except ImportError:
    _GIS_AVAILABLE = False
    gpd = None

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class EcospaceGrid:
    """Spatial grid configuration using irregular polygons.

    Attributes
    ----------
    n_patches : int
        Number of spatial patches/cells
    patch_ids : np.ndarray
        Unique identifiers for each patch [n_patches]
    patch_areas : np.ndarray
        Area of each patch in km² [n_patches]
    patch_centroids : np.ndarray
        (lon, lat) coordinates of patch centroids [n_patches, 2]
    adjacency_matrix : scipy.sparse.csr_matrix
        Sparse adjacency matrix [n_patches, n_patches]
        1 if patches share border, 0 otherwise
    edge_lengths : Dict[Tuple[int, int], float]
        Border lengths (km) for adjacent patch pairs
    crs : str
        Coordinate reference system (default: "EPSG:4326")
    geometry : Optional[gpd.GeoDataFrame]
        GeoDataFrame with polygon geometries (if available)
    """

    n_patches: int
    patch_ids: np.ndarray
    patch_areas: np.ndarray
    patch_centroids: np.ndarray
    adjacency_matrix: scipy.sparse.csr_matrix
    edge_lengths: Dict[Tuple[int, int], float]
    crs: str = "EPSG:4326"
    geometry: Optional[object] = None  # gpd.GeoDataFrame when available
    cell_metadata: Optional["pd.DataFrame"] = (
        None  # row/col/depth/habitat_type_id per patch
    )
    # Centroids on a plane in km [n_patches, 2]. When given, distances between
    # patches are taken from it instead of patch_centroids in degrees x 111.
    centroid_km: Optional[np.ndarray] = None
    # Distance in km between neighbouring patches, keyed (i, j) both ways.
    # When given, movement between neighbours uses it (a mesh grid measures
    # through the shared sides, which stays positive for nested zones).
    edge_distances: Optional[Dict[Tuple[int, int], float]] = None

    def __post_init__(self):
        """Validate grid data."""
        # Check dimensions
        if len(self.patch_ids) != self.n_patches:
            raise ValueError(
                f"patch_ids length ({len(self.patch_ids)}) != n_patches ({self.n_patches})"
            )
        if len(self.patch_areas) != self.n_patches:
            raise ValueError(
                f"patch_areas length ({len(self.patch_areas)}) != n_patches ({self.n_patches})"
            )
        if self.patch_centroids.shape != (self.n_patches, 2):
            raise ValueError(
                f"patch_centroids shape {self.patch_centroids.shape} != ({self.n_patches}, 2)"
            )
        if self.adjacency_matrix.shape != (self.n_patches, self.n_patches):
            raise ValueError(
                f"adjacency_matrix shape {self.adjacency_matrix.shape} != ({self.n_patches}, {self.n_patches})"
            )

        # Check that all areas are positive
        if np.any(self.patch_areas <= 0):
            raise ValueError("All patch areas must be positive")

        if self.centroid_km is not None:
            self.centroid_km = np.asarray(self.centroid_km, dtype=float)
            if self.centroid_km.shape != (self.n_patches, 2):
                raise ValueError(
                    f"centroid_km shape {self.centroid_km.shape} != ({self.n_patches}, 2)"
                )

        # Check that adjacency matrix is symmetric (sparse-safe)
        # Avoid densifying large adjacency matrices which can OOM; instead
        # check that (A - A.T) has no non-zero entries.
        diff = self.adjacency_matrix - self.adjacency_matrix.T
        if diff.nnz != 0:
            raise ValueError("Adjacency matrix must be symmetric")

    @classmethod
    def from_shapefile(
        cls,
        filepath: str,
        id_field: str = "id",
        area_field: Optional[str] = None,
        crs: Optional[str] = None,
    ) -> EcospaceGrid:
        """Create grid from shapefile or GeoJSON.

        Parameters
        ----------
        filepath : str
            Path to .shp, .geojson, or .gpkg file
        id_field : str
            Field containing unique patch IDs (default: "id")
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
        """
        if not _GIS_AVAILABLE:
            raise ImportError(
                "geopandas is required for shapefile support. "
                "Install with: pip install geopandas shapely rtree"
            )

        # Import here to avoid requiring geopandas if not using shapefiles
        from pypath.spatial.gis_utils import load_spatial_grid

        return load_spatial_grid(filepath, id_field, area_field, crs)

    @classmethod
    def from_shyfem_grd(
        cls,
        path,
        patches="element",
        *,
        units: str = "auto",
        crs: Optional[str] = None,
        geometry: bool = False,
    ) -> EcospaceGrid:
        """Create a grid from a SHYFEM finite-element mesh (``.grd``).

        ``pypath.spatial.mesh`` says how areas, borders and depth are made.

        Parameters
        ----------
        path : str, Path or pypath.io.shyfem.ShyfemMesh
            The ``.grd`` file or a mesh already read.
        patches : {"element", "type"} or np.ndarray
            One patch per element, one per element type (the box number of
            a SHYFEM box model), or a zone id per element.
        units : {"auto", "degrees", "m", "km"}
            Units of the file's coordinates; "auto" takes degrees when every
            coordinate can be a longitude and latitude.
        crs : str, optional
            Coordinate system to record on the grid.
        geometry : bool
            Also build the patch polygons (needs geopandas).
        """
        from pypath.spatial.mesh import grid_from_shyfem_grd

        return grid_from_shyfem_grd(
            path, patches, units=units, crs=crs, geometry=geometry
        )

    @classmethod
    def from_regular_grid(
        cls,
        bounds: Tuple[float, float, float, float],
        nx: int,
        ny: int,
        *,
        planar: bool = False,
    ) -> EcospaceGrid:
        """Create a regular rectangular grid of equal cells.

        See :func:`pypath.spatial.gis_utils.create_regular_grid`.

        Parameters
        ----------
        bounds : Tuple[float, float, float, float]
            (min_lon, min_lat, max_lon, max_lat)
        nx : int
            Number of grid cells in x direction
        ny : int
            Number of grid cells in y direction
        planar : bool
            Count 111 km to a unit both ways (a schematic lattice) instead
            of reading the bounds as longitude and latitude

        Returns
        -------
        EcospaceGrid
        """
        from pypath.spatial.gis_utils import create_regular_grid

        return create_regular_grid(bounds, nx, ny, planar=planar)

    def get_neighbors(self, patch_idx: int) -> np.ndarray:
        """Get indices of neighboring patches.

        Parameters
        ----------
        patch_idx : int
            Index of patch

        Returns
        -------
        np.ndarray
            Indices of neighboring patches
        """
        return self.adjacency_matrix[patch_idx].nonzero()[1]

    def get_edge_length(self, patch_i: int, patch_j: int) -> float:
        """Get border length between two patches.

        Parameters
        ----------
        patch_i, patch_j : int
            Patch indices

        Returns
        -------
        float
            Border length in km (0 if not adjacent)
        """
        key = (min(patch_i, patch_j), max(patch_i, patch_j))
        return self.edge_lengths.get(key, 0.0)


@dataclass
class ExternalFluxTimeseries:
    """Externally generated flux timeseries from ocean models.

    Allows users to provide pre-computed transport between patches from:
    - Ocean circulation models (ROMS, MITgcm, HYCOM)
    - Particle tracking systems (Ichthyop, OpenDrift, Parcels)
    - Connectivity matrices (genetic data, telemetry, mark-recapture)

    Attributes
    ----------
    flux_data : Union[np.ndarray, scipy.sparse.csr_matrix]
        Flux timeseries with shape:
        - [n_timesteps, n_groups, n_patches, n_patches] for full format
        - Sparse format supported for memory efficiency
        flux_data[t, g, p, q] = flux from patch p to patch q for group g at time t
    times : np.ndarray
        Time points (in years) corresponding to flux_data [n_timesteps]
    group_indices : np.ndarray
        Which groups have external flux [n_groups_with_flux]
        Groups not in this list will use model-calculated dispersal
    interpolate : bool
        Whether to use temporal interpolation (default: True)
    format : str
        Data format: "flux_matrix" or "connectivity_matrix"
        - "flux_matrix": Direct flux values (biomass/time)
        - "connectivity_matrix": Proportions (0-1) scaled by biomass
    validated : bool
        Whether flux conservation has been validated
    """

    flux_data: Union[np.ndarray, scipy.sparse.csr_matrix]
    times: np.ndarray
    group_indices: np.ndarray
    interpolate: bool = True
    format: str = "flux_matrix"
    validated: bool = False

    def __post_init__(self):
        """Validate external flux data."""
        # Check that times are sorted
        if not np.all(np.diff(self.times) > 0):
            raise ValueError("times must be strictly increasing")

        # Check format
        if self.format not in ["flux_matrix", "connectivity_matrix"]:
            raise ValueError(
                f"format must be 'flux_matrix' or 'connectivity_matrix', got '{self.format}'"
            )

        # Validate dimensions
        if isinstance(self.flux_data, np.ndarray):
            if self.flux_data.ndim != 4:
                raise ValueError(
                    f"flux_data must be 4D [time, group, patch, patch], got {self.flux_data.ndim}D"
                )
            if self.flux_data.shape[0] != len(self.times):
                raise ValueError(
                    f"flux_data time dimension ({self.flux_data.shape[0]}) != len(times) ({len(self.times)})"
                )

    def get_flux_at_time(self, t: float, group_idx: int) -> np.ndarray:
        """Get flux matrix at given time for group.

        Parameters
        ----------
        t : float
            Simulation time (years)
        group_idx : int
            Group index

        Returns
        -------
        np.ndarray
            Flux matrix [n_patches, n_patches]
            flux[p, q] = flux from patch p to patch q
        """
        # Find group in external flux data
        group_position = np.where(self.group_indices == group_idx)[0]
        if len(group_position) == 0:
            raise ValueError(f"Group {group_idx} not found in external flux")
        group_pos = group_position[0]

        # Get flux at time t (with interpolation if enabled)
        if self.interpolate:
            # Linear interpolation between timesteps
            if t <= self.times[0]:
                time_idx = 0
                flux_matrix = self.flux_data[0, group_pos]
            elif t >= self.times[-1]:
                time_idx = len(self.times) - 1
                flux_matrix = self.flux_data[-1, group_pos]
            else:
                # Find bracketing times
                idx_after = np.searchsorted(self.times, t)
                idx_before = idx_after - 1

                # Interpolation weight
                t_before = self.times[idx_before]
                t_after = self.times[idx_after]
                weight = (t - t_before) / (t_after - t_before)

                # Linear interpolation
                flux_before = self.flux_data[idx_before, group_pos]
                flux_after = self.flux_data[idx_after, group_pos]
                flux_matrix = (1 - weight) * flux_before + weight * flux_after
        else:
            # Nearest neighbor (no interpolation)
            time_idx = np.argmin(np.abs(self.times - t))
            flux_matrix = self.flux_data[time_idx, group_pos]

        # Convert to dense if sparse
        if scipy.sparse.issparse(flux_matrix):
            flux_matrix = flux_matrix.toarray()

        return flux_matrix

    @classmethod
    def from_netcdf(
        cls,
        filepath: str,
        time_var: str = "time",
        flux_var: str = "flux",
        group_mapping: Optional[Dict[str, int]] = None,
    ) -> ExternalFluxTimeseries:
        """Load external flux from NetCDF file.

        Parameters
        ----------
        filepath : str
            Path to NetCDF file
        time_var : str
            Name of time variable
        flux_var : str
            Name of flux variable
        group_mapping : dict, optional
            Map species names to group indices

        Returns
        -------
        ExternalFluxTimeseries
        """
        from pypath.spatial.external_flux import load_external_flux_from_netcdf

        return load_external_flux_from_netcdf(
            filepath, time_var, flux_var, group_mapping
        )


@dataclass
class EcospaceParams:
    """Spatial parameters for ECOSPACE simulation.

    This extends the standard Ecosim parameters with spatial components.
    If ecospace=None in RsimScenario, simulation runs as non-spatial.

    Per-group arrays have one row per Ecosim group: n_groups is the
    scenario's NUM_GROUPS (living, detritus and fleets), and row g - 1 is
    Ecosim group g. Unlike the state arrays they have no "Outside" row.
    ``rsim_run_spatial`` rejects fewer rows and warns about more.

    Attributes
    ----------
    grid : EcospaceGrid
        Spatial grid configuration
    habitat_preference : np.ndarray
        Habitat preference/suitability [n_groups, n_patches]
        Values 0-1 where 1 = optimal habitat
    habitat_capacity : np.ndarray
        Habitat capacity multiplier [n_groups, n_patches]
        Affects local carrying capacity (1.0 = no effect)
    dispersal_rate : np.ndarray
        Dispersal rate per year [n_groups]; 0 = no dispersal. Between
        neighbours, diffusion moves rate x density difference x mean patch
        area x border / distance per year (``dispersal.diffusion_flux``): on
        a regular grid, rate x (B_p - B_q). ``read_ecospace`` sets EwE's
        movement rate Mrate = Mvel / (3.14159 x CellLength).
    advection_enabled : np.ndarray
        Enable habitat-directed movement [n_groups], boolean
    gravity_strength : np.ndarray
        Strength of biomass-weighted movement [n_groups]
        0 = no gravity effect
    external_flux : Optional[ExternalFluxTimeseries]
        Externally provided flux (e.g., from ocean models)
        If provided for a group, overrides model-calculated dispersal
    water_transport : Optional[WaterTransport]
        Monthly water flows between zones (a hydrodynamic box model's) and
        the groups they carry; see ``pypath.spatial.transport``
    monthly_capacity : Optional[MonthlyCapacity]
        A habitat capacity for every month for chosen groups, acting on the
        local dynamics and, with its ``movement=True``, on movement between
        patches; see ``pypath.spatial.monthly_capacity``
    relative_pp : Optional[np.ndarray]
        Relative primary production of each patch [n_patches], not
        negative: EwE's relative primary production map (``RelPP``). Only
        its pattern matters; a run divides it by its area-weighted mean, so
        the map as a whole holds the nutrient Ecopath's does. In a patch
        the total nutrient is the map-wide total times the patch's value
        (``cSpaceSolver.vb`` 570, 860), and the producers' production
        follows the free nutrient, at most doubling: with nearly all the
        nutrient free (EwE's default) a value s scales production by
        2s / (1 + s). The nutrient is kept, the production is not: that
        response bends, so a map that varies leaves the producers' total
        below Ecopath's (cells of 1, 0.6 and 0.2: about 0.87). The same
        pattern as a habitat capacity, which caps their production, cuts
        it further (about 0.67; see the parity register, B-prod and
        B-relpp). It needs the EwE rule's nutrient limitation and applies
        to every producer. None (default): no map, as a map of 1
        everywhere.
    environmental_drivers : Optional[object]
        Time-varying environmental drivers (EnvironmentalDrivers instance).
        A run does not evaluate them: make a capacity from them with
        ``capacity_from_layers`` (one map) or ``MonthlyCapacity.from_layers``
        (a map per month)
    new_multi_stanza : bool
        Distribute multi-stanza groups as EwE's NewMultiStanza model
        (Ecospace ModelType 2, EwE's default for a new scenario): each life
        stage keeps a population index per patch and its map-wide total is
        spread by it (``pypath.spatial.stanza_space``). False spreads each
        stage's total by the patches' current shares of it.
        ``read_ecospace`` sets it from the scenario's ModelType.
    detritus_pass_on : bool
        Pass detritus from one detritus pool to another in each patch, as
        Ecosim does (DetPassedProp x B x DF under the EwE rule, the pool's
        detritus links under Rpath's). False (the default) follows EwE
        6.7.144's Ecospace, where no pool receives anything from another
        (cSpaceSolver.vb 1519-1526); a donor still loses its share in the
        export rate taken from Ecosim. With False a uniform map differs from
        Ecosim for a model whose detritus pools pass to each other.
    """

    grid: EcospaceGrid
    habitat_preference: np.ndarray
    habitat_capacity: np.ndarray
    dispersal_rate: np.ndarray
    advection_enabled: np.ndarray
    gravity_strength: np.ndarray
    external_flux: Optional[ExternalFluxTimeseries] = None
    environmental_drivers: Optional[object] = (
        None  # EnvironmentalDrivers when available
    )
    new_multi_stanza: bool = True
    detritus_pass_on: bool = False
    # Water flows between zones carrying chosen groups (WaterTransport of
    # pypath.spatial.transport), applied implicitly once a month. Last, so that
    # positional arguments keep their places.
    water_transport: Optional[object] = None
    # A capacity per month for chosen groups (MonthlyCapacity of
    # pypath.spatial.monthly_capacity): the month's feeding efficiency per
    # patch; habitat_capacity stays the base map.
    monthly_capacity: Optional[object] = None
    # EwE's relative primary production map (RelPP), per patch; a run divides
    # it by its area-weighted mean and scales each patch's total nutrient.
    relative_pp: Optional[np.ndarray] = None

    def with_group_rows(self, n_groups: int) -> "EcospaceParams":
        """A copy with one row per Ecosim group, fleets included.

        A run needs a row for every group of the scenario: living, detritus
        and fleets (``rsim_run_spatial``). A configuration read for the
        living and detritus groups only (``pypath.io.ewemdb.read_ecospace``)
        is short of the fleets' rows; they are added here as groups that
        live everywhere and do not move (preference and capacity 1, no
        dispersal). With ``n_groups`` rows already, ``self`` is returned.

        Raises
        ------
        ValueError
            If there are more rows than ``n_groups``.
        """
        rows = int(np.shape(self.habitat_preference)[0])
        n_groups = int(n_groups)
        if rows == n_groups:
            return self
        if rows > n_groups:
            raise ValueError(
                f"the configuration has {rows} group rows, more than the "
                f"{n_groups} groups asked for"
            )
        import dataclasses

        extra, n_patches = n_groups - rows, self.grid.n_patches
        ones = np.ones((extra, n_patches))
        return dataclasses.replace(
            self,
            habitat_preference=np.vstack([self.habitat_preference, ones]),
            habitat_capacity=np.vstack([self.habitat_capacity, ones]),
            dispersal_rate=np.concatenate([self.dispersal_rate, np.zeros(extra)]),
            advection_enabled=np.concatenate(
                [self.advection_enabled, np.zeros(extra, dtype=bool)]
            ),
            gravity_strength=np.concatenate([self.gravity_strength, np.zeros(extra)]),
        )

    def __post_init__(self):
        """Validate spatial parameters."""
        n_patches = self.grid.n_patches

        # Infer n_groups from habitat_preference
        if self.habitat_preference.ndim != 2:
            raise ValueError(
                f"habitat_preference must be 2D [n_groups, n_patches], got {self.habitat_preference.ndim}D"
            )

        n_groups = self.habitat_preference.shape[0]

        # Check habitat_preference dimensions
        if self.habitat_preference.shape != (n_groups, n_patches):
            raise ValueError(
                f"habitat_preference shape {self.habitat_preference.shape} != "
                f"({n_groups}, {n_patches})"
            )

        # Check habitat_capacity dimensions
        if self.habitat_capacity.shape != (n_groups, n_patches):
            raise ValueError(
                f"habitat_capacity shape {self.habitat_capacity.shape} != "
                f"({n_groups}, {n_patches})"
            )

        # Check dispersal_rate dimensions
        if len(self.dispersal_rate) != n_groups:
            raise ValueError(
                f"dispersal_rate length ({len(self.dispersal_rate)}) != n_groups ({n_groups})"
            )

        # Check advection_enabled dimensions
        if len(self.advection_enabled) != n_groups:
            raise ValueError(
                f"advection_enabled length ({len(self.advection_enabled)}) != n_groups ({n_groups})"
            )

        # Check gravity_strength dimensions
        if len(self.gravity_strength) != n_groups:
            raise ValueError(
                f"gravity_strength length ({len(self.gravity_strength)}) != n_groups ({n_groups})"
            )

        # Check value ranges
        if np.any(self.habitat_preference < 0) or np.any(self.habitat_preference > 1):
            raise ValueError("habitat_preference values must be in [0, 1]")

        if np.any(self.habitat_capacity < 0):
            raise ValueError("habitat_capacity values must be non-negative")

        if np.any(self.dispersal_rate < 0):
            raise ValueError("dispersal_rate values must be non-negative")

        if np.any(self.gravity_strength < 0):
            raise ValueError("gravity_strength values must be non-negative")

        if self.relative_pp is not None:
            self.relative_pp = np.asarray(self.relative_pp, dtype=float)
            if self.relative_pp.shape != (n_patches,):
                raise ValueError(
                    f"relative_pp shape {self.relative_pp.shape} != ({n_patches},)"
                )
            if not np.all(np.isfinite(self.relative_pp)) or np.any(
                self.relative_pp < 0
            ):
                raise ValueError("relative_pp must be finite and not negative")
            if not np.any(self.relative_pp > 0):
                raise ValueError("relative_pp is zero in every patch")


@dataclass
class SpatialState:
    """Extended state for spatial simulation.

    Attributes
    ----------
    Biomass : np.ndarray
        Biomass state [n_groups+1, n_patches]
        Index 0 = "Outside" (detritus, patch-invariant)
    N : Optional[np.ndarray]
        Numbers (for multi-stanza groups) [n_groups+1, n_patches]
    Ftime : Optional[np.ndarray]
        Foraging time [n_groups+1, n_patches]
    """

    Biomass: np.ndarray
    N: Optional[np.ndarray] = None
    Ftime: Optional[np.ndarray] = None

    def collapse_to_total(self) -> np.ndarray:
        """Sum biomass across patches for compatibility.

        Returns
        -------
        np.ndarray
            Total biomass [n_groups+1]
        """
        return np.sum(self.Biomass, axis=1)

    def get_patch_biomass(self, patch_idx: int) -> np.ndarray:
        """Get biomass in a specific patch.

        Parameters
        ----------
        patch_idx : int
            Patch index

        Returns
        -------
        np.ndarray
            Biomass in patch [n_groups+1]
        """
        return self.Biomass[:, patch_idx]

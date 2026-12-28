"""Marine data clients for EMODnet habitats, bathymetry, and salinity.

Provides:
- MarineDataCache: Local file cache for downloaded marine data
- EMODnetHabitatsClient: WFS client for EUSeaMap seabed habitats
- EMODnetBathymetryClient: WCS client for bathymetry depth grids
- SalinityLoader: Load salinity from user-provided files
- HabitatPreferenceBuilder: Semi-automatic habitat preference assignment
"""

from __future__ import annotations

import hashlib
import io as _io
import json
import logging
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import geopandas as gpd

    from pypath.spatial.environmental import EnvironmentalLayer

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path.home() / ".pypath" / "cache" / "marine_data"


class MarineDataCache:
    """Local file cache for marine data downloads.

    Parameters
    ----------
    cache_dir : str or Path
        Directory for cached files. Created if it doesn't exist.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self._cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR

    def get(self, key: str) -> Optional[bytes]:
        """Retrieve cached data by key. Returns None on cache miss."""
        path = self._cache_dir / key
        if path.exists():
            logger.debug("Cache hit: %s", key)
            return path.read_bytes()
        return None

    def put(self, key: str, data: bytes) -> None:
        """Store data in cache.

        The entry is written beside its place and moved into it, so a
        reader finds the whole entry or none: two sessions of an app may
        ask for the same area at the same time.
        """
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / key
        part = self._cache_dir / f"{key}.{uuid.uuid4().hex}.part"
        try:
            part.write_bytes(data)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)  # gone already once it was moved
        logger.debug("Cached: %s (%d bytes)", key, len(data))

    @staticmethod
    def cache_key(bbox: tuple[float, float, float, float], layer: str, **kwargs) -> str:
        """Generate deterministic cache key from parameters."""
        parts = {"bbox": list(bbox), "layer": layer, **kwargs}
        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()


def _keep(cache: MarineDataCache, key: str, data: bytes) -> None:
    """Cache a download, and carry on without the entry if it cannot be kept.

    The download succeeded and its caller is waiting for it. A full disk, a
    folder that may not be written, or on Windows an entry that another
    session is reading at this moment costs the next caller a second
    download, not this one its answer.
    """
    try:
        cache.put(key, data)
    except OSError as error:
        logger.warning("Could not cache the download %s: %s", key, error)


_EMODNET_HABITATS_WFS = (
    "https://ows.emodnet-seabedhabitats.eu/geoserver/emodnet_view/wfs"
)


class EMODnetHabitatsClient:
    """WFS client for EMODnet EUSeaMap seabed habitats.

    Parameters
    ----------
    cache : MarineDataCache
        Cache instance for storing downloaded data.
    """

    def __init__(self, cache: MarineDataCache):
        self._cache = cache

    def fetch_euseamap(
        self, bbox: tuple[float, float, float, float], eunis_level: int = 3
    ):
        """Fetch EUSeaMap habitat polygons within a bounding box.

        Parameters
        ----------
        bbox : tuple
            (min_lon, min_lat, max_lon, max_lat) in WGS84.
        eunis_level : int
            EUNIS classification level (default 3).

        Returns
        -------
        geopandas.GeoDataFrame
            Habitat polygons with EUNIS classification columns.
        """
        import geopandas as gpd
        import requests

        cache_key = self._cache.cache_key(
            bbox=bbox, layer="euseamap", eunis_level=eunis_level
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return gpd.read_file(_io.BytesIO(cached))

        bbox_str = f"{bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]}"
        params = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeName": "emodnet_view:euseamap_2023",
            "outputFormat": "application/json",
            "bbox": bbox_str,
            "srsName": "EPSG:4326",
        }
        logger.info("Fetching EMODnet habitats for bbox %s", bbox)

        # Retry logic for unreliable external API
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.get(_EMODNET_HABITATS_WFS, params=params, timeout=120)
                resp.raise_for_status()
                break
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait_time = 2**attempt  # Exponential: 1s, 2s, 4s
                    logger.warning(
                        "EMODnet failed (attempt %d/%d), retry in %ds: %s",
                        attempt + 1,
                        max_retries,
                        wait_time,
                        e,
                    )
                    import time

                    time.sleep(wait_time)
                else:
                    logger.error("EMODnet failed after %d attempts", max_retries)
                    raise

        _keep(self._cache, cache_key, resp.content)
        gdf = gpd.read_file(_io.BytesIO(resp.content))
        logger.info("Downloaded %d habitat features", len(gdf))
        return gdf

    def rasterize_habitats(
        self, gdf: "gpd.GeoDataFrame", grid: "gpd.GeoDataFrame"
    ) -> np.ndarray:
        """Assign majority EUNIS habitat class to each grid patch.

        Parameters
        ----------
        gdf : geopandas.GeoDataFrame
            Habitat polygons with 'EUNIScomb' column.
        grid : EcospaceGrid
            Target spatial grid.

        Returns
        -------
        np.ndarray
            EUNIS code per patch [n_patches], dtype=object.
        """
        from shapely.geometry import Point

        habitat_per_patch = np.empty(grid.n_patches, dtype=object)
        habitat_per_patch[:] = "unknown"

        if gdf.empty:
            return habitat_per_patch

        for i in range(grid.n_patches):
            centroid = Point(grid.patch_centroids[i, 0], grid.patch_centroids[i, 1])
            within = gdf[gdf.geometry.contains(centroid)]
            if not within.empty:
                habitat_per_patch[i] = within.iloc[0]["EUNIScomb"]
            else:
                nearest = gdf.geometry.distance(centroid)
                if len(nearest) > 0:
                    habitat_per_patch[i] = gdf.iloc[nearest.idxmin()]["EUNIScomb"]

        return habitat_per_patch

    @staticmethod
    def get_habitat_types(gdf: "gpd.GeoDataFrame", level: int = 3) -> list:
        """Extract unique EUNIS codes truncated to requested level.

        Parameters
        ----------
        gdf : geopandas.GeoDataFrame
            Habitat polygons with 'EUNIScomb' column.
        level : int
            EUNIS hierarchy level (e.g., 3 means 'A5.2').

        Returns
        -------
        list of str
            Sorted unique EUNIS codes at the requested level.
        """
        codes = gdf["EUNIScomb"].dropna().unique()
        truncated = set()
        for code in codes:
            parts = code.split(".")
            if level <= 1:
                truncated.add(parts[0][:1])
            elif level == 2:
                truncated.add(parts[0])
            else:
                # Level 3+: keep first part + "." + first (level-2) chars
                if len(parts) >= 2:
                    sub = parts[1]
                    keep = min(level - 2, len(sub))
                    truncated.add(f"{parts[0]}.{sub[:keep]}")
                else:
                    truncated.add(parts[0])
        return sorted(truncated)


_EMODNET_BATHYMETRY_WCS = "https://ows.emodnet-bathymetry.eu/wcs"


class EMODnetBathymetryClient:
    """WCS client for EMODnet bathymetry depth data.

    Parameters
    ----------
    cache : MarineDataCache
        Cache instance for storing downloaded data.
    """

    def __init__(self, cache: MarineDataCache):
        self._cache = cache

    def fetch_depth(
        self, bbox: tuple[float, float, float, float], resolution: float = 0.002
    ):
        """Fetch depth raster for a bounding box.

        Parameters
        ----------
        bbox : tuple
            (min_lon, min_lat, max_lon, max_lat) in WGS84.
        resolution : float
            Grid resolution in degrees (default ~200m).

        Returns
        -------
        tuple of (np.ndarray, tuple)
            (raster [rows, cols], transform tuple).
        """
        import requests

        cache_key = self._cache.cache_key(
            bbox=bbox, layer="bathymetry", resolution=resolution
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return self._read_geotiff_bytes(cached)

        bbox_str = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
        params = {
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": "emodnet:mean",
            "crs": "EPSG:4326",
            "BBOX": bbox_str,
            "format": "image/tiff",
            "interpolation": "nearest",
            "resx": str(resolution),
            "resy": str(resolution),
        }
        logger.info("Fetching EMODnet bathymetry for bbox %s", bbox)
        resp = requests.get(_EMODNET_BATHYMETRY_WCS, params=params, timeout=120)
        resp.raise_for_status()

        _keep(self._cache, cache_key, resp.content)
        return self._read_geotiff_bytes(resp.content)

    @staticmethod
    def _read_geotiff_bytes(data: bytes):
        """Read a GeoTIFF from bytes, return (array, transform)."""
        try:
            import rasterio

            with rasterio.open(_io.BytesIO(data)) as src:
                arr = src.read(1).astype(float)
                t = src.transform
                transform = (t.c, t.a, t.b, t.f, t.d, t.e)
                return arr, transform
        except ImportError:
            logger.warning("rasterio not installed; cannot read GeoTIFF")
            raise

    def sample_to_grid(
        self, raster: np.ndarray, transform: tuple, grid: "gpd.GeoDataFrame"
    ) -> np.ndarray:
        """Average raster values within each grid patch.

        Parameters
        ----------
        raster : np.ndarray
            Depth raster [rows, cols].
        transform : tuple
            (x_origin, pixel_width, x_skew, y_origin, y_skew, pixel_height).
        grid : EcospaceGrid
            Target spatial grid.

        Returns
        -------
        np.ndarray
            Mean depth per patch [n_patches].
        """
        x_origin, pixel_width, _, y_origin, _, pixel_height = transform
        rows, cols = raster.shape
        depth = np.zeros(grid.n_patches)

        for i in range(grid.n_patches):
            lon, lat = grid.patch_centroids[i]
            col = int((lon - x_origin) / pixel_width)
            row = int((lat - y_origin) / pixel_height)
            col = max(0, min(col, cols - 1))
            row = max(0, min(row, rows - 1))
            depth[i] = raster[row, col]

        return depth


class SalinityLoader:
    """Load salinity data from user-provided files."""

    @staticmethod
    def load_from_csv(filepath: str, grid) -> "EnvironmentalLayer":
        """Load salinity from CSV with lon, lat, salinity columns.

        Parameters
        ----------
        filepath : str
            Path to CSV file with columns: lon, lat, salinity.
        grid : EcospaceGrid
            Target spatial grid for nearest-neighbor sampling.

        Returns
        -------
        EnvironmentalLayer
            Salinity values sampled onto the grid patches.
        """
        import pandas as pd

        from pypath.spatial.environmental import EnvironmentalLayer

        resolved = Path(filepath).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Salinity CSV not found: {resolved}")
        df = pd.read_csv(resolved)
        required = {"lon", "lat", "salinity"}
        if not required.issubset(df.columns):
            raise ValueError(
                f"CSV must have columns: {required}, got: {set(df.columns)}"
            )

        from scipy.spatial import cKDTree

        csv_coords = np.column_stack([df["lon"].values, df["lat"].values])
        tree = cKDTree(csv_coords)
        centroids = np.asarray(grid.patch_centroids)
        _, indices = tree.query(centroids)
        values = df["salinity"].values[indices]

        return EnvironmentalLayer(name="salinity", units="PSU", values=values)

    @staticmethod
    def load_from_netcdf(
        filepath: str, grid, variable: str = "so"
    ) -> "EnvironmentalLayer":
        """Load salinity from NetCDF.

        Parameters
        ----------
        filepath : str
            Path to NetCDF file.
        grid : EcospaceGrid
            Target spatial grid.
        variable : str
            NetCDF variable name for salinity (default: 'so').

        Returns
        -------
        EnvironmentalLayer
            Salinity values sampled onto the grid patches.
        """
        try:
            import xarray as xr
        except ImportError:
            raise ImportError(
                "xarray required for NetCDF support: pip install xarray netCDF4"
            )

        from pypath.spatial.environmental import EnvironmentalLayer

        ds = xr.open_dataset(filepath)
        sal = ds[variable]

        # Handle time dimension: take mean if present
        if "time" in sal.dims:
            sal = sal.mean(dim="time")
        # Handle depth dimension: take surface layer
        for dim in ["depth", "lev", "z"]:
            if dim in sal.dims:
                sal = sal.isel({dim: 0})

        lons = sal.coords[_find_coord(sal, "lon")].values
        lats = sal.coords[_find_coord(sal, "lat")].values
        centroids = np.asarray(grid.patch_centroids)
        lon_idx = np.argmin(np.abs(lons[np.newaxis, :] - centroids[:, 0:1]), axis=1)
        lat_idx = np.argmin(np.abs(lats[np.newaxis, :] - centroids[:, 1:2]), axis=1)
        sal_values = sal.values
        values = sal_values[lat_idx, lon_idx].astype(float)

        ds.close()
        return EnvironmentalLayer(name="salinity", units="PSU", values=values)


def _find_coord(da, kind: str) -> str:
    """Find longitude or latitude coordinate name in xarray DataArray."""
    candidates = {
        "lon": ["longitude", "lon", "x", "nav_lon"],
        "lat": ["latitude", "lat", "y", "nav_lat"],
    }
    for name in candidates.get(kind, []):
        if name in da.coords:
            return name
    raise ValueError(f"Cannot find {kind} coordinate in {list(da.coords)}")


#: Depth of the shelf break (m): EUNIS A6, the deep-sea bed, begins below it.
SHELF_BREAK_M = 200.0


def lives_in_deep_water(percentiles: dict) -> bool:
    """Whether a species counts as a deep-water one, from its occurrence depths.

    ``percentiles`` maps 5, 25, 50, 75 and 95 to the depth (m) below which
    that share of the species' occurrence records lie (see
    ``SpeciesInfo.depth_percentiles``).

    The rule here is a judgement, not a fact of the data: a species is a
    deep-water one when half of its records or more are below the shelf
    break. Measured on OBIS on 2026-12-25 (the first 10,000 records each),
    the median is 5-44 m for blue mussel, flounder, sprat, herring and cod,
    and 314-599 m for Greenland halibut, beaked redfish and roundnose
    grenadier. A stricter or a looser reading moves species near the line:
    the cod's 95th percentile is 323 m, so "found below the break at all"
    would count it in.
    """
    # TODO(maintainer): the statistic and the threshold are yours to choose.
    return percentiles[50] > SHELF_BREAK_M


def _deep_sea_preference(info) -> Optional[float]:
    """Suggested preference for the deep-sea bed, or None where nothing says.

    A record's percentiles decide where it has them. A record with only a
    range is judged where the range settles it: wholly above the shelf
    break or wholly below. A range across the break is the usual case (one
    stray record is enough), and says nothing about where the rest are.
    """
    percentiles = getattr(info, "depth_percentiles", None)
    if percentiles:
        return 0.7 if lives_in_deep_water(percentiles) else 0.2
    shallowest, deepest = info.depth_range
    if deepest is not None and deepest <= SHELF_BREAK_M:
        return 0.2
    if shallowest is not None and shallowest > SHELF_BREAK_M:
        return 0.7
    return None


class HabitatPreferenceBuilder:
    """Build habitat preference matrices for ecospace models."""

    def apply_preset(
        self, n_groups: int, habitat_types: list, preset: str
    ) -> np.ndarray:
        """Apply a preset preference pattern.

        Parameters
        ----------
        n_groups : int
            Number of species groups.
        habitat_types : list of str
            Unique habitat type codes.
        preset : str
            One of 'pelagic', 'demersal', 'benthic'.

        Returns
        -------
        np.ndarray
            Preference matrix [n_groups, n_habitat_types], values 0-1.
        """
        n_types = len(habitat_types)
        if preset == "pelagic":
            return np.ones((n_groups, n_types))
        elif preset == "benthic":
            prefs = np.full((n_groups, n_types), 0.2)
            for g in range(n_groups):
                primary = g % n_types
                prefs[g, primary] = 1.0
            return prefs
        elif preset == "demersal":
            return np.full((n_groups, n_types), 0.6)
        else:
            raise ValueError(f"Unknown preset: {preset}")

    def suggest_preferences(
        self,
        group_names: list,
        habitat_types: list,
        depth_per_patch: Optional[np.ndarray] = None,
    ):
        """Auto-suggest preferences using biodata lookups.

        One live lookup per group. A group whose record has depths (from
        its OBIS occurrences) gets 0.8 on sublittoral sediment (EUNIS A5)
        and, on the deep-sea bed (A6), 0.7 when it is a deep-water species
        (see ``lives_in_deep_water``) and 0.2 when it is not. Every other
        value, and every group that is no species WoRMS knows or has no
        depths, stays at 0.5. With neither habitat type in
        ``habitat_types`` no lookup could change a value, and none is made.

        A lookup that cannot be made is not a group without a species: the
        lookups end there and the reason is raised (see Raises). Records
        fetched before are kept for an hour, so a second call does not ask
        for them again.

        The judgement goes by where the species is usually recorded, not by
        its deepest record: one stray record is enough to put a cod at
        9005 m. The records are the first ones OBIS returns for the name,
        not a sample of the species' range, so treat the result as a
        starting point.

        Parameters
        ----------
        group_names : list of str
            Species/group names from the Ecopath model.
        habitat_types : list of str
            Unique EUNIS habitat type codes.
        depth_per_patch : np.ndarray, optional
            Not used: a suggestion goes by the species' own depth records,
            not by the depths of the area.

        Returns
        -------
        np.ndarray
            Suggested preference matrix [n_groups, n_habitat_types].

        Raises
        ------
        ImportError
            If a library the lookups need (requests, pyworms, pyobis: the
            ``biodata`` extra) is not installed. No lookup is made.
        pypath.io.biodata.APIConnectionError
            If WoRMS or OBIS gives no answer for a group. The groups after
            it are not looked up: each would wait as long for the same
            service. The message names the group and the reason.
        """
        from pypath.io import biodata

        n_groups = len(group_names)
        n_types = len(habitat_types)
        prefs = np.ones((n_groups, n_types)) * 0.5  # default moderate
        if not any(str(h).startswith(("A5", "A6")) for h in habitat_types):
            return prefs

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
            # worded to stand inside a sentence of a page, like the one below
            raise ImportError(
                f"the species lookups need {' and '.join(missing)}, not "
                'installed here: pip install "pypath-ewe[biodata]"'
            )

        for g, name in enumerate(group_names):
            try:
                # The depths come with the occurrences; the trait tables are
                # not needed, so they are not fetched. Strict, so that
                # occurrences that cannot be fetched are an error and not a
                # species without depths.
                info = biodata.get_species_info(
                    name, include_occurrences=True, include_traits=False, strict=True
                )
            except biodata.SpeciesNotFoundError as e:
                # a fleet, detritus, a group of several species: no suggestion
                logger.debug("No species record for %s: %s", name, e)
                continue
            except biodata.APIConnectionError as e:
                rest = n_groups - g - 1
                unasked = {0: "", 1: "; the group after it was not looked up"}.get(
                    rest, f"; the {rest} groups after it were not looked up"
                )
                raise biodata.APIConnectionError(
                    f"no answer for {name!r} (group {g + 1} of {n_groups}): "
                    f"{e}{unasked}"
                ) from e

            # A record has its depths in ``depth_range`` and
            # ``depth_percentiles``; it has no ``traits``.
            if not getattr(info, "depth_range", None):
                continue
            deep_sea = _deep_sea_preference(info)
            for t, htype in enumerate(habitat_types):
                if htype.startswith("A5"):
                    prefs[g, t] = 0.8
                elif htype.startswith("A6") and deep_sea is not None:
                    prefs[g, t] = deep_sea

        return prefs

    @staticmethod
    def build_preference_matrix(
        prefs_by_type: np.ndarray,
        habitat_types: list,
        habitat_map: np.ndarray,
        grid,
    ) -> np.ndarray:
        """Convert habitat-type preferences to per-patch preferences.

        Parameters
        ----------
        prefs_by_type : np.ndarray
            Preference per habitat type [n_groups, n_habitat_types].
        habitat_types : list of str
            Ordered habitat type codes matching prefs_by_type columns.
        habitat_map : np.ndarray
            EUNIS code per patch [n_patches], dtype=object.
        grid : EcospaceGrid
            Target spatial grid.

        Returns
        -------
        np.ndarray
            Preference matrix [n_groups, n_patches].
        """
        n_groups = prefs_by_type.shape[0]
        type_to_idx = {t: i for i, t in enumerate(habitat_types)}
        matrix = np.full((n_groups, grid.n_patches), 0.5)

        for p in range(grid.n_patches):
            htype = habitat_map[p]
            matched = False
            for t, code in enumerate(habitat_types):
                if htype.startswith(code) or code.startswith(htype):
                    matrix[:, p] = prefs_by_type[:, t]
                    matched = True
                    break
            if not matched and htype in type_to_idx:
                matrix[:, p] = prefs_by_type[:, type_to_idx[htype]]

        return matrix

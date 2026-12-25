"""
Biodiversity data integration for PyPath.

This module provides functions to retrieve species information from
global biodiversity databases and convert it to Ecopath parameters.

Data sources:
- WoRMS (World Register of Marine Species): Taxonomy and nomenclature
- OBIS (Ocean Biodiversity Information System): Occurrence data
- FishBase: Trait data (diet, trophic level, growth parameters)

Requirements:
    - pyworms (pip install pyworms)
    - pyobis (pip install pyobis)
    - requests (for the WoRMS common-name search and the FishBase tables)
    - pyarrow (to read the FishBase tables, published as parquet)

Main workflow:
    Common name → WoRMS → AphiaID → Scientific name → OBIS + FishBase → RpathParams

Functions:
- get_species_info(): Get comprehensive species data
- batch_get_species_info(): Process multiple species in parallel
- biodata_to_rpath(): Convert biodiversity data to RpathParams

Example:
    >>> from pypath.io.biodata import get_species_info, biodata_to_rpath
    >>> # Get data for a single species
    >>> info = get_species_info("Atlantic cod")
    >>> print(f"Scientific name: {info.scientific_name}")
    'Gadus morhua'
    >>> print(f"Trophic level: {info.trophic_level}")
    4.4
    >>>
    >>> # Batch process multiple species
    >>> species = ["Atlantic cod", "Herring", "Sprat"]
    >>> df = batch_get_species_info(species)
    >>>
    >>> # Convert to Rpath parameters
    >>> biomass = {'Atlantic cod': 2.0, 'Herring': 5.0, 'Sprat': 8.0}
    >>> params = biodata_to_rpath(df, biomass_estimates=biomass)
    >>> from pypath.core.ecopath import rpath
    >>> balanced = rpath(params)
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
from urllib.parse import quote

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import pypath.core.params
    import pypath.core.taxonomy
    from pypath.io.ewemdb import TaxonomyData

logger = logging.getLogger(__name__)

# Conditional imports with fallbacks
try:
    import pyworms

    HAS_PYWORMS = True
except ImportError:
    HAS_PYWORMS = False
    pyworms = None

try:
    from pyobis import occurrences

    HAS_PYOBIS = True
except ImportError:
    HAS_PYOBIS = False
    occurrences = None

try:
    import requests
    from requests.exceptions import HTTPError as _HTTPError
    from requests.exceptions import RequestException as _RequestException

    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    requests = None

    class _RequestException(Exception):  # never raised without requests
        pass

    class _HTTPError(_RequestException):
        pass


#: The WoRMS REST service, for what pyworms does not offer.
WORMS_REST_URL = "https://www.marinespecies.org/rest"

from pypath.core.params import RpathParams, create_rpath_params  # noqa: E402
from pypath.io.utils import (  # noqa: E402
    estimate_pb_from_growth,
    estimate_qb_from_tl_pb,
)

# FishBase and SeaLifeBase: the parquet snapshots of their tables that the
# rfishbase project publishes on Source Cooperative. The JSON API that used to
# serve them (fishbase.ropensci.org) is gone.
FISHBASE_DATA_URL = "https://data.source.coop/cboettig/fishbase"
#: The databases read, in the order tried, with their folder in the snapshot.
#: FishBase holds the fishes and SeaLifeBase everything else; no species is in
#: both, but the two number their species independently, so a species code
#: means nothing without its database.
_FISHBASE_SOURCES = {"fishbase": "fb", "sealifebase": "slb"}
#: The FishBase release read. Releases are listed at
#: https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop?list-type=2&prefix=cboettig/fishbase/fb/&delimiter=/
FISHBASE_RELEASE = "v26.06"

# The tables read and the columns kept from each, under these names. FishBase
# is not consistent about case (its diet table has "Speccode"), so columns are
# matched without regard to it.
_FISHBASE_COLUMNS = {
    "species": ("SpecCode", "Genus", "Species", "Length", "DemersPelag"),
    "ecology": ("SpecCode", "FoodTroph", "DietTroph"),
    "diet": ("DietCode", "SpecCode", "SampleStage"),
    "diet_items": ("DietCode", "FoodI", "FoodII", "FoodIII", "DietPercent"),
    "popgrowth": ("SpecCode", "Loo", "K", "to", "Type"),
    "synonyms": ("SpecCode", "SynGenus", "SynSpecies", "Status", "TaxonLevel"),
}
# Diet studies by the life stage sampled, most wanted first.
_FISHBASE_DIET_STAGES = ("adults", "juv./adults")

# Tables are downloaded once per process and kept, under (database, table).
# A fish needs five FishBase tables, about 6 MB; a non-fish also SeaLifeBase's;
# the synonyms tables (about 6 MB each) are read only for a name that is not
# an accepted one. Each table has its own lock, so a batch's threads do not
# download a table twice and a loaded table is never waited for.
_fishbase_tables: Dict[Tuple[str, str], pd.DataFrame] = {}
# A download that fails for a passing reason is tried again: a dropped or
# timed-out connection, or an answer that says the server is busy or failing.
# Any other answer (a 404 for a release that moved) is final.
_FISHBASE_DOWNLOAD_ATTEMPTS = 3
_FISHBASE_RETRY_WAIT = 1.0  # seconds before the second attempt; then doubled
_FISHBASE_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_fishbase_locks: Dict[Tuple[str, str], threading.Lock] = {}
_fishbase_locks_guard = threading.Lock()


# ============================================================================
# Exception Classes
# ============================================================================


class BiodataError(Exception):
    """Base exception for biodiversity data errors."""

    pass


class SpeciesNotFoundError(BiodataError):
    """Raised when species cannot be found in any database."""

    pass


class APIConnectionError(BiodataError):
    """Raised when API connection fails."""

    pass


class AmbiguousSpeciesError(BiodataError):
    """Raised when multiple species match the query."""

    def __init__(self, matches: List[Dict], message: str):
        super().__init__(message)
        self.matches = matches


# ============================================================================
# Dataclasses
# ============================================================================


@dataclass
class FishBaseTraits:
    """FishBase ecological trait data.

    Attributes
    ----------
    species_code : int
        FishBase species code
    trophic_level : float, optional
        Trophic level from ecology table
    diet_items : list of dict
        List of prey items with {'prey': str, 'percentage': float}
    growth_params : dict, optional
        Von Bertalanffy growth parameters {'Loo': float, 'K': float, 'to': float}
    max_length : float, optional
        Maximum observed length in cm
    habitat : str, optional
        Preferred habitat type
    source : str
        The database the traits come from: ``"fishbase"`` (fishes) or
        ``"sealifebase"`` (everything else). ``species_code`` is that
        database's code; the two number their species independently.
    scientific_name : str, optional
        The species' accepted name in that database. It differs from the name
        asked for when that was a synonym.
    growth_length_type : str, optional
        The length ``growth_params["Loo"]`` is, as the database codes it:
        ``"TL"`` total, ``"SL"`` standard, ``"ShL"`` shell, ``"CL"`` carapace
        length and so on.
    """

    species_code: int
    trophic_level: Optional[float] = None
    diet_items: List[Dict[str, Any]] = field(default_factory=list)
    growth_params: Optional[Dict[str, float]] = None
    max_length: Optional[float] = None
    habitat: Optional[str] = None
    source: str = "fishbase"
    scientific_name: Optional[str] = None
    growth_length_type: Optional[str] = None


@dataclass
class SpeciesInfo:
    """Complete species information from all data sources.

    Attributes
    ----------
    common_name : str
        Original common/vernacular name queried
    scientific_name : str
        Accepted scientific name from WoRMS
    aphia_id : int
        WoRMS AphiaID
    authority : str
        Taxonomic authority
    trophic_level : float, optional
        Trophic level from FishBase
    diet_items : list of dict, optional
        Diet composition from FishBase
    growth_params : dict, optional
        VBGF parameters from FishBase
    max_length : float, optional
        Maximum length from FishBase
    occurrence_count : int, optional
        Number of OBIS occurrence records
    depth_range : tuple, optional
        (min_depth, max_depth) from OBIS in meters: the shallowest and the
        deepest of the occurrence records fetched, so one stray record sets
        either end
    depth_percentiles : dict, optional
        Depth (m) below which 5, 25, 50, 75 and 95 % of those records lie,
        keyed by the percentile: where the species is usually found
    geographic_extent : dict, optional
        Bounding box from OBIS
    habitat : str, optional
        Habitat preference from FishBase
    """

    common_name: str
    scientific_name: str
    aphia_id: int
    authority: str
    trophic_level: Optional[float] = None
    diet_items: Optional[List[Dict[str, Any]]] = None
    growth_params: Optional[Dict[str, float]] = None
    max_length: Optional[float] = None
    occurrence_count: Optional[int] = None
    depth_range: Optional[Tuple[float, float]] = None
    depth_percentiles: Optional[Dict[int, float]] = None
    geographic_extent: Optional[Dict[str, Any]] = None
    habitat: Optional[str] = None
    #: Where the traits come from: "fishbase" or "sealifebase"; None without.
    traits_source: Optional[str] = None
    #: The length growth_params["Loo"] is ("TL", "ShL", "CL", ...).
    growth_length_type: Optional[str] = None


# ============================================================================
# Caching System
# ============================================================================


class BiodiversityCache:
    """In-memory LRU cache with TTL for API responses.

    Implements caching with time-to-live for each entry to reduce API load.
    Stores results keyed by (source, identifier) tuples.

    Parameters
    ----------
    maxsize : int
        Maximum number of cached entries
    ttl_seconds : int
        Time-to-live for cached entries in seconds

    Examples
    --------
    >>> cache = BiodiversityCache(maxsize=1000, ttl_seconds=3600)
    >>> cache.set('worms', 'Atlantic cod', {'AphiaID': 126436, ...})
    >>> result = cache.get('worms', 'Atlantic cod')
    >>> stats = cache.stats()
    >>> print(f"Hit rate: {stats['hit_rate']:.2%}")
    """

    def __init__(self, maxsize: int = 1000, ttl_seconds: int = 3600):
        """Initialize cache with size limit and TTL."""
        self._cache: Dict[Tuple[str, str], Tuple[Any, float]] = {}
        self._maxsize = maxsize
        self._ttl = ttl_seconds
        self._hits = 0
        self._misses = 0

    def get(self, source: str, identifier: str) -> Optional[Any]:
        """Get cached value if exists and not expired.

        Parameters
        ----------
        source : str
            Data source ('worms', 'obis', 'fishbase')
        identifier : str
            Unique identifier for the cached item

        Returns
        -------
        Any or None
            Cached value if found and valid, None otherwise
        """
        key = (source, identifier)
        if key in self._cache:
            value, timestamp = self._cache[key]
            if time.time() - timestamp < self._ttl:
                self._hits += 1
                return value
            else:
                # Expired - remove from cache
                del self._cache[key]
        self._misses += 1
        return None

    def set(self, source: str, identifier: str, value: Any):
        """Cache a value with current timestamp.

        Parameters
        ----------
        source : str
            Data source ('worms', 'obis', 'fishbase')
        identifier : str
            Unique identifier for the cached item
        value : Any
            Value to cache
        """
        if len(self._cache) >= self._maxsize:
            # Remove oldest entry (simple LRU)
            if self._cache:
                oldest_key = min(self._cache.items(), key=lambda x: x[1][1])[0]
                del self._cache[oldest_key]
        self._cache[(source, identifier)] = (value, time.time())

    def clear(self):
        """Clear all cached entries and reset statistics."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> Dict[str, Union[int, float]]:
        """Get cache statistics.

        Returns
        -------
        dict
            Dictionary with 'size', 'hits', 'misses', 'hit_rate'
        """
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0.0,
        }


# Global cache instance
_biodata_cache = BiodiversityCache()


# ============================================================================
# Helper Functions
# ============================================================================
# Note: estimate_pb_from_growth and estimate_qb_from_tl_pb are imported from
# pypath.io.utils to avoid code duplication


#: The answers by which WoRMS, being there, declines one name: 400 is its
#: documented answer to a bad name, 404 what it gave to an encoded "/", 414
#: and 422 are about the request's content too. A caller that looks up many
#: names goes on to the next after these. Every other failure (no answer, a
#: server error, 403, 408, 429) is about the service or the moment, and is
#: an APIConnectionError.
_WORMS_REFUSES_THE_NAME = frozenset({400, 404, 414, 422})


def _fetch_worms_vernacular(
    common_name: str, cache: bool = True, timeout: int = 30
) -> List[Dict[str, Any]]:
    """Search WoRMS vernacular database by common name.

    Parameters
    ----------
    common_name : str
        Common/vernacular name to search
    cache : bool
        Whether to use cached results
    timeout : int
        API timeout in seconds

    Returns
    -------
    list of dict
        List of matching WoRMS records

    Raises
    ------
    SpeciesNotFoundError
        If nothing matches, or the service is there and will not search
        this name (HTTP 400, 404, 414 or 422).
    APIConnectionError
        If the service cannot be reached or cannot answer now: no
        connection, no answer in time, or any other error status.
    ImportError
        If ``requests`` is not installed

    Notes
    -----
    This asks the WoRMS REST service directly. pyworms has no vernacular
    search: its ``aphiaRecordsByVernacular`` is a stub that takes no argument
    and raises "Method not implemented" (pyworms 0.4.0).
    """
    if not HAS_REQUESTS:
        raise ImportError(
            "requests is required for the WoRMS common-name search. "
            "Install with: pip install requests"
        )

    # WoRMS takes the name as one path segment and cannot be asked for one
    # holding "/": it answers 404 to an encoded slash ("%2F") and its
    # documentation page to a doubly encoded one. Say what to do instead of
    # reporting that as a failed connection.
    if "/" in common_name:
        raise SpeciesNotFoundError(
            f'WoRMS cannot search a common name containing "/": {common_name!r}. '
            "Look up one name at a time."
        )

    # Check cache
    if cache:
        cached = _biodata_cache.get("worms_vern", common_name)
        if cached is not None:
            return cached

    # The name is one path segment: encode everything.
    url = f"{WORMS_REST_URL}/AphiaRecordsByVernacular/{quote(common_name, safe='')}"
    try:
        resp = requests.get(url, timeout=timeout)
    except Exception as e:
        raise APIConnectionError(f"Failed to query WoRMS: {e}") from e

    status = resp.status_code
    if status in _WORMS_REFUSES_THE_NAME:
        raise SpeciesNotFoundError(
            f"WoRMS does not search the common name {common_name!r} (HTTP {status})"
        )
    if status >= 400:
        reason = resp.reason if isinstance(resp.reason, str) else ""
        raise APIConnectionError(
            f"Failed to query WoRMS: it answered {status} {reason}".rstrip()
        )
    if status == 204:  # "no content": nothing matches
        results = []
    else:
        try:
            results = resp.json()
        except Exception as e:
            raise APIConnectionError(
                f"Failed to query WoRMS: its answer could not be read ({e})"
            ) from e

    if not results:
        raise SpeciesNotFoundError(f"No species found for common name: {common_name}")

    # Cache results
    if cache:
        _biodata_cache.set("worms_vern", common_name, results)

    return results


#: An OBIS occurrence search is up to three requests (pyobis: the number of
#: records, a page of 10,000, the rest); ``timeout`` is for one of them.
OBIS_REQUESTS_PER_SEARCH = 3


def _within(seconds: float, service: str, call, *args, **kwargs):
    """``call(*args, **kwargs)``, given up when ``seconds`` have passed.

    For the library calls that take no timeout of their own: pyworms waits
    300 s for an answer and, after an error, 5 s before each of ten more
    tries; pyobis sets no timeout on the request that opens a search. The
    call runs in a daemon thread. When
    the time is up the caller gets an :class:`APIConnectionError` and the
    thread is left to end by itself; being a daemon, it cannot keep the
    program from ending.

    Raises
    ------
    APIConnectionError
        ``"<service>: no result within <seconds> s"``.
    Exception
        Whatever the call itself raised.
    """
    outcome: Dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["value"] = call(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 - handed to the caller below
            outcome["error"] = e

    thread = threading.Thread(target=run, name=f"{service} request", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise APIConnectionError(f"{service}: no result within {seconds:g} s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _fetch_worms_accepted(
    aphia_id: int, cache: bool = True, timeout: int = 30
) -> Dict[str, Any]:
    """Get accepted scientific name from WoRMS AphiaID.

    Handles synonyms by following valid_AphiaID field.

    Parameters
    ----------
    aphia_id : int
        WoRMS AphiaID
    cache : bool
        Whether to use cached results
    timeout : int
        Seconds to wait for a record before giving up

    Returns
    -------
    dict
        WoRMS record with accepted name

    Raises
    ------
    APIConnectionError
        If API connection fails
    """
    if not HAS_PYWORMS:
        raise ImportError(
            "pyworms is required for WoRMS integration. "
            "Install with: pip install pyworms"
        )

    # Check cache
    cache_key = str(aphia_id)
    if cache:
        cached = _biodata_cache.get("worms_id", cache_key)
        if cached is not None:
            return cached

    # Query WoRMS
    try:
        record = _within(timeout, "WoRMS", pyworms.aphiaRecordByAphiaID, aphia_id)
        if not record:
            raise APIConnectionError(f"No record found for AphiaID: {aphia_id}")

        # If synonym, get accepted name
        if record.get("status") != "accepted" and record.get("valid_AphiaID"):
            valid_id = record["valid_AphiaID"]
            if valid_id != aphia_id:
                record = _within(
                    timeout, "WoRMS", pyworms.aphiaRecordByAphiaID, valid_id
                )

        # Cache results
        if cache:
            _biodata_cache.set("worms_id", cache_key, record)

        return record

    except Exception as e:
        raise APIConnectionError(f"Failed to query WoRMS for AphiaID {aphia_id}: {e}")


#: The percentiles of a species' occurrence depths kept on its record.
DEPTH_PERCENTILES = (5, 25, 50, 75, 95)


def _fetch_obis_occurrences(
    scientific_name: str, cache: bool = True, timeout: int = 30, limit: int = 10000
) -> Dict[str, Any]:
    """Query OBIS for occurrence data and return summary statistics.

    Parameters
    ----------
    scientific_name : str
        Scientific name to query
    cache : bool
        Whether to use cached results
    timeout : int
        Seconds to wait for one request. A search is up to
        ``OBIS_REQUESTS_PER_SEARCH`` requests, so it is given up after that
        many times ``timeout``.
    limit : int
        Maximum number of records to retrieve

    Returns
    -------
    dict
        Summary statistics: total_occurrences, depth_range,
        depth_percentiles, geographic_extent, first_year, last_year

    Raises
    ------
    APIConnectionError
        If the request fails or gives no answer in time. An error in the
        summary of an answer that did come is raised as it is: it is not
        the connection's.
    """
    if not HAS_PYOBIS:
        raise ImportError(
            "pyobis is required for OBIS integration. Install with: pip install pyobis"
        )

    # Check cache
    if cache:
        cached = _biodata_cache.get("obis", scientific_name)
        if cached is not None:
            return cached

    # Query OBIS
    def search():
        query = occurrences.search(scientificname=scientific_name, size=limit)
        return query.execute()

    try:
        data = _within(timeout * OBIS_REQUESTS_PER_SEARCH, "OBIS", search)
    except Exception as e:
        raise APIConnectionError(
            f"Failed to query OBIS for {scientific_name}: {e}"
        ) from e

    summary = _summarise_obis_occurrences(data)

    # Cache results (including zero-record responses)
    if cache:
        _biodata_cache.set("obis", scientific_name, summary)

    return summary


def _finite_numbers(values) -> List[float]:
    """Those of ``values`` that read as a finite number, as floats."""
    numbers = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numbers.append(number)
    return numbers


def _summarise_obis_occurrences(data) -> Dict[str, Any]:
    """The summary ``_fetch_obis_occurrences`` returns, of one answer."""
    # Extract summary statistics
    summary = {
        "total_occurrences": 0,
        "depth_range": None,
        "depth_percentiles": None,
        "geographic_extent": None,
        "first_year": None,
        "last_year": None,
    }

    # Normalize different return types from pyobis
    if isinstance(data, pd.DataFrame):
        records = data.to_dict(orient="records")
    elif isinstance(data, dict) and "data" in data:
        records = data["data"]
    else:
        records = []

    summary["total_occurrences"] = len(records)

    if records:
        # Depth range (robust to strings and NaNs)
        depths_raw = [r.get("depth") for r in records if r.get("depth") is not None]
        valid_depths = []
        for d in depths_raw:
            try:
                dv = float(d)
                if math.isfinite(dv):
                    # OBIS may report depths as negative values (below surface); use absolute depth
                    valid_depths.append(abs(dv))
            except Exception:
                logger.debug(
                    "Failed to parse depth value %r, skipping", d, exc_info=True
                )
                continue

        if valid_depths:
            summary["depth_range"] = (min(valid_depths), max(valid_depths))
            # The range is set by its two most extreme records; the
            # percentiles say where the species is usually found.
            summary["depth_percentiles"] = dict(
                zip(
                    DEPTH_PERCENTILES,
                    np.percentile(valid_depths, DEPTH_PERCENTILES).tolist(),
                )
            )

        # Geographic extent. A table's missing value is "not a number"
        # and a service may send a number as text: read as the depths are.
        lons = _finite_numbers(r.get("decimalLongitude") for r in records)
        lats = _finite_numbers(r.get("decimalLatitude") for r in records)
        if lons and lats:
            summary["geographic_extent"] = {
                "min_lon": min(lons),
                "max_lon": max(lons),
                "min_lat": min(lats),
                "max_lat": max(lats),
            }

        # Temporal range - robustly parse years (API may return strings/floats)
        years_raw = [r.get("year") for r in records if r.get("year") is not None]
        valid_years = []
        import datetime

        current_year = datetime.datetime.now(datetime.timezone.utc).year

        for y in years_raw:
            try:
                # Try integer first
                val = int(y)
            except Exception:
                try:
                    val = int(float(y))
                except Exception:
                    logger.debug(
                        "Failed to parse year value %r, skipping", y, exc_info=True
                    )
                    continue
            # Ignore obviously bad years (e.g., pre-1800 or in the future)
            if val < 1800 or val > current_year:
                continue
            valid_years.append(val)

        if valid_years:
            summary["first_year"] = min(valid_years)
            summary["last_year"] = max(valid_years)

    return summary


def _fishbase_download(url: str, timeout: int) -> bytes:
    """Download ``url``, trying again after a failure that may pass.

    Up to ``_FISHBASE_DOWNLOAD_ATTEMPTS`` attempts, waiting
    ``_FISHBASE_RETRY_WAIT`` seconds before the second and twice as long before
    each one after. Tried again: a connection that fails, drops or times out,
    and the statuses in ``_FISHBASE_RETRY_STATUS`` (too many requests, server
    errors). Not tried again: any other error status, such as 404.

    Raises
    ------
    requests.exceptions.RequestException
        The last attempt's error, or at once one that cannot pass.
    """
    wait = _FISHBASE_RETRY_WAIT
    for attempt in range(1, _FISHBASE_DOWNLOAD_ATTEMPTS + 1):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except _RequestException as e:
            if isinstance(e, _HTTPError):
                status = getattr(getattr(e, "response", None), "status_code", None)
                passing = status in _FISHBASE_RETRY_STATUS
            else:
                passing = True
            if not passing or attempt == _FISHBASE_DOWNLOAD_ATTEMPTS:
                raise
            logger.info(
                "FishBase download failed (attempt %d of %d), trying again in %g s: %s",
                attempt,
                _FISHBASE_DOWNLOAD_ATTEMPTS,
                wait,
                e,
            )
        time.sleep(wait)
        wait *= 2
    raise AssertionError("unreachable")  # the loop returns or raises


def _fishbase_table(
    name: str, timeout: int = 60, source: str = "fishbase"
) -> pd.DataFrame:
    """One FishBase or SeaLifeBase table, downloaded on first use and kept.

    Parameters
    ----------
    name : str
        A key of ``_FISHBASE_COLUMNS``.
    timeout : int
        Download timeout in seconds.
    source : str
        ``"fishbase"`` or ``"sealifebase"``.

    Returns
    -------
    pandas.DataFrame
        The columns listed for the table in ``_FISHBASE_COLUMNS``, under
        those names; a column the snapshot lacks is left out.

    Raises
    ------
    KeyError
        If ``name`` or ``source`` is not one this module reads.
    ImportError
        If ``requests`` or a parquet reader (pyarrow) is not installed.
    """
    wanted = _FISHBASE_COLUMNS[name]
    folder = _FISHBASE_SOURCES[source]
    key = (source, name)
    table = _fishbase_tables.get(key)
    if table is not None:  # loaded: no lock, so no waiting behind a download
        return table
    with _fishbase_locks_guard:
        lock = _fishbase_locks.setdefault(key, threading.Lock())
    with lock:
        table = _fishbase_tables.get(key)
        if table is not None:
            return table
        if not HAS_REQUESTS:
            raise ImportError(
                "requests is required for FishBase data. "
                "Install with: pip install requests"
            )
        url = f"{FISHBASE_DATA_URL}/{folder}/{FISHBASE_RELEASE}/parquet/{name}.parquet"
        content = _fishbase_download(url, timeout)
        try:
            raw = pd.read_parquet(io.BytesIO(content))
        except ImportError as e:
            raise ImportError(
                "pyarrow is required to read FishBase data. "
                "Install with: pip install pyarrow"
            ) from e
        by_lower = {str(col).lower(): col for col in raw.columns}
        found = {by_lower[c.lower()]: c for c in wanted if c.lower() in by_lower}
        table = raw[list(found)].rename(columns=found)
        _fishbase_tables[key] = table
        return table


def _fishbase_number(value) -> Optional[float]:
    """``value`` as a Python float; None when missing or not a number.

    Rounded to four decimals: the tables store single-precision numbers, and
    3.29 would otherwise read as 3.28999996.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else round(number, 4)


def _fishbase_rows(table: pd.DataFrame, species_code: int) -> pd.DataFrame:
    """The rows of ``table`` for one species (none when it has no key)."""
    if "SpecCode" not in table.columns:
        return table.iloc[0:0]
    return table[table["SpecCode"] == species_code]


def _fishbase_trophic_level(
    ecology: pd.DataFrame, species_code: int
) -> Optional[float]:
    """The species' trophic level: food-based, else diet-based.

    FishBase has a row per stock; the first one with a value is used.
    """
    rows = _fishbase_rows(ecology, species_code)
    for column in ("FoodTroph", "DietTroph"):
        if column in rows.columns:
            values = rows[column].dropna()
            if len(values):
                return _fishbase_number(values.iloc[0])
    return None


def _fishbase_growth_study(
    popgrowth: pd.DataFrame, species_code: int
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """The species' median-K growth study and the length type it measured.

    See :func:`_fishbase_growth`. The length type is the database's code
    (``"TL"``, ``"SL"``, ``"ShL"`` for a shell, ``"CL"`` for a carapace, ...),
    or None when it gives none.
    """
    rows = _fishbase_rows(popgrowth, species_code)
    if not {"Loo", "K"} <= set(rows.columns):
        return None, None
    rows = rows[rows["K"].notna() & rows["Loo"].notna() & (rows["K"] > 0)]
    if rows.empty:
        return None, None
    length_type = None
    if "Type" in rows.columns:
        types = rows["Type"].fillna("")
        commonest = types.value_counts().idxmax()
        rows = rows[types == commonest]
        length_type = str(commonest) or None
    study = rows.sort_values(["K", "Loo"]).iloc[(len(rows) - 1) // 2]
    growth = {
        "Loo": _fishbase_number(study["Loo"]),
        "K": _fishbase_number(study["K"]),
    }
    to = _fishbase_number(study.get("to"))
    if to is not None:
        growth["to"] = to
    return growth, length_type


def _fishbase_growth(
    popgrowth: pd.DataFrame, species_code: int
) -> Optional[Dict[str, float]]:
    """Von Bertalanffy parameters of one real study, the one with the median K.

    The databases list every published growth study of a species (over a
    hundred for some). Loo and K trade off against each other, so medians taken
    separately would pair numbers no study reported. Among the studies of the
    species' commonest length type, the one whose K is the median is returned
    (the lower of the two middle ones for an even count), with its own Loo and,
    if it reported one, to.
    """
    return _fishbase_growth_study(popgrowth, species_code)[0]


def _fishbase_diet(
    diet: pd.DataFrame, diet_items: pd.DataFrame, species_code: int
) -> List[Dict[str, Any]]:
    """The species' diet by prey category, averaged over its diet studies.

    Studies of adults are used if there are any, else studies of juveniles
    and adults together, else all of them: most studies sample juveniles, and
    an average over everything would describe a juvenile. Each study's items
    are summed by prey category (FishBase's FoodIII, such as "bony fish") and
    rescaled to 100; the categories are then averaged over the studies, a
    category absent from a study counting as 0.

    Returns
    -------
    list of dict
        ``{"prey": category, "percentage": share}``, largest first; empty
        when the species has no usable diet study.
    """
    studies = _fishbase_rows(diet, species_code)
    needed = {"DietCode", "DietPercent"}
    if studies.empty or "DietCode" not in studies.columns:
        return []
    if not needed <= set(diet_items.columns):
        return []
    if "SampleStage" in studies.columns:
        for stage in _FISHBASE_DIET_STAGES:
            of_stage = studies[studies["SampleStage"] == stage]
            if not of_stage.empty:
                studies = of_stage
                break

    items = diet_items[diet_items["DietCode"].isin(studies["DietCode"])]
    items = items[items["DietPercent"].notna() & (items["DietPercent"] > 0)]
    if items.empty:
        return []
    category = pd.Series("unknown", index=items.index, dtype=object)
    for column in ("FoodI", "FoodII", "FoodIII"):  # the finest one given wins
        if column in items.columns:
            category = items[column].where(items[column].notna(), category)
    shares = (
        items.assign(category=category)
        .groupby(["DietCode", "category"])["DietPercent"]
        .sum()
        .unstack(fill_value=0.0)
    )
    shares = shares.div(shares.sum(axis=1), axis=0) * 100.0
    mean = shares.mean(axis=0).sort_values(ascending=False, kind="stable")
    return [
        {"prey": str(prey), "percentage": round(float(share), 2)}
        for prey, share in mean.items()
    ]


def _fishbase_find_species(
    genus: str, species: str, timeout: int = 60
) -> Optional[Tuple[str, pd.Series]]:
    """Find a species in FishBase or SeaLifeBase by its binomial.

    The accepted names of both databases are tried first, so that a synonym in
    one can never win over an accepted name in the other. Only then are the
    synonyms tables read, and only rows the database marks as a plain
    ``synonym`` of a species are followed: a misapplied name was used for the
    species by mistake and names another one, and a subspecies or variety name
    is not the binomial asked for. A synonym that leads to more than one
    species, in one database or across the two, is refused with a warning.

    Returns
    -------
    (source, row) or None
        The database (``"fishbase"`` or ``"sealifebase"``) and the species
        table's row; None when the name is in neither or is ambiguous.
    """

    def accepted(source: str) -> pd.DataFrame:
        table = _fishbase_table("species", timeout=timeout, source=source)
        return table[(table["Genus"] == genus) & (table["Species"] == species)]

    for source in _FISHBASE_SOURCES:
        match = accepted(source)
        if not match.empty:
            return source, match.iloc[0]

    found = []
    for source in _FISHBASE_SOURCES:
        synonyms = _fishbase_table("synonyms", timeout=timeout, source=source)
        if not {"SynGenus", "SynSpecies", "SpecCode", "Status"} <= set(
            synonyms.columns
        ):
            continue
        rows = synonyms[
            (synonyms["SynGenus"] == genus)
            & (synonyms["SynSpecies"] == species)
            & (synonyms["Status"] == "synonym")
        ]
        if "TaxonLevel" in rows.columns:
            rows = rows[rows["TaxonLevel"].fillna("").str.lower() == "species"]
        if rows.empty:
            continue
        table = _fishbase_table("species", timeout=timeout, source=source)
        for code in rows["SpecCode"].dropna().unique():
            match = table[table["SpecCode"] == code]
            if not match.empty:  # a few synonyms point at no listed species
                found.append((source, match.iloc[0]))

    if len(found) > 1:
        names = ", ".join(
            f"{row['Genus']} {row['Species']} ({source})" for source, row in found
        )
        warnings.warn(
            f"{genus} {species} is a synonym of more than one species "
            f"({names}); give the accepted name."
        )
        return None
    return found[0] if found else None


def _fetch_fishbase_traits(
    scientific_name: str, cache: bool = True, timeout: int = 30
) -> Optional[FishBaseTraits]:
    """Fetch a species' traits from FishBase, or from SeaLifeBase.

    FishBase holds the fishes and SeaLifeBase all other marine life; both are
    read from the parquet snapshots of their tables (release
    ``FISHBASE_RELEASE``). The tables are downloaded once per process: about
    6 MB for a fish, as much again for a non-fish, and two more synonyms tables
    for a name that is not an accepted one. The first call therefore takes
    some seconds and later ones are local lookups.

    Parameters
    ----------
    scientific_name : str
        Scientific name (Genus species). A synonym is followed to its
        accepted species when it leads to exactly one.
    cache : bool
        Whether to use cached results
    timeout : int
        Download timeout in seconds, per attempt at a table. A download that
        fails for a passing reason is tried up to three times
        (:func:`_fishbase_download`).

    Returns
    -------
    FishBaseTraits or None
        Trait data if found, with ``source`` naming the database; None if the
        species is in neither database, its name is an ambiguous synonym, or
        the data could not be read (with a warning).

    Notes
    -----
    - Maximum length and habitat come from the species table.
    - The trophic level is the food-based one, else the diet-based one.
    - Growth is one real study, the one with the median K
      (:func:`_fishbase_growth`); ``growth_length_type`` says which length it
      measured, which for a non-fish is often a shell or carapace length.
    - Diet is an average over the diet studies, adults first
      (:func:`_fishbase_diet`).
    """
    # Check cache
    if cache:
        cached = _biodata_cache.get("fishbase", scientific_name)
        if cached is not None:
            return cached

    # Parse scientific name
    parts = scientific_name.split()
    if len(parts) < 2:
        warnings.warn(f"Invalid scientific name format: {scientific_name}")
        return None

    genus, species = parts[0], parts[1]

    try:
        found = _fishbase_find_species(genus, species, timeout=timeout)
        if found is None:
            # In neither database (or an ambiguous synonym)
            if cache:
                _biodata_cache.set("fishbase", scientific_name, None)
            return None

        source, row = found
        species_code = int(row["SpecCode"])
        traits = FishBaseTraits(species_code=species_code, source=source)
        traits.scientific_name = f"{row['Genus']} {row['Species']}"
        traits.max_length = _fishbase_number(row.get("Length"))
        habitat = row.get("DemersPelag")
        traits.habitat = str(habitat) if isinstance(habitat, str) and habitat else None

        def table(name: str) -> pd.DataFrame:
            return _fishbase_table(name, timeout=timeout, source=source)

        # Each of the rest is optional: one table failing must not lose the others.
        complete = True
        try:
            traits.trophic_level = _fishbase_trophic_level(
                table("ecology"), species_code
            )
        except Exception as e:
            warnings.warn(f"Failed to fetch ecology data: {e}")
            complete = False

        try:
            traits.diet_items = _fishbase_diet(
                table("diet"), table("diet_items"), species_code
            )
        except Exception as e:
            warnings.warn(f"Failed to fetch diet data: {e}")
            complete = False

        try:
            traits.growth_params, traits.growth_length_type = _fishbase_growth_study(
                table("popgrowth"), species_code
            )
        except Exception as e:
            warnings.warn(f"Failed to fetch growth data: {e}")
            complete = False

        # Cache only a complete result: after a failed table the next call
        # must try it again, not serve the gap for the cache's lifetime.
        if cache and complete:
            _biodata_cache.set("fishbase", scientific_name, traits)

        return traits

    except Exception as e:
        warnings.warn(f"Failed to query FishBase for {scientific_name}: {e}")
        return None


def _select_best_match(
    matches: List[Dict[str, Any]], common_name: str
) -> Dict[str, Any]:
    """Select best match from multiple WoRMS results.

    Uses heuristics to select the most likely correct species:
    1. Prefer exact vernacular name match
    2. Prefer accepted names over synonyms
    3. Prefer marine species
    4. Use highest AphiaID if tied (most recent)

    Parameters
    ----------
    matches : list of dict
        List of WoRMS records
    common_name : str
        Original common name query

    Returns
    -------
    dict
        Best matching record
    """
    if len(matches) == 1:
        return matches[0]

    # Score each match
    scored = []
    common_lower = common_name.lower().strip()

    for match in matches:
        score = 0

        # Check vernacular name match
        vernacular = match.get("vernacular", "").lower().strip()
        if vernacular == common_lower:
            score += 100

        # Prefer accepted names
        if match.get("status") == "accepted":
            score += 50

        # Prefer marine species
        if match.get("isMarine") == 1:
            score += 25

        # Use AphiaID as tiebreaker (higher = more recent)
        aphia_id = match.get("AphiaID", 0)
        score += aphia_id / 1000000.0  # Small contribution

        scored.append((score, match))

    # Return highest scoring match
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def _merge_species_data(
    worms_data: Dict[str, Any],
    obis_data: Optional[Dict[str, Any]] = None,
    fishbase_data: Optional[FishBaseTraits] = None,
    common_name: str = "",
) -> SpeciesInfo:
    """Merge data from multiple sources into SpeciesInfo.

    Parameters
    ----------
    worms_data : dict
        WoRMS taxonomic data
    obis_data : dict, optional
        OBIS occurrence summary
    fishbase_data : FishBaseTraits, optional
        FishBase trait data
    common_name : str
        Original common name query

    Returns
    -------
    SpeciesInfo
        Combined species information
    """
    info = SpeciesInfo(
        common_name=common_name,
        scientific_name=worms_data.get(
            "scientificname", worms_data.get("valid_name", "")
        ),
        aphia_id=worms_data.get("AphiaID", worms_data.get("valid_AphiaID", 0)),
        authority=worms_data.get("authority", ""),
    )

    # Add OBIS data
    if obis_data:
        info.occurrence_count = obis_data.get("total_occurrences")
        info.depth_range = obis_data.get("depth_range")
        info.depth_percentiles = obis_data.get("depth_percentiles")
        info.geographic_extent = obis_data.get("geographic_extent")

    # Add FishBase data
    if fishbase_data:
        info.trophic_level = fishbase_data.trophic_level
        info.diet_items = fishbase_data.diet_items if fishbase_data.diet_items else None
        info.growth_params = fishbase_data.growth_params
        info.max_length = fishbase_data.max_length
        info.habitat = fishbase_data.habitat
        info.traits_source = fishbase_data.source
        info.growth_length_type = fishbase_data.growth_length_type

    return info


# Note: _estimate_pb_from_growth and _estimate_qb_from_tl_pb are now
# imported from pypath.io.utils to avoid code duplication


# ============================================================================
# Main Public API
# ============================================================================


def get_species_info(
    common_name: str,
    include_occurrences: bool = True,
    include_traits: bool = True,
    strict: bool = False,
    cache: bool = True,
    timeout: int = 30,
) -> SpeciesInfo:
    """Get comprehensive species information from common name.

    Implements the workflow:
    1. Search WoRMS vernacular database for common name
    2. Get AphiaID and accepted scientific name
    3. Query OBIS for occurrence data (if include_occurrences=True)
    4. Query FishBase for trait data (if include_traits=True)

    Parameters
    ----------
    common_name : str
        Common/vernacular name of species (e.g., "Atlantic cod")
    include_occurrences : bool
        Whether to fetch OBIS occurrence data
    include_traits : bool
        Whether to fetch FishBase trait data
    strict : bool
        What a failure to fetch the occurrence or trait data does: if True
        it is raised; if False it is a warning and the record comes without
        those data. The species itself is needed either way (see Notes).
    cache : bool
        Whether to use cached results
    timeout : int
        API request timeout in seconds

    Returns
    -------
    SpeciesInfo
        Dataclass containing all retrieved information

    Raises
    ------
    SpeciesNotFoundError
        If WoRMS has no species of that name.
    APIConnectionError
        If WoRMS cannot be reached or does not answer; in strict mode also
        if OBIS or FishBase does not.
    ImportError
        If a library the lookup needs is not installed: ``requests`` and
        ``pyworms`` for the species itself; in strict mode also ``pyobis``
        for the occurrences.

    Notes
    -----
    The species itself (steps 1 and 2) has nothing to fall back on, so what
    keeps it from an answer is raised as it is, strict or not: a missing
    library is not a failed connection, and a service that does not answer
    is not a species that does not exist. ``strict`` is about the occurrence
    and trait data, which a record can do without.

    Example
    -------
    >>> from pypath.io.biodata import get_species_info
    >>> info = get_species_info("Atlantic cod")
    >>> print(info.scientific_name)
    'Gadus morhua'
    >>> print(info.trophic_level)
    4.4
    >>> print(f"Found {info.occurrence_count} OBIS records")
    """
    # Step 1: Search WoRMS by common name. Each error of steps 1 and 2 says
    # which name and why, and is the caller's as it is (see Notes).
    matches = _fetch_worms_vernacular(common_name, cache=cache, timeout=timeout)

    # Handle multiple matches
    if len(matches) > 1:
        best_match = _select_best_match(matches, common_name)
    else:
        best_match = matches[0]

    aphia_id = best_match.get("AphiaID")

    # Step 2: Get accepted name from AphiaID
    worms_data = _fetch_worms_accepted(aphia_id, cache=cache, timeout=timeout)

    scientific_name = worms_data.get("scientificname", worms_data.get("valid_name", ""))

    # Step 3: Query OBIS (optional)
    obis_data = None
    if include_occurrences:
        try:
            obis_data = _fetch_obis_occurrences(
                scientific_name, cache=cache, timeout=timeout
            )
        except Exception as e:
            if strict:
                raise
            warnings.warn(f"Failed to fetch OBIS data: {e}")

    # Step 4: Query FishBase (optional)
    fishbase_data = None
    if include_traits:
        try:
            fishbase_data = _fetch_fishbase_traits(
                scientific_name, cache=cache, timeout=timeout
            )
        except Exception as e:
            if strict:
                raise
            warnings.warn(f"Failed to fetch FishBase data: {e}")

    # Step 5: Merge all data
    info = _merge_species_data(
        worms_data=worms_data,
        obis_data=obis_data,
        fishbase_data=fishbase_data,
        common_name=common_name,
    )

    return info


def batch_get_species_info(
    common_names: List[str],
    include_occurrences: bool = True,
    include_traits: bool = True,
    strict: bool = False,
    cache: bool = True,
    max_workers: int = 5,
    timeout: int = 30,
) -> pd.DataFrame:
    """Get species information for multiple species in parallel.

    Uses ThreadPoolExecutor to fetch data for multiple species concurrently.

    Parameters
    ----------
    common_names : list of str
        List of common/vernacular names
    include_occurrences : bool
        Whether to fetch OBIS occurrence data
    include_traits : bool
        Whether to fetch FishBase trait data
    strict : bool
        If True, raise on any failure. If False, continue with partial data.
    cache : bool
        Whether to use cached results
    max_workers : int
        Maximum number of concurrent API requests
    timeout : int
        API request timeout per species

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per species, columns for all retrieved data.
        A name that could not be fetched has no row; a warning gives each
        such name with its reason.

    Raises
    ------
    ImportError
        If no species was fetched and a library the lookup needs is not
        installed.
    SpeciesNotFoundError
        If no species was fetched because no name is one WoRMS knows.
    APIConnectionError
        If no species was fetched and a name got no answer (it may be found
        at the next try). The message gives each name with its reason.

    Example
    -------
    >>> from pypath.io.biodata import batch_get_species_info
    >>> species = ["Atlantic cod", "Herring", "Sprat"]
    >>> df = batch_get_species_info(species)
    >>> print(df[['common_name', 'scientific_name', 'trophic_level']])
    """
    results = []
    errors = []

    def fetch_single(name):
        try:
            return get_species_info(
                name,
                include_occurrences=include_occurrences,
                include_traits=include_traits,
                strict=strict,
                cache=cache,
                timeout=timeout,
            )
        except Exception as e:
            errors.append((name, e))
            return None

    # Fetch in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_name = {
            executor.submit(fetch_single, name): name for name in common_names
        }

        for future in as_completed(future_to_name):
            result = future.result()
            if result is not None:
                results.append(result)

    # Report errors, each name with its reason
    reasons = [f"{name}: {err}" for name, err in errors]
    if errors and not results:
        # By cause: without a library no lookup can work; a name that got no
        # answer may be found at the next try; otherwise no name is a species.
        missing = [err for _, err in errors if isinstance(err, ImportError)]
        if missing:
            raise missing[0]
        message = "Failed to fetch any species:\n" + "\n".join(reasons)
        if all(isinstance(err, SpeciesNotFoundError) for _, err in errors):
            raise SpeciesNotFoundError(message)
        raise APIConnectionError(message)
    elif errors:
        warnings.warn(f"Failed to fetch {len(errors)} species: " + "; ".join(reasons))

    # Convert to DataFrame
    if not results:
        return pd.DataFrame()

    data = []
    for info in results:
        row = {
            "common_name": info.common_name,
            "scientific_name": info.scientific_name,
            "aphia_id": info.aphia_id,
            "authority": info.authority,
            "trophic_level": info.trophic_level,
            "max_length": info.max_length,
            "occurrence_count": info.occurrence_count,
            "habitat": info.habitat,
            "traits_source": info.traits_source,
            "growth_length_type": info.growth_length_type,
        }

        # Add growth params as separate columns
        if info.growth_params:
            row["k"] = info.growth_params.get("K")
            row["loo"] = info.growth_params.get("Loo")
            row["to"] = info.growth_params.get("to")
        else:
            row["k"] = None
            row["loo"] = None
            row["to"] = None

        # Add depth range as separate columns
        if info.depth_range:
            row["min_depth"] = info.depth_range[0]
            row["max_depth"] = info.depth_range[1]
        else:
            row["min_depth"] = None
            row["max_depth"] = None

        # Store diet items as string for now (can be parsed later)
        if info.diet_items:
            row["diet_items"] = str(info.diet_items)
        else:
            row["diet_items"] = None

        data.append(row)

    df = pd.DataFrame(data)
    return df


def biodata_to_rpath(
    species_data: Union[SpeciesInfo, pd.DataFrame],
    group_names: Optional[List[str]] = None,
    biomass_estimates: Optional[Dict[str, float]] = None,
    area_km2: float = 1000.0,
) -> RpathParams:
    """Convert biodiversity data to RpathParams format.

    Creates an Rpath parameter structure using trait data from
    biodiversity databases. Follows the ecobase_to_rpath() pattern.

    Parameters
    ----------
    species_data : SpeciesInfo or pd.DataFrame
        Species information from get_species_info() or batch_get_species_info()
    group_names : list of str, optional
        Custom group names. If None, uses scientific names.
    biomass_estimates : dict, optional
        Manual biomass estimates {group_name: biomass}.
        If not provided, uses occurrence density as proxy.
    area_km2 : float
        Ecosystem area in km² for biomass normalization

    Returns
    -------
    RpathParams
        Parameter structure ready for balancing

    Example
    -------
    >>> from pypath.io.biodata import batch_get_species_info, biodata_to_rpath
    >>> df = batch_get_species_info(["Cod", "Herring", "Sprat"])
    >>> params = biodata_to_rpath(
    ...     df,
    ...     biomass_estimates={'Cod': 2.0, 'Herring': 5.0, 'Sprat': 8.0}
    ... )
    >>> from pypath.core.ecopath import rpath
    >>> balanced = rpath(params)

    Notes
    -----
    Mapping from FishBase/OBIS to Rpath parameters:
    - PB: Estimated from growth parameter K (VBGF)
    - QB: Estimated from trophic level and P/B (Palomares & Pauly)
    - Biomass: From manual estimates or OBIS density
    - Diet: From FishBase diet composition (simplified)
    - TL: From FishBase ecology data
    """
    # Convert single SpeciesInfo to DataFrame
    if isinstance(species_data, SpeciesInfo):
        species_data = pd.DataFrame(
            [
                {
                    "common_name": species_data.common_name,
                    "scientific_name": species_data.scientific_name,
                    "trophic_level": species_data.trophic_level,
                    "k": (
                        species_data.growth_params.get("K")
                        if species_data.growth_params
                        else None
                    ),
                    "traits_source": species_data.traits_source,
                }
            ]
        )

    if species_data.empty:
        raise ValueError("No species data provided")

    # Use scientific names as default group names
    if group_names is None:
        group_names = species_data["scientific_name"].tolist()

    # All are consumers by default (type=0)
    group_types = [0] * len(group_names)

    # Create basic RpathParams structure
    params = create_rpath_params(groups=group_names, types=group_types)

    # Fill in parameters
    for i, (_, row) in enumerate(species_data.iterrows()):
        group_name = group_names[i] if i < len(group_names) else row["scientific_name"]

        # Biomass
        if biomass_estimates and group_name in biomass_estimates:
            params.model.loc[i, "Biomass"] = biomass_estimates[group_name]
        else:
            # Use occurrence count as proxy (normalized)
            if "occurrence_count" in row and pd.notna(row["occurrence_count"]):
                # Very rough proxy: occurrences per 1000 km²
                proxy_biomass = row["occurrence_count"] / (area_km2 / 1000.0) / 100.0
                params.model.loc[i, "Biomass"] = max(0.01, proxy_biomass)
                warnings.warn(
                    f"Using occurrence-based proxy for {group_name} biomass. "
                    "Provide biomass_estimates for better results."
                )
            else:
                params.model.loc[i, "Biomass"] = np.nan

        # P/B from growth parameter K, for fish only. The 2.5 x K rule comes
        # from fish: it gives a seal several times the P/B an Ecopath model
        # uses. A SeaLifeBase species keeps P/B (and so Q/B) blank, to enter by
        # hand. A table without the source column is taken as fish, as before.
        source = row.get("traits_source")
        # "Is it missing?" comes first: pd.NA cannot be compared.
        from_fish = source is None or bool(pd.isna(source)) or source == "fishbase"
        if "k" in row and pd.notna(row["k"]) and from_fish:
            pb = estimate_pb_from_growth(row["k"])
            params.model.loc[i, "PB"] = pb
        else:
            params.model.loc[i, "PB"] = np.nan

        # Q/B from trophic level and P/B
        if "trophic_level" in row and pd.notna(row["trophic_level"]):
            tl = row["trophic_level"]
            pb = params.model.loc[i, "PB"]
            if pd.notna(pb):
                qb = estimate_qb_from_tl_pb(tl, pb)
                params.model.loc[i, "QB"] = qb
            else:
                params.model.loc[i, "QB"] = np.nan
        else:
            params.model.loc[i, "QB"] = np.nan

        # Default unassimilated consumption
        params.model.loc[i, "Unassim"] = 0.2

    # Add a detritus group
    detritus_name = "Detritus"
    det_params = create_rpath_params(
        groups=group_names + [detritus_name], types=group_types + [2]
    )

    # Copy existing data
    for col in params.model.columns:
        if col in det_params.model.columns:
            det_params.model.loc[: len(group_names) - 1, col] = params.model[col].values

    # Set detritus parameters
    det_params.model.loc[len(group_names), "DetInput"] = 1.0

    # Every group's deaths and egestion go to the detritus group; without a
    # fate Ecopath exports them, and the detritus every group eats below
    # would come only from DetInput
    det_params.model[detritus_name] = 0.0
    det_params.model.loc[det_params.model["Type"] != 2, detritus_name] = 1.0

    # Initialize diet matrix (simplified - set to detritus by default)
    # In practice, would use FishBase diet items
    diet_groups = det_params.diet["Group"].tolist()
    if detritus_name in diet_groups:
        det_idx = diet_groups.index(detritus_name)
        for predator in group_names:
            if predator in det_params.diet.columns:
                det_params.diet.loc[det_idx, predator] = 1.0

    warnings.warn(
        "Diet matrix initialized with simple detritus diet. "
        "Use FishBase diet_items data for more accurate diet composition."
    )

    params = det_params
    params.model_name = "Biodiversity Data Model"

    return params


# ============================================================================
# Utility Functions
# ============================================================================


def clear_cache():
    """Clear the global biodiversity data cache.

    Example
    -------
    >>> from pypath.io.biodata import clear_cache
    >>> clear_cache()
    """
    _biodata_cache.clear()


def get_cache_stats() -> Dict[str, Union[int, float]]:
    """Get statistics about the global cache.

    Returns
    -------
    dict
        Cache statistics including size, hits, misses, hit_rate

    Example
    -------
    >>> from pypath.io.biodata import get_cache_stats
    >>> stats = get_cache_stats()
    >>> print(f"Cache hit rate: {stats['hit_rate']:.2%}")
    """
    return _biodata_cache.stats()


def auto_populate_taxonomy(
    rpath,
    group_species_map: dict,
    proportions: dict = None,
) -> "TaxonomyData":
    """Auto-populate taxonomy data from species names using WoRMS/FishBase.

    Parameters
    ----------
    rpath : Rpath
        Balanced Ecopath model output (pypath.core.ecopath.Rpath).
        Used to look up group indices by name (rpath.Group).
    group_species_map : dict[str, list[str]]
        {group_name: [species_name, ...]}. Names can be common or scientific.
    proportions : dict[str, list[float]], optional
        {group_name: [proportion, ...]}. Must sum to 1.0 per group.
        If None, defaults to equal split (1/n).

    Returns
    -------
    TaxonomyData
        Populated taxonomy data with species records and group assignments.
    """
    from concurrent.futures import ThreadPoolExecutor

    from pypath.io.ewemdb import TaxonomyData, TaxonomyRecord

    # Collect unique species across all groups
    species_to_info = {}
    species_to_worms = {}

    all_species = []
    for names in group_species_map.values():
        all_species.extend(names)
    unique_species = list(dict.fromkeys(all_species))  # preserve order, dedup

    # Look up each species (parallel via ThreadPoolExecutor)
    def _fetch_one(name):
        try:
            info = get_species_info(name, include_occurrences=False)
        except Exception as e:
            logger.warning("Species lookup failed for %r: %s", name, e)
            return name, None, {}
        try:
            worms_record = _fetch_worms_accepted(info.aphia_id)
        except Exception as e:
            logger.warning("WoRMS classification lookup failed for %r: %s", name, e)
            worms_record = {}
        return name, info, worms_record

    with ThreadPoolExecutor(max_workers=5) as executor:
        for name, info, worms in executor.map(_fetch_one, unique_species):
            if info is not None:
                species_to_info[name] = info
                species_to_worms[name] = worms

    # Build TaxonomyRecords
    taxa = []
    name_to_taxon_id = {}
    taxon_counter = 0

    for name in unique_species:
        if name not in species_to_info:
            continue
        info = species_to_info[name]
        worms = species_to_worms.get(name, {})

        taxon_counter += 1
        name_to_taxon_id[name] = taxon_counter

        sci_name = info.scientific_name
        species_part = sci_name.split(" ", 1)[1] if " " in sci_name else ""

        taxonomy = {
            "class_name": str(worms.get("class", "") or ""),
            "order_name": str(worms.get("order", "") or ""),
            "family_name": str(worms.get("family", "") or ""),
            "genus_name": str(worms.get("genus", "") or ""),
            "species_name": species_part,
        }

        external_keys = {"aphia_id": info.aphia_id}

        traits = {
            "max_length": info.max_length,
            # Winf is the asymptotic weight. The lookup has only the
            # asymptotic length Loo (cm, in SpeciesInfo.growth_params), and
            # no length-weight relation to convert it, so it stays empty.
            "winf": None,
            "vbgf_k": (info.growth_params.get("K") if info.growth_params else None),
            "mean_weight": None,
            "mean_length": None,
            "mean_lifespan": None,
            "vulnerability_index": None,
        }

        taxa.append(
            TaxonomyRecord(
                taxon_id=taxon_counter,
                scientific_name=sci_name,
                common_name=info.common_name,
                taxonomy=taxonomy,
                external_keys=external_keys,
                traits=traits,
                metadata={},
                source_name="PyPath-biodata",
                source_key=str(info.aphia_id),
            )
        )

    # Build group_assignments
    group_rows = []
    for group_name, species_names in group_species_map.items():
        # Look up EcopathGroupID (0-based index + 1)
        matches = np.where(rpath.Group == group_name)[0]
        if len(matches) == 0:
            logger.warning("Group %r not found in rpath.Group, skipping", group_name)
            continue
        group_id = int(matches[0]) + 1  # 0-based -> 1-based

        # Filter to successfully looked-up species
        valid_names = [n for n in species_names if n in name_to_taxon_id]
        if not valid_names:
            continue

        n = len(valid_names)
        group_props = None
        if proportions and group_name in proportions:
            group_props = proportions[group_name]
        else:
            group_props = [1.0 / n] * n

        for i, name in enumerate(valid_names):
            prop = group_props[i] if i < len(group_props) else 1.0 / n
            group_rows.append(
                {
                    "TaxonID": name_to_taxon_id[name],
                    "EcopathGroupID": group_id,
                    "Proportion": prop,
                    "PropCatch": prop,
                }
            )

    group_assignments = (
        pd.DataFrame(
            group_rows,
            columns=["TaxonID", "EcopathGroupID", "Proportion", "PropCatch"],
        )
        if group_rows
        else pd.DataFrame(
            columns=["TaxonID", "EcopathGroupID", "Proportion", "PropCatch"]
        )
    )

    stanza_assignments = pd.DataFrame(columns=["TaxonID", "StanzaID"])

    return TaxonomyData(
        taxa=taxa,
        group_assignments=group_assignments,
        stanza_assignments=stanza_assignments,
    )


# ============================================================================
# Taxonomy Integration Functions (Phase 1B.2)
# ============================================================================


def integrate_taxonomy_with_biodata(
    species_info: Union[SpeciesInfo, pd.DataFrame],
) -> "pypath.core.taxonomy.TaxonomyLinkage":
    """Convert biodata results to TaxonomyLinkage objects.

    Transforms output from get_species_info() or batch_get_species_info()
    into TaxonomyLinkage containers with resolved taxa. Facilitates
    integration between biodata and taxonomy modules.

    Parameters
    ----------
    species_info : SpeciesInfo or pd.DataFrame
        Species information from biodiversity lookups

    Returns
    -------
    pypath.core.taxonomy.TaxonomyLinkage
        Taxonomy container with resolved taxa and metadata

    Raises
    ------
    ImportError
        If pypath.core.taxonomy is not available
    ValueError
        If species_info is empty

    Example
    -------
    >>> from pypath.io.biodata import get_species_info, integrate_taxonomy_with_biodata
    >>> info = get_species_info("Atlantic cod")
    >>> taxonomy_link = integrate_taxonomy_with_biodata(info)
    >>> print(taxonomy_link.scientific_name)
    'Gadus morhua'
    """
    if TYPE_CHECKING:
        from pypath.core.taxonomy import TaxonomyLinkage

    try:
        from pypath.core.taxonomy import TaxonomyLinkage
    except ImportError as e:
        raise ImportError("pypath.core.taxonomy module not available") from e

    # Convert single SpeciesInfo to DataFrame for consistent handling
    if isinstance(species_info, SpeciesInfo):
        data = [
            {
                "scientific_name": species_info.scientific_name,
                "common_name": species_info.common_name,
                "aphia_id": species_info.aphia_id,
                "trophic_level": species_info.trophic_level,
            }
        ]
        df = pd.DataFrame(data)
    else:
        if isinstance(species_info, pd.DataFrame) and species_info.empty:
            raise ValueError("No species data provided")
        df = species_info

    # Create TaxonomyLinkage object(s)
    linkages = []
    for _, row in df.iterrows():
        linkage = TaxonomyLinkage(
            scientific_name=row.get("scientific_name"),
            common_name=row.get("common_name"),
            aphia_id=row.get("aphia_id"),
            source="biodata",
        )
        linkages.append(linkage)

    # Return single or collection based on input
    if len(linkages) == 1:
        return linkages[0]
    return linkages


def resolve_worms_taxonomy(
    scientific_name: str,
    include_hierarchy: bool = True,
    timeout: int = 30,
) -> Optional[Dict]:
    """Resolve full WoRMS taxonomic hierarchy for a species.

    Queries WoRMS record API to extract complete taxonomic hierarchy
    (kingdom, phylum, class, order, family, genus, species).

    Parameters
    ----------
    scientific_name : str
        Scientific name to resolve (e.g., "Gadus morhua")
    include_hierarchy : bool, optional
        Whether to include full hierarchy fields (default True)
    timeout : int, optional
        API request timeout in seconds (default 30)

    Returns
    -------
    dict or None
        Dictionary with taxonomy fields:
        {
            'kingdom': str,
            'phylum': str,
            'class': str,
            'order': str,
            'family': str,
            'genus': str,
            'species': str,
            'worms_aphia_id': int,
            'match_confidence': float
        }
        Returns None if species not found

    Raises
    ------
    ImportError
        If pyworms is not installed and HAS_PYWORMS is False

    Example
    -------
    >>> from pypath.io.biodata import resolve_worms_taxonomy
    >>> hierarchy = resolve_worms_taxonomy("Gadus morhua")
    >>> if hierarchy:
    ...     print(f"Family: {hierarchy['family']}")
    ...     print(f"AphiaID: {hierarchy['worms_aphia_id']}")
    """
    if not HAS_PYWORMS:
        logger.warning("pyworms not installed; resolve_worms_taxonomy() is a stub")
        return None

    try:
        record = pyworms.get_record(scientific_name, timeout=timeout)
    except Exception as e:
        logger.debug("WoRMS lookup failed for %r: %s", scientific_name, e)
        return None

    if not record:
        return None

    result = {
        "worms_aphia_id": record.get("AphiaID"),
        "match_confidence": 0.95 if record.get("match_type") == "exact" else 0.70,
    }

    if include_hierarchy:
        result.update(
            {
                "kingdom": record.get("kingdom") or "",
                "phylum": record.get("phylum") or "",
                "class": record.get("class") or "",
                "order": record.get("order") or "",
                "family": record.get("family") or "",
                "genus": record.get("genus") or "",
                "species": record.get("species") or "",
            }
        )

    return result


def batch_resolve_worms_taxonomy(
    scientific_names: List[str],
    include_hierarchy: bool = True,
    max_workers: int = 5,
    timeout: int = 30,
) -> pd.DataFrame:
    """Batch resolve WoRMS taxonomy for multiple species.

    Efficiently resolves taxonomic hierarchy for many species using
    ThreadPoolExecutor for parallel API queries.

    Parameters
    ----------
    scientific_names : list of str
        Species names to resolve
    include_hierarchy : bool, optional
        Whether to include full hierarchy (default True)
    max_workers : int, optional
        Number of parallel threads (default 5)
    timeout : int, optional
        API timeout per request in seconds (default 30)

    Returns
    -------
    pd.DataFrame
        Results with columns:
        - scientific_name: Input species name
        - kingdom, phylum, class, order, family, genus, species: Taxonomy
        - worms_aphia_id: WoRMS identifier
        - match_confidence: Confidence score [0, 1]

    Example
    -------
    >>> from pypath.io.biodata import batch_resolve_worms_taxonomy
    >>> names = ["Gadus morhua", "Clupea harengus", "Sprattus sprattus"]
    >>> df = batch_resolve_worms_taxonomy(names)
    >>> print(df[['scientific_name', 'family', 'worms_aphia_id']])
    """
    results = []

    def _resolve_one(name):
        try:
            hierarchy = resolve_worms_taxonomy(
                name,
                include_hierarchy=include_hierarchy,
                timeout=timeout,
            )
            if hierarchy:
                hierarchy["scientific_name"] = name
                return hierarchy
            else:
                return {"scientific_name": name}
        except Exception as e:
            logger.debug("Batch resolve failed for %r: %s", name, e)
            return {"scientific_name": name}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_resolve_one, name): name for name in scientific_names
        }
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                name = futures[future]
                logger.warning("Failed to resolve %r: %s", name, e)
                results.append({"scientific_name": name})

    df = pd.DataFrame(results)
    # Reorder columns for better readability
    cols = ["scientific_name"]
    if include_hierarchy:
        cols.extend(
            ["kingdom", "phylum", "class", "order", "family", "genus", "species"]
        )
    cols.extend(["worms_aphia_id", "match_confidence"])
    available_cols = [c for c in cols if c in df.columns]
    return df[available_cols]


def sync_taxonomy_with_rpath(
    rpath_params: "pypath.core.params.RpathParams",
    taxonomy_linkage: "pypath.core.taxonomy.TaxonomyLinkage",
) -> "pypath.core.params.RpathParams":
    """Add taxonomy information to RpathParams from TaxonomyLinkage.

    Enriches Rpath model parameters with taxonomic metadata including
    resolved taxa, hierarchy levels, and external identifiers.

    Parameters
    ----------
    rpath_params : pypath.core.params.RpathParams
        Ecopath model parameters to enhance
    taxonomy_linkage : pypath.core.taxonomy.TaxonomyLinkage or list
        Resolved taxonomy objects (single or list)

    Returns
    -------
    pypath.core.params.RpathParams
        Modified RpathParams with taxonomy information added

    Raises
    ------
    ImportError
        If pypath.core.taxonomy or pypath.core.params not available
    ValueError
        If rpath_params is not RpathParams instance

    Example
    -------
    >>> from pypath.core.params import create_rpath_params
    >>> from pypath.io.biodata import integrate_taxonomy_with_biodata, sync_taxonomy_with_rpath
    >>> from pypath.io.biodata import batch_get_species_info
    >>> params = create_rpath_params(groups=["Cod", "Herring"], types=[0, 0])
    >>> species_df = batch_get_species_info(["Gadus morhua", "Clupea harengus"])
    >>> tax_link = integrate_taxonomy_with_biodata(species_df)
    >>> params_enriched = sync_taxonomy_with_rpath(params, tax_link)
    """
    # RpathParams is imported at module level. A function-local import under
    # TYPE_CHECKING would make the name local and raise UnboundLocalError here.
    if not isinstance(rpath_params, RpathParams):
        raise ValueError("rpath_params must be an RpathParams instance")

    # Add taxonomy column if not present
    if "taxonomy_linkage" not in rpath_params.model.columns:
        rpath_params.model["taxonomy_linkage"] = None

    # Handle both single and list of TaxonomyLinkage objects
    linkages = (
        taxonomy_linkage if isinstance(taxonomy_linkage, list) else [taxonomy_linkage]
    )

    for i, linkage in enumerate(linkages):
        if i < len(rpath_params.model):
            rpath_params.model.loc[i, "taxonomy_linkage"] = linkage

    logger.info("Synchronized taxonomy with %d groups", len(linkages))
    return rpath_params

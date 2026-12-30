"""
EwE Database (ewemdb) file reader for PyPath.

This module provides functions to read Ecopath with Ecosim database files
(.ewemdb format), which are Microsoft Access database files.

The ewemdb format is the native file format for EwE 6.x software.
These files contain all model parameters, diet matrices, time series,
and simulation settings.

Requirements:
    - pyodbc (Windows with Access drivers)
    - pypyodbc (alternative)
    - or: mdbtools + pandas (Linux/Mac)

Functions:
- read_ewemdb(filepath): Read an ewemdb file and return RpathParams
- list_ewemdb_tables(filepath): List all tables in the database
- read_ewemdb_table(filepath, table): Read a specific table as DataFrame

Example:
    >>> from pypath.io.ewemdb import read_ewemdb
    >>> params = read_ewemdb("my_model.ewemdb")
    >>> from pypath.core.ecopath import rpath
    >>> balanced = rpath(params)
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from pypath.core.params import RpathParams, create_rpath_params

if TYPE_CHECKING:
    from pypath.core.ecosim import RsimForcing, RsimScenario
    from pypath.core.ecotracer import EcotracerParams
    from pypath.core.fleet_dynamics import FleetEconParams
    from pypath.core.mediation import MediationCollection
    from pypath.core.sampling import SampleContainer
    from pypath.core.timeseries import EweTimeSeriesCollection
    from pypath.spatial.ecospace_params import EcospaceGrid, EcospaceParams
    from pypath.spatial.mpa import MPAConfig

logger = logging.getLogger(__name__)

_SAFE_SQL_IDENT = re.compile(r"^[a-zA-Z0-9_ ]+$")

# File extensions of EwE / MS Access databases (defined once in core.constants)
from pypath.core.constants import EWE_DB_SUFFIXES, EWE_MISSING  # noqa: E402
from pypath.io import _csv_bundle_reader, ewe_sqlite  # noqa: E402
from pypath.io._table_csv import number_columns, read_table_csv  # noqa: E402

# Shared month abbreviation → number map (English + common non-English).
_MONTH_NAME_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
    # Non-English abbreviations (French, Spanish, etc.)
    "janv": 1,
    "fev": 2,
    "avr": 4,
    "mai": 5,
    "juin": 6,
    "juil": 7,
    "aou": 8,
    "ene": 1,
    "abr": 4,
    "ago": 8,
    "dic": 12,
}


def _validate_sql_identifier(name: str, kind: str = "identifier") -> None:
    """Reject names that could enable SQL injection."""
    if not _SAFE_SQL_IDENT.match(name):
        raise ValueError(f"Unsafe SQL {kind} name rejected: {name!r}")


@dataclass
class TaxonomyRecord:
    """A single species/taxon entry from EcopathTaxon."""

    taxon_id: int
    scientific_name: str
    common_name: str
    taxonomy: dict
    external_keys: dict
    traits: dict
    metadata: dict = field(default_factory=dict)
    source_name: str = ""
    source_key: str = ""


@dataclass
class TaxonomyData:
    """Complete taxonomy data from an EwE model."""

    taxa: list
    group_assignments: "pd.DataFrame"
    stanza_assignments: "pd.DataFrame"


@dataclass
class ValueChainData:
    """Raw EwE value chain tables as DataFrames for round-trip I/O."""

    parameters: "pd.DataFrame | None" = None
    units: "pd.DataFrame | None" = None
    economic_units: "pd.DataFrame | None" = None
    producers: "pd.DataFrame | None" = None
    processors: "pd.DataFrame | None" = None
    distributors: "pd.DataFrame | None" = None
    wholesalers: "pd.DataFrame | None" = None
    retailers: "pd.DataFrame | None" = None
    consumers: "pd.DataFrame | None" = None
    links: "pd.DataFrame | None" = None
    link_defaults: "pd.DataFrame | None" = None
    link_landings: "pd.DataFrame | None" = None
    oop_storables: "pd.DataFrame | None" = None
    producer_defaults: "pd.DataFrame | None" = None
    processing_defaults: "pd.DataFrame | None" = None
    distribution_defaults: "pd.DataFrame | None" = None
    wholesaler_defaults: "pd.DataFrame | None" = None
    retailer_defaults: "pd.DataFrame | None" = None
    consumer_defaults: "pd.DataFrame | None" = None
    flow_diagram: "pd.DataFrame | None" = None
    flow_positions: "pd.DataFrame | None" = None


_VALUE_CHAIN_TABLES = {
    "oop_storables": "cOOPStorable",
    "parameters": "cParameters",
    "units": "cUnit",
    "economic_units": "cEconomicUnit",
    "producers": "cProducerUnit",
    "processors": "cProcessingUnit",
    "distributors": "cDistributionUnit",
    "wholesalers": "cWholesalerUnit",
    "retailers": "cRetailerUnit",
    "consumers": "cConsumerUnit",
    "producer_defaults": "cProducerUnitDefault",
    "processing_defaults": "cProcessingUnitDefault",
    "distribution_defaults": "cDistributionUnitDefault",
    "wholesaler_defaults": "cWholesalerUnitDefault",
    "retailer_defaults": "cRetailerUnitDefault",
    "consumer_defaults": "cConsumerUnitDefault",
    "links": "cLink",
    "link_defaults": "cLinkDefault",
    "link_landings": "cLinkLandings",
    "flow_diagram": "cFlowDiagram",
    "flow_positions": "cFlowPosition",
}


_VALUE_CHAIN_TABLE_ALIASES = {
    "cProducerUnitDefault": "cProducerDefault",
    "cProcessingUnitDefault": "cProcessingDefault",
    "cDistributionUnitDefault": "cDistributionDefault",
    "cWholesalerUnitDefault": "cWholesalerDefault",
    "cRetailerUnitDefault": "cRetailerDefault",
    "cConsumerUnitDefault": "cConsumerDefault",
}

# Try to import database drivers
HAS_PYODBC = False
HAS_PYPYODBC = False
HAS_MDB_TOOLS = False

try:
    import pyodbc

    HAS_PYODBC = True
except ImportError:
    pass

if not HAS_PYODBC:
    try:
        import pypyodbc as pyodbc

        HAS_PYPYODBC = True
    except ImportError:
        pass

# Check for mdb-tools (Linux/Mac)
if shutil.which("mdb-tables"):
    HAS_MDB_TOOLS = True


class EwEDatabaseError(Exception):
    """Exception for EwE database errors."""

    pass


def _get_connection_string(filepath: str) -> str:
    """Get ODBC connection string for Access database.

    Parameters
    ----------
    filepath : str
        Path to the ewemdb file

    Returns
    -------
    str
        ODBC connection string
    """
    filepath = str(Path(filepath).resolve())

    # Try different Access drivers
    drivers = [
        "Microsoft Access Driver (*.mdb, *.accdb)",
        "Microsoft Access Driver (*.mdb)",
        "{Microsoft Access Driver (*.mdb, *.accdb)}",
        "{Microsoft Access Driver (*.mdb)}",
    ]

    if HAS_PYODBC:
        available_drivers = pyodbc.drivers()
        for driver in drivers:
            clean_driver = driver.strip("{}")
            if clean_driver in available_drivers or driver in available_drivers:
                return f"DRIVER={{{clean_driver}}};DBQ={filepath};"

    # Default to most common driver
    return f"DRIVER={{Microsoft Access Driver (*.mdb, *.accdb)}};DBQ={filepath};"


def _read_mdb_with_tools(filepath: str, table: str) -> pd.DataFrame:
    """Read Access table using mdb-tools (Linux/Mac).

    Parameters
    ----------
    filepath : str
        Path to the database file
    table : str
        Table name to read

    Returns
    -------
    pd.DataFrame
        Table data as DataFrame

    Raises
    ------
    EwEDatabaseError
        If file path is invalid or table read fails
    ValueError
        If inputs contain invalid characters
    """
    filepath_obj = Path(filepath).resolve()
    if not filepath_obj.exists():
        raise EwEDatabaseError(f"Database file not found: {filepath}")
    result = subprocess.run(
        ["mdb-export", str(filepath_obj), table],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise EwEDatabaseError(
            f"mdb-export failed for table '{table}': {result.stderr.strip()}"
        )
    if not result.stdout.strip():
        return pd.DataFrame()
    return read_table_csv(result.stdout)


def _try_read_table_variants(
    filepath: str, candidates: List[str]
) -> Optional[pd.DataFrame]:
    """Try reading a list of table name variants and return the first successful DataFrame.

    This centralizes the heuristics for common table name variants found across different EwE
    versions and exported DBs (plural/singular, spaces/underscores, Table suffixes, etc.).

    Parameters
    ----------
    filepath : str
        Path to the EwE database file
    candidates : list
        Candidate table names to try in order

    Returns
    -------
    pd.DataFrame or None
        The first DataFrame read successfully, or None if none succeed.
    """
    for tbl in candidates:
        try:
            df = read_ewemdb_table(filepath, tbl)
            if df is not None:
                return df
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            continue
    return None


def _list_mdb_tables(filepath: str) -> List[str]:
    """List tables using mdb-tools.

    Parameters
    ----------
    filepath : str
        Path to the database file

    Returns
    -------
    list
        List of table names

    Raises
    ------
    EwEDatabaseError
        If file path is invalid or listing fails
    """

    # Validate filepath
    filepath_obj = Path(filepath).resolve()
    if not filepath_obj.exists():
        raise EwEDatabaseError(f"Database file not found: {filepath}")
    if not filepath_obj.is_file():
        raise EwEDatabaseError(f"Path is not a file: {filepath}")
    if filepath_obj.suffix.lower() not in EWE_DB_SUFFIXES:
        raise EwEDatabaseError(
            f"Invalid database file extension: {filepath_obj.suffix}"
        )

    # Use absolute path string for subprocess
    safe_filepath = str(filepath_obj)

    result = subprocess.run(
        ["mdb-tables", "-1", safe_filepath],
        capture_output=True,
        text=True,
        timeout=30,  # Add timeout to prevent hanging
    )

    if result.returncode != 0:
        raise EwEDatabaseError(f"Failed to list tables: {result.stderr}")

    return [t.strip() for t in result.stdout.split("\n") if t.strip()]


def list_ewemdb_tables(filepath: str) -> List[str]:
    """List all tables in an EwE database file.

    Parameters
    ----------
    filepath : str
        Path to the ewemdb file

    Returns
    -------
    list
        List of table names

    Example
    -------
    >>> tables = list_ewemdb_tables("model.ewemdb")
    >>> print(tables)
    ['EcopathGroup', 'EcopathDietComp', 'EcopathFleet', ...]
    """
    filepath = str(Path(filepath).resolve())

    if not Path(filepath).exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # A model copied into SQLite (EwE's mdb2sqlite, ewe_sqlite.access_to_sqlite)
    if ewe_sqlite.is_sqlite_file(filepath):
        try:
            return ewe_sqlite.list_sqlite_tables(filepath)
        except ewe_sqlite.EweSqliteError as e:
            raise EwEDatabaseError(str(e)) from e

    # A model exported as a bundle of CSV tables (.ewecsv.zip)
    if _csv_bundle_reader.is_csv_bundle(filepath):
        try:
            return _csv_bundle_reader.list_bundle_tables(filepath)
        except _csv_bundle_reader.CsvBundleError as e:
            raise EwEDatabaseError(str(e)) from e

    # Try mdb-tools first (cross-platform)
    if HAS_MDB_TOOLS:
        return _list_mdb_tables(filepath)

    # Try pyodbc
    if HAS_PYODBC or HAS_PYPYODBC:
        conn_str = _get_connection_string(filepath)
        try:
            conn = pyodbc.connect(conn_str)
            try:
                cursor = conn.cursor()
                tables = [row.table_name for row in cursor.tables(tableType="TABLE")]
                return tables
            finally:
                conn.close()
        except EwEDatabaseError:
            raise
        except Exception as e:
            raise EwEDatabaseError(f"Failed to connect to database: {e}")

    raise EwEDatabaseError("No database driver available. Install pyodbc or mdb-tools.")


def read_ewemdb_table(
    filepath: str, table: str, columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """Read a specific table from an EwE database.

    Parameters
    ----------
    filepath : str
        Path to the ewemdb file
    table : str
        Name of the table to read
    columns : list, optional
        Specific columns to read. If None, reads all columns.

    Returns
    -------
    pd.DataFrame
        Table data as DataFrame

    Example
    -------
    >>> groups = read_ewemdb_table("model.ewemdb", "EcopathGroup")
    >>> print(groups.columns)
    """
    filepath = str(Path(filepath).resolve())

    if not Path(filepath).exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Validate identifiers before building SQL
    _validate_sql_identifier(table, "table")
    if columns:
        for col in columns:
            _validate_sql_identifier(col, "column")

    # A model copied into SQLite (EwE's mdb2sqlite, ewe_sqlite.access_to_sqlite)
    if ewe_sqlite.is_sqlite_file(filepath):
        try:
            df = ewe_sqlite.read_sqlite_table(filepath, table)
        except ewe_sqlite.EweSqliteError as e:
            raise EwEDatabaseError(str(e)) from e
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        return df

    # A model exported as a bundle of CSV tables (.ewecsv.zip)
    if _csv_bundle_reader.is_csv_bundle(filepath):
        try:
            df = _csv_bundle_reader.read_bundle_table(filepath, table)
        except _csv_bundle_reader.CsvBundleError as e:
            raise EwEDatabaseError(str(e)) from e
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        return df

    # Try mdb-tools first
    if HAS_MDB_TOOLS:
        df = _read_mdb_with_tools(filepath, table)
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        return df

    # Try pyodbc
    if HAS_PYODBC or HAS_PYPYODBC:
        conn_str = _get_connection_string(filepath)
        try:
            conn = pyodbc.connect(conn_str)
            try:
                if columns:
                    col_str = ", ".join([f"[{c}]" for c in columns])
                    query = f"SELECT {col_str} FROM [{table}]"
                else:
                    query = f"SELECT * FROM [{table}]"

                cursor = conn.cursor()
                cursor.execute(query)
                cols = [d[0] for d in cursor.description]
                df = pd.DataFrame(
                    [tuple(row) for row in cursor.fetchall()], columns=cols
                )
                return df
            finally:
                conn.close()
        except EwEDatabaseError:
            raise
        except Exception as e:
            raise EwEDatabaseError(f"Failed to read table {table}: {e}")

    raise EwEDatabaseError("No database driver available. Install pyodbc or mdb-tools.")


def _group_column(groups_df: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """First of ``names`` present in ``groups_df`` as floats, -9999 as NaN."""
    for name in names:
        if name in groups_df.columns:
            return (
                pd.to_numeric(groups_df[name], errors="coerce")
                .replace(EWE_MISSING, np.nan)
                .to_numpy(dtype=float)
            )
    return np.full(len(groups_df), np.nan)


def _group_labels(groups_df: pd.DataFrame) -> List[str]:
    for col in ("GroupName", "Name"):
        if col in groups_df.columns:
            return [str(v) for v in groups_df[col]]
    return [f"group {i + 1}" for i in range(len(groups_df))]


def _resolve_group_inputs(
    groups_df: pd.DataFrame, types: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Biomass accumulation and detritus import per biological group.

    EwE 6 stores them in EcopathGroup as BiomAcc, BiomAccRate and DtImports
    (cDBDataSource.vb:2010-2024); older names (BA, DetInput) are accepted when
    the EwE 6 column is absent. ``bioacc`` is the absolute BiomAcc;
    BiomAccRate, which EwE uses where BiomAcc is 0, is read separately
    (:func:`_resolve_bioacc_rate`) and solved with the balance. Detritus BA is
    not modelled (EwE's rate loop covers living groups only, and the Ecopath
    and Ecosim detritus budgets here have no BA term), so it is set to 0 with
    a warning.

    Returns ``(bioacc, det_input)``: ``det_input`` is DtImports on detritus
    groups (missing -> 0) and NaN on every other group.
    """
    types = np.asarray(types, dtype=int)
    is_det = types == 2
    bioacc = _group_column(groups_df, ("BiomAcc", "BA", "BioAcc", "BiomassAccum"))
    rate = _group_column(groups_df, ("BiomAccRate", "BioAccRate"))

    det_ba = is_det & ((np.nan_to_num(bioacc) != 0) | (np.nan_to_num(rate) != 0))
    if det_ba.any():
        labels = _group_labels(groups_df)
        logger.warning(
            "Biomass accumulation on detritus is not modelled; BA set to 0 for %s",
            ", ".join(labels[i] for i in np.where(det_ba)[0]),
        )
    bioacc = np.where(is_det, 0.0, bioacc)

    det_input = _group_column(groups_df, ("DtImports", "DetInput", "DetritalInput"))
    det_input = np.where(is_det, np.nan_to_num(det_input, nan=0.0), np.nan)
    return bioacc, det_input


def _resolve_bioacc_rate(groups_df: pd.DataFrame, types: Sequence[int]) -> np.ndarray:
    """EcopathGroup.BiomAccRate where BiomAcc is 0 (else 0), living groups only.

    EwE counts it as BiomAccRate x B in the balance, whether B is entered or
    solved (cEcoPathModel.vb:466, 2047, 2097); ``rpath()`` does so from the
    model's ``BioAccRate`` column. Detritus BA is not modelled.
    """
    is_det = np.asarray(types, dtype=int) == 2
    bioacc = np.nan_to_num(
        _group_column(groups_df, ("BiomAcc", "BA", "BioAcc", "BiomassAccum")), nan=0.0
    )
    rate = np.nan_to_num(
        _group_column(groups_df, ("BiomAccRate", "BioAccRate")), nan=0.0
    )
    return np.where(~is_det & (bioacc == 0), rate, 0.0)


def _drop_stanza_stage_bioacc(model: pd.DataFrame, stage_groups: Sequence[str]) -> None:
    """Set BA to 0 on multi-stanza life stages, in place, with a warning.

    EwE writes stage BA = stanza B * BABsplit into EcopathGroup.BiomAcc
    (cCore.vb:12389) but leaves BA out of a stanza group's EE
    (cEcoPathModel.vb:486-489, 2052-2056). PyPath's balance adds BA to every
    living group, so the stage values are dropped to keep EwE's EE. EwE
    ignores a stage's BiomAccRate too, in EE and in Ecosim (the oracle, LT2022
    Blue mussel (ad.) with BiomAccRate 0.02), so it is dropped alike.
    """
    stages = {str(g).strip() for g in stage_groups}
    on_stage = model["Group"].astype(str).str.strip().isin(stages)
    ba = pd.to_numeric(model["BioAcc"], errors="coerce").fillna(0.0)
    dropped = on_stage & (ba != 0)
    if "BioAccRate" in model.columns:
        rate = pd.to_numeric(model["BioAccRate"], errors="coerce").fillna(0.0)
        dropped = dropped | (on_stage & (rate != 0))
        model.loc[on_stage, "BioAccRate"] = 0.0
    if dropped.any():
        logger.warning(
            "Biomass accumulation on multi-stanza life stages is left out, as "
            "EwE leaves it out of stanza-group EE; BA set to 0 for %s",
            ", ".join(model.loc[dropped, "Group"].astype(str)),
        )
    model.loc[on_stage, "BioAcc"] = 0.0


def _ee_with_other_mort(ee: np.ndarray, other_mort: np.ndarray) -> np.ndarray:
    """EwE's EE from EcopathGroup.OtherMort, the share of production lost to
    other mortality: EE = 1 - OtherMort wherever OtherMort > 0, over an
    entered EE (cEcopathDataStructures.CopyInputToModelArrays, vb 1026-1031).
    """
    om = np.nan_to_num(np.asarray(other_mort, dtype=float), nan=0.0)
    return np.where(om > 0, 1.0 - om, np.asarray(ee, dtype=float))


# EcopathGroup migration columns (audit A1-s2), read as model columns of the
# same name: flows (t/km2/yr) and emigration per unit of biomass
_MIGRATION_COLUMNS = ("Immigration", "Emigration", "EmigRate")


def _resolve_migration(groups_df: pd.DataFrame, types: Sequence[int]) -> dict:
    """EcopathGroup Immigration, Emigration and EmigRate (missing -> 0).

    EwE balances living groups' migration (cEcoPathModel.vb:466-489) and
    Ecosim moves it (cEcoSimModel.vb:3081, 3111, 4528). A detritus group's
    migration is left out of Ecopath and moved by Ecosim (vb 3117-3124, 3206,
    4535). ``types`` is kept for the callers.
    """
    return {
        col: np.nan_to_num(_group_column(groups_df, (col,)), nan=0.0)
        for col in _MIGRATION_COLUMNS
    }


# EcosimScenarioGroup settings PyPath does not model yet, with EwE's defaults
# (cEcoSimDatastructures.vb:1340-1353). Roadmap P4 (QmQo). RiskTime, CmCo and
# AdditivePredMort (PaddP) are read (RsimParams).
_IGNORED_SCENARIO_GROUP_SETTINGS = (("QmQo", 1.0),)


def _not_default(value: Any, default: float) -> bool:
    number = _ewe_number(value)
    return number is not None and not np.isclose(number, default)


def _no_effect_here(
    col: str, group_type: Optional[float], is_fished: Optional[bool]
) -> bool:
    """A setting that cannot act on this group in EwE: QmQo (density-dependent
    catchability, a factor on F; vb 5092) on an unfished group. EwE writes
    -999 in such cells (Black Sea)."""
    if col == "QmQo":
        return is_fished is False
    return False


def _fished_groups(params) -> Optional[set]:
    """Names of the groups with landings or discards in the Ecopath model."""
    try:
        m = params.model
        fleets = [str(g) for g, t in zip(m["Group"], m["Type"]) if t == 3]
    except (AttributeError, KeyError):
        return None
    cols = [c for c in m.columns if c in fleets or c in {f"{f}.disc" for f in fleets}]
    caught = m[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) > 0
    return {str(g).strip() for g, c in zip(m["Group"], caught) if c}


def _warn_ignored_scenario_settings(
    scenario_meta: dict,
    group_types: Optional[Dict[str, float]] = None,
    fished: Optional[set] = None,
) -> None:
    """Warn for Ecosim scenario settings that differ from EwE's defaults.

    PyPath ignores them, so a run differs from EwE wherever they are set.
    ``group_types`` (Ecopath Type by group name) and ``fished`` (names of the
    fished groups) silence the rows where a setting has no effect in EwE.
    """
    scen = scenario_meta.get("name") or scenario_meta.get("id")
    sg_df = scenario_meta.get("scenario_group_df")
    types = {str(k).strip(): v for k, v in (group_types or {}).items()}
    fished_names = None if fished is None else {str(g).strip() for g in fished}
    if sg_df is not None and len(sg_df) > 0:
        id_to_name = scenario_meta.get("group_id_to_name") or {}
        for col, default in _IGNORED_SCENARIO_GROUP_SETTINGS:
            if col not in sg_df.columns:
                continue
            groups = []
            for _, row in sg_df.iterrows():
                name = str(id_to_name.get(_int_or_none(row.get("EcopathGroupID")), "?"))
                key = name.strip()
                is_fished = None if fished_names is None else key in fished_names
                if _not_default(row.get(col), default) and not _no_effect_here(
                    col, types.get(key), is_fished
                ):
                    groups.append(name)
            if groups:
                logger.warning(
                    "Ecosim scenario %s: %s differs from the EwE default (%g) for "
                    "%s; PyPath does not model it yet, so results will differ "
                    "from EwE",
                    scen,
                    col,
                    default,
                    ", ".join(groups),
                )

    settings = scenario_meta.get("ecosim_settings") or {}
    if _not_default(settings.get("sorwt"), 0.5):
        logger.warning(
            "Ecosim scenario %s: sorwt = %s is ignored; PyPath uses EwE's "
            "default 0.5 for fast-equilibrium groups",
            scen,
            settings.get("sorwt"),
        )


# The names under which a database made by hand may give an effort by time
# and gear, in the order they are looked for
_EFFORT_TABLE_NAMES = (
    "EcosimFishing",
    "EcosimEffort",
    "EcosimEfforts",
    "EcosimFishingTable",
    "EcosimEffortTable",
)


def _warn_effort_table_not_applied(scenario_meta: dict) -> None:
    """Warn that the scenario's effort table is not applied to a run.

    A database made by hand may give an effort by time and gear in a table
    of its own (``_EFFORT_TABLE_NAMES``). It is parsed and kept with the
    scenario (``fishing_ts``, ``fishing_monthly``) and no run reads it: a
    scenario built from the database fishes as it would without the table.
    The warning names the tables a fleet's effort is read from
    (:func:`_apply_effort_shapes`).
    """
    table = scenario_meta.get("fishing_df")
    if table is None or len(table) == 0:
        return
    series = [
        str(key)
        for key in (scenario_meta.get("fishing_ts") or {})
        if not str(key).startswith("_")
    ]
    logger.warning(
        "Ecosim scenario %s: the table %s %sis not applied to a run, so it "
        "changes no fleet's effort. A fleet's effort over time is read from "
        "EcosimScenarioFleet and EcosimShapeFishRate, where EwE keeps it and "
        "write_ewemdb writes it",
        scenario_meta.get("name") or scenario_meta.get("id"),
        scenario_meta.get("fishing_table") or _EFFORT_TABLE_NAMES[0],
        f"(series: {', '.join(series)}) " if series else "",
    )


def _warn_fractional_types(groups_df: pd.DataFrame, type_col: str) -> None:
    """Warn for mixotrophs (0 < Type < 1), which the reader truncates to 0."""
    types = pd.to_numeric(groups_df[type_col], errors="coerce").to_numpy(float)
    frac = (types > 0) & (types < 1)
    if frac.any():
        labels = _group_labels(groups_df)
        logger.warning(
            "EcopathGroup Type is fractional (mixotroph) for %s; PyPath "
            "truncates it to a consumer, so the balance will differ from EwE",
            ", ".join(labels[i] for i in np.where(frac)[0]),
        )


def _discard_mortality(value: Any, group: Any, fleet: Any) -> float:
    """Return EwE's DiscardMortality as a fraction in [0, 1].

    EwE's DiscardMortality is the share of discards that die; the rest are
    released alive. Rpath treats every discard as dead, so the reader keeps
    only ``Discards * DiscardMortality``. Missing values mean 1.0.
    """
    if value is None or pd.isna(value):
        return 1.0
    mort = float(value)
    if not 0.0 <= mort <= 1.0:
        logger.warning(
            "DiscardMortality %s for %s / %s is outside [0, 1]; clipping",
            mort,
            group,
            fleet,
        )
        mort = min(max(mort, 0.0), 1.0)
    return mort


def _apply_detritus_fate(
    params: RpathParams,
    diet_df: Optional[pd.DataFrame],
    discard_fate_df: Optional[pd.DataFrame],
    groups_df: pd.DataFrame,
    name_col: str,
    fleet_df: Optional[pd.DataFrame],
    scenario: int,
) -> None:
    """Fill the detritus-fate columns of ``params.model`` in place.

    EwE keeps detritus fate in ``EcopathDietComp.DetritusFate`` (PredID = the
    source group, PreyID = the receiving detritus group) and fleet discard fate
    in ``EcopathDiscardFate`` (GroupID = detritus group, FleetID = fleet).
    Cells without data become 0 (the remainder of a row is exported). Explicit
    zero fates are kept. Only when a database holds no fate cells at all do
    living groups (or fleets) send everything to the first detritus group.
    That is this reader's choice: EwE's Ecopath exports the detritus of a
    group whose fate is all zero (it scales the flow to each pool by the
    fate), and EwE's database reader reads the fates as stored; its Ecosim
    sends every living group's detritus to the pool when the model has a
    single detritus group.
    """
    model = params.model
    det_groups = model.loc[model["Type"] == 2, "Group"].tolist()
    if not det_groups:
        return
    is_fleet = model["Type"] == 3
    model.loc[:, det_groups] = 0.0

    id_col = next(
        (c for c in ["GroupID", "ID", "Sequence"] if c in groups_df.columns), None
    )
    group_by_id = dict(zip(groups_df[id_col], groups_df[name_col])) if id_col else {}
    row_of = {g: i for i, g in zip(model.index, model["Group"])}

    def _set(source, det, value) -> bool:
        """Store one fate cell; True if it was a valid cell (even if 0)."""
        if source in row_of and det in det_groups and pd.notna(value):
            model.loc[row_of[source], det] = float(value)
            return True
        return False

    # Living and detritus groups
    bio_found = False
    if diet_df is not None and "DetritusFate" in getattr(diet_df, "columns", []):
        df = diet_df
        if "ScenarioID" in df.columns:
            df = df[df["ScenarioID"] == scenario]
        src_col = next(
            (c for c in ["PredID", "PredGroupID", "GroupID"] if c in df.columns), None
        )
        det_col = next((c for c in ["PreyID", "PreyGroupID"] if c in df.columns), None)
        if src_col and det_col:
            for src, det, val in zip(df[src_col], df[det_col], df["DetritusFate"]):
                if pd.isna(src) or pd.isna(det):
                    continue
                if _set(group_by_id.get(int(src)), group_by_id.get(int(det)), val):
                    bio_found = True
    if not bio_found:
        logger.warning(
            "No detritus fate in database; sending all detritus to %s",
            det_groups[0],
        )
        model.loc[model["Type"] < 2, det_groups[0]] = 1.0

    # Fleets (discards)
    if not is_fleet.any():
        return
    fleet_found = False
    if (
        discard_fate_df is not None
        and fleet_df is not None
        and {"GroupID", "FleetID", "DiscardFate"} <= set(discard_fate_df.columns)
    ):
        fname_col = next(
            (c for c in ["FleetName", "Name", "Fleet"] if c in fleet_df.columns), None
        )
        # Same ID columns the catch loop accepts (legacy Fleet tables use ID)
        fid_col = next(
            (c for c in ["FleetID", "ID", "Sequence"] if c in fleet_df.columns), None
        )
        fleet_by_id = (
            dict(zip(fleet_df[fid_col], fleet_df[fname_col]))
            if fname_col and fid_col
            else {}
        )
        if not fleet_by_id:
            logger.warning("Fleet table has no ID/name columns; discard fates not read")
        df = discard_fate_df
        if "ScenarioID" in df.columns:
            df = df[df["ScenarioID"] == scenario]
        for det, fleet, val in zip(df["GroupID"], df["FleetID"], df["DiscardFate"]):
            if pd.isna(det) or pd.isna(fleet):
                continue
            if _set(fleet_by_id.get(int(fleet)), group_by_id.get(int(det)), val):
                fleet_found = True
    if not fleet_found:
        model.loc[is_fleet, det_groups[0]] = 1.0


def read_ewemdb(
    filepath: str, scenario: int = 1, include_ecosim: bool = False
) -> RpathParams:
    """Read an EwE database file and convert to RpathParams.

    Parameters
    ----------
    filepath : str
        Path to the ewemdb file
    scenario : int
        Scenario number to load (default: 1)
    include_ecosim : bool
        Whether to read Ecosim parameters (not yet implemented)

    Returns
    -------
    RpathParams
        PyPath parameter structure ready for balancing

    Example
    -------
    >>> params = read_ewemdb("my_model.ewemdb")
    >>> from pypath.core.ecopath import rpath
    >>> balanced = rpath(params)

    Notes
    -----
    The ewemdb format uses Microsoft Access database structure.
    Key tables include:
    - EcopathGroup: Group parameters (biomass, P/B, Q/B, etc.)
    - EcopathDietComp: Diet composition matrix and detritus fate (DetritusFate)
    - EcopathFleet: Fleet definitions
    - EcopathCatch: Landings and discards by fleet and group (only the dead
      share, Discards * DiscardMortality, is kept as discards)
    - EcopathDiscardFate: Where each fleet's discards go
    - Stanza: Multi-stanza group definitions
    - StanzaLifeStage: Life stage parameters
    """
    filepath = str(Path(filepath).resolve())

    if not Path(filepath).exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Check file extension
    suffix = Path(filepath).suffix.lower()
    if (
        suffix not in EWE_DB_SUFFIXES
        and not ewe_sqlite.is_sqlite_file(filepath)
        and not _csv_bundle_reader.is_csv_bundle(filepath)
    ):
        warnings.warn(f"Unexpected file extension: {suffix}")

    # Read main tables
    try:
        groups_df = read_ewemdb_table(filepath, "EcopathGroup")
    except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
        # Try alternative table names
        try:
            groups_df = read_ewemdb_table(filepath, "Group")
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
            raise EwEDatabaseError(f"Could not find group data: {e}")

    try:
        diet_df = read_ewemdb_table(filepath, "EcopathDietComp")
    except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
        try:
            diet_df = read_ewemdb_table(filepath, "DietComp")
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
            diet_df = None
            logger.warning("Could not read diet composition data: %s", e)

    try:
        fleet_df = read_ewemdb_table(filepath, "EcopathFleet")
    except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
        try:
            fleet_df = read_ewemdb_table(filepath, "Fleet")
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            fleet_df = None
            logger.debug("Could not read fleet data: %s", e)

    try:
        catch_df = read_ewemdb_table(filepath, "EcopathCatch")
    except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
        try:
            catch_df = read_ewemdb_table(filepath, "Catch")
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            catch_df = None
            logger.debug("Could not read catch data: %s", e)

    try:
        discard_fate_df = read_ewemdb_table(filepath, "EcopathDiscardFate")
    except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
        discard_fate_df = None
        logger.debug("Could not read discard fate data: %s", e)

    # Try to read Auxillary table (contains cell-level remarks in EwE 6.6+)
    auxillary_df = None
    try:
        auxillary_df = read_ewemdb_table(filepath, "Auxillary")
        # Filter to only rows with remarks
        auxillary_df = auxillary_df[
            auxillary_df["Remark"].notna() & (auxillary_df["Remark"] != "")
        ]
        logger.debug("Found Auxillary table with %d remarks", len(auxillary_df))
    except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
        logger.debug("Could not read Auxillary table: %s", e)

    # Filter by scenario if needed
    if "ScenarioID" in groups_df.columns:
        groups_df = groups_df[groups_df["ScenarioID"] == scenario].copy()

    # Sort by Sequence to ensure consistent ordering across backends
    seq_col = next(
        (c for c in ["Sequence", "sequence", "GroupID"] if c in groups_df.columns),
        None,
    )
    if seq_col is not None:
        groups_df = groups_df.sort_values(seq_col).reset_index(drop=True)

    # Extract group information
    # Column names vary between EwE versions, so we try multiple options
    name_cols = ["GroupName", "Name", "group_name", "name"]
    name_col = next((c for c in name_cols if c in groups_df.columns), None)

    if name_col is None:
        raise EwEDatabaseError("Could not find group name column")

    # Get group names and types
    group_names = groups_df[name_col].tolist()

    # Determine group types
    type_cols = ["Type", "GroupType", "type", "PP"]
    type_col = next((c for c in type_cols if c in groups_df.columns), None)

    if type_col:
        # EwE types: 0=consumer, 1=producer, 2=detritus, 3=fleet
        # Some versions use: 0=normal, 1=PP=1, 2=PP=2 (detritus)
        _warn_fractional_types(groups_df, type_col)
        raw_types = groups_df[type_col].fillna(0).astype(int).tolist()

        # Convert PP values to our types if needed
        pp_col = "PP" if "PP" in groups_df.columns else None
        if pp_col and type_col != "PP":
            pp_values = groups_df[pp_col].fillna(0).tolist()
            group_types = []
            for i, (t, pp) in enumerate(zip(raw_types, pp_values)):
                if pp == 1:  # Primary producer
                    group_types.append(1)
                elif pp == 2:  # Detritus
                    group_types.append(2)
                elif t == 3:  # Fleet
                    group_types.append(3)
                else:
                    group_types.append(0)  # Consumer
        else:
            group_types = raw_types
    else:
        # Guess types based on Q/B values
        qb_col = next(
            (
                c
                for c in ["QB", "QoverB", "ConsumptionBiomass"]
                if c in groups_df.columns
            ),
            None,
        )
        if qb_col:
            qb_values = groups_df[qb_col].fillna(0)
            # Producer/detritus if QB is 0 or NaN, consumer otherwise
            group_types = [1 if qb == 0 else 0 for qb in qb_values]
        else:
            group_types = [0] * len(groups_df)  # Default to consumer

    # Add fleets as type=3 groups (Rpath convention)
    fleet_names = []
    if fleet_df is not None:
        fleet_name_col = next(
            (c for c in ["FleetName", "Name", "Fleet"] if c in fleet_df.columns), None
        )
        if fleet_name_col:
            fleet_names = fleet_df[fleet_name_col].tolist()
            group_names = group_names + fleet_names
            group_types = group_types + [3] * len(fleet_names)

    # Create RpathParams
    params = create_rpath_params(group_names, group_types)

    # Map columns to RpathParams
    column_mapping = {
        "Biomass": ["Biomass", "B", "biomass", "BiomassAreaInput"],
        "PB": ["PB", "PoverB", "ProductionBiomass", "ProdBiom"],
        "QB": ["QB", "QoverB", "ConsumptionBiomass", "ConsBiom"],
        # EwE 6 databases name it EcoEfficiency (EcopathGroup table)
        "EE": [
            "EE",
            "EcotrophicEfficiency",
            "Ecotrophic",
            "EcotrophEff",
            "EcoEfficiency",
        ],
        "ProdCons": ["GE", "ProdCons", "GrossEfficiency", "PoverQ"],
        "Unassim": ["GS", "Unassim", "UnassimilatedConsumption"],
        # BioAcc and DetInput come from _resolve_group_inputs below
    }

    # Map remarks columns - EwE stores remarks as separate columns
    # Different EwE versions use different column names
    _remarks_mapping = {
        "Biomass": [
            "BRemarks",
            "BiomassRemarks",
            "BRemark",
            "Remark",
            "Remarks",
            "Comment",
            "Comments",
            "Note",
            "Notes",
        ],
        "PB": ["PBRemarks", "PBRemark", "ProductionRemarks"],
        "QB": ["QBRemarks", "QBRemark", "ConsumptionRemarks"],
        "EE": ["EERemarks", "EERemark", "EcotrophicRemarks"],
        "ProdCons": ["GERemarks", "ProdConsRemarks"],
        "Unassim": ["GSRemarks", "UnassimRemarks"],
        "BioAcc": ["BARemarks", "BioAccRemarks"],
        "DetInput": ["DetInputRemarks"],
    }

    n_bio_groups = len(groups_df)
    for param_name, possible_cols in column_mapping.items():
        for col in possible_cols:
            if col in groups_df.columns:
                # EwE writes -9999 for every input left for Ecopath to estimate
                values = (
                    pd.to_numeric(groups_df[col], errors="coerce")
                    .replace(EWE_MISSING, np.nan)
                    .tolist()
                )
                # Pad with NaN for fleet rows
                if len(fleet_names) > 0:
                    values = values + [np.nan] * len(fleet_names)
                params.model[param_name] = values
                break
        else:
            logger.debug(
                "EcopathGroup: no column found for %s (tried %s)",
                param_name,
                ", ".join(possible_cols),
            )

    # Biomass accumulation and detritus import (audit A1)
    bioacc, det_input = _resolve_group_inputs(groups_df, group_types[:n_bio_groups])
    fleet_pad = [np.nan] * len(fleet_names)
    params.model["BioAcc"] = bioacc.tolist() + fleet_pad
    params.model["DetInput"] = det_input.tolist() + fleet_pad
    # BiomAccRate x B, solved with the balance (audit A1-rate)
    params.model["BioAccRate"] = (
        _resolve_bioacc_rate(groups_df, group_types[:n_bio_groups]).tolist() + fleet_pad
    )
    # Migration (audit A1-s2)
    for col, vals in _resolve_migration(groups_df, group_types[:n_bio_groups]).items():
        params.model[col] = vals.tolist() + fleet_pad
    # Other mortality input sets EE (A1-s2)
    if "EE" in params.model.columns:
        ee = params.model["EE"].to_numpy(dtype=float, copy=True)
        ee[:n_bio_groups] = _ee_with_other_mort(
            ee[:n_bio_groups], _group_column(groups_df, ("OtherMort",))
        )
        params.model["EE"] = ee

    # Extract remarks if available and create remarks DataFrame
    remarks_data = {"Group": group_names}
    has_any_remarks = False
    found_remarks_cols = []

    # Create ID to group name mapping (biological groups only, not fleets)
    bio_group_names = group_names[:n_bio_groups]
    id_col = next(
        (
            c
            for c in ["GroupID", "ID", "Sequence", "GroupSeq"]
            if c in groups_df.columns
        ),
        None,
    )
    if id_col:
        id_to_name = dict(zip(groups_df[id_col].tolist(), bio_group_names))
    else:
        id_to_name = {i + 1: name for i, name in enumerate(bio_group_names)}

    # Map VarName to our parameter names
    varname_to_param = {
        "BiomassAreaInput": "Biomass",
        "Biomass": "Biomass",
        "B": "Biomass",
        "PBInput": "PB",
        "PB": "PB",
        "ProdBiom": "PB",
        "QBInput": "QB",
        "QB": "QB",
        "ConsBiom": "QB",
        "EEInput": "EE",
        "EE": "EE",
        "EcotrophEff": "EE",
        "GE": "ProdCons",
        "ProdCons": "ProdCons",
        "GEInput": "ProdCons",
        "GS": "Unassim",
        "Unassim": "Unassim",
        "GSInput": "Unassim",
        "BA": "BioAcc",
        "BioAcc": "BioAcc",
        "BAInput": "BioAcc",
        "BioAccRate": "BioAcc",
        "BiomassAccum": "BioAcc",
        "DetInput": "DetInput",
        "DetritalInput": "DetInput",
        "Area": "Area",
        "HabitatArea": "Area",
        "BiomassHabArea": "Area",
    }

    # Initialize remarks lists for each parameter
    for param in [
        "Biomass",
        "PB",
        "QB",
        "EE",
        "ProdCons",
        "Unassim",
        "BioAcc",
        "DetInput",
        "Area",
    ]:
        remarks_data[param] = [""] * len(group_names)

    # PRIMARY METHOD: Extract remarks from Auxillary table (EwE 6.6+)
    # ValueID format: "EcoPathGroupInput:<GroupID>:<VarName>"
    if auxillary_df is not None and len(auxillary_df) > 0:
        logger.debug("Processing %d remarks from Auxillary table", len(auxillary_df))

        import re

        # Pattern to match: EcoPathGroupInput:<GroupID>:<VarName>
        pattern = re.compile(r"EcoPathGroupInput:(\d+):(\w+)")

        for _, row in auxillary_df.iterrows():
            value_id = str(row.get("ValueID", ""))
            remark = str(row.get("Remark", "")).strip()

            if not remark:
                continue

            match = pattern.match(value_id)
            if match:
                group_id = int(match.group(1))
                var_name = match.group(2)

                # Find group name
                group_name = id_to_name.get(group_id)
                if group_name and group_name in group_names:
                    group_idx = group_names.index(group_name)

                    # Map variable name to parameter
                    param_name = varname_to_param.get(var_name, var_name)

                    if param_name in remarks_data:
                        remarks_data[param_name][group_idx] = remark
                        has_any_remarks = True
                        if param_name not in found_remarks_cols:
                            found_remarks_cols.append(param_name)

        if found_remarks_cols:
            logger.debug("Found remarks for parameters: %s", found_remarks_cols)

    if has_any_remarks:
        params.remarks = pd.DataFrame(remarks_data)
        logger.debug(
            "Created remarks DataFrame with %d parameter columns",
            len(found_remarks_cols),
        )
        # Count total non-empty remarks
        total_remarks = sum(
            1 for param in found_remarks_cols for r in remarks_data.get(param, []) if r
        )
        logger.debug("Total non-empty remarks: %d", total_remarks)
    else:
        logger.debug("No remarks found in EwE database file")

    # Keep the unpivoted diet table: it also carries the DetritusFate column
    raw_diet_df = diet_df

    # Read diet composition
    if diet_df is not None and len(diet_df) > 0:
        # Diet table structure varies:
        # Option 1: PreyID, PredID, Diet
        # Option 2: PreyName, PredName, Proportion
        # Option 3: Wide format with predators as columns
        # Option 4: GroupID, PreyID, Diet (EwE 6 format)

        prey_cols = [
            "PreyID",
            "PreyGroupID",
            "Prey",
            "PreyName",
            "prey_id",
            "GroupIDPrey",
        ]
        pred_cols = [
            "PredID",
            "PredGroupID",
            "Predator",
            "PredName",
            "pred_id",
            "GroupID",
            "GroupIDPred",
        ]
        value_cols = ["Diet", "Proportion", "DietComp", "Value", "DC", "DietValue"]

        prey_col = next((c for c in prey_cols if c in diet_df.columns), None)
        pred_col = next((c for c in pred_cols if c in diet_df.columns), None)
        value_col = next((c for c in value_cols if c in diet_df.columns), None)

        # Debug: show what columns were found
        logger.debug(
            "Diet columns: %s, Found prey=%s, pred=%s, value=%s",
            diet_df.columns.tolist(),
            prey_col,
            pred_col,
            value_col,
        )

        if prey_col and pred_col and value_col:
            # Long format - pivot to wide
            # Filter by scenario if needed
            if "ScenarioID" in diet_df.columns:
                diet_df = diet_df[diet_df["ScenarioID"] == scenario]

            # Create ID to name mapping
            id_col = next(
                (
                    c
                    for c in ["GroupID", "ID", "Sequence", "GroupSeq"]
                    if c in groups_df.columns
                ),
                None,
            )

            if id_col:
                id_to_name = dict(zip(groups_df[id_col], groups_df[name_col]))

                # Convert IDs to names if columns contain IDs
                if "ID" in prey_col or prey_col in ["GroupIDPrey"]:
                    diet_df = diet_df.copy()
                    diet_df["PreyName"] = diet_df[prey_col].map(id_to_name)
                    prey_col = "PreyName"

                if "ID" in pred_col or pred_col in ["GroupID", "GroupIDPred"]:
                    diet_df = diet_df.copy()
                    diet_df["PredName"] = diet_df[pred_col].map(id_to_name)
                    pred_col = "PredName"

            # Build diet matrix
            # Note: params.diet has 'Group' as a column with prey names, not as index
            diet_groups = params.diet["Group"].tolist()

            for pred_name in group_names:
                pred_diet = diet_df[diet_df[pred_col] == pred_name]
                for _, row in pred_diet.iterrows():
                    prey_name = row[prey_col]
                    value = row[value_col]
                    if pd.notna(prey_name) and pd.notna(value) and float(value) > 0:
                        # Find the row index for this prey
                        if (
                            prey_name in diet_groups
                            and pred_name in params.diet.columns
                        ):
                            row_idx = diet_groups.index(prey_name)
                            params.diet.iloc[
                                row_idx, params.diet.columns.get_loc(pred_name)
                            ] = float(value)

        # Alternative: Try wide format where columns are predator names
        elif len(diet_df.columns) > 2:
            # Wide format: rows are prey, columns are predators
            # First column might be prey names
            diet_groups = params.diet["Group"].tolist()
            first_col = diet_df.columns[0]
            if first_col.lower() in ["group", "prey", "preyname", "groupname", "name"]:
                # an eater's column holds numbers, whatever the eater is called
                diet_df = number_columns(
                    diet_df,
                    [col for col in diet_df.columns[1:] if col in params.diet.columns],
                )
                for col in diet_df.columns[1:]:
                    if col in params.diet.columns:
                        for idx, row in diet_df.iterrows():
                            prey_name = row[first_col]
                            value = row[col]
                            if pd.notna(prey_name) and pd.notna(value) and value > 0:
                                if prey_name in diet_groups:
                                    row_idx = diet_groups.index(prey_name)
                                    params.diet.iloc[
                                        row_idx, params.diet.columns.get_loc(col)
                                    ] = float(value)

    # Diet import: EwE 6 keeps a consumer's imported share of its diet in
    # EcopathGroup.ImpVar (cDBDataSource: DC(i, 0) = ImpVar), not in
    # EcopathDietComp.
    if "ImpVar" in groups_df.columns and "Import" in list(params.diet["Group"]):
        import_row = list(params.diet["Group"]).index("Import")
        imports = pd.to_numeric(groups_df["ImpVar"], errors="coerce")
        for name, value in zip(group_names[: len(groups_df)], imports):
            if pd.notna(value) and value > 0 and name in params.diet.columns:
                params.diet.iloc[import_row, params.diet.columns.get_loc(name)] = float(
                    value
                )

    # Read fleet/catch data
    if fleet_df is not None and catch_df is not None:
        # Add fleet columns to model
        fleet_name_col = next(
            (c for c in ["FleetName", "Name", "Fleet"] if c in fleet_df.columns), None
        )
        if fleet_name_col:
            fleet_names = fleet_df[fleet_name_col].tolist()

            # Add landing columns
            for fleet in fleet_names:
                if fleet not in params.model.columns:
                    params.model[fleet] = 0.0

            # Fill in catch data
            if catch_df is not None:
                group_col = next(
                    (
                        c
                        for c in ["GroupID", "GroupName", "Group"]
                        if c in catch_df.columns
                    ),
                    None,
                )
                fleet_col = next(
                    (
                        c
                        for c in ["FleetID", "FleetName", "Fleet"]
                        if c in catch_df.columns
                    ),
                    None,
                )
                land_col = next(
                    (
                        c
                        for c in ["Landing", "Landings", "Catch"]
                        if c in catch_df.columns
                    ),
                    None,
                )
                disc_col = next(
                    (c for c in ["Discard", "Discards"] if c in catch_df.columns), None
                )
                disc_mort_col = next(
                    (
                        c
                        for c in ["DiscardMortality", "DiscardMort"]
                        if c in catch_df.columns
                    ),
                    None,
                )

                if group_col and fleet_col and land_col:
                    for _, row in catch_df.iterrows():
                        group = row[group_col]
                        fleet = row[fleet_col]
                        landing = row.get(land_col, 0) or 0

                        # Map IDs to names if needed
                        if isinstance(group, (int, float)) and not pd.isna(group):
                            id_col = next(
                                (
                                    c
                                    for c in ["GroupID", "ID", "Sequence"]
                                    if c in groups_df.columns
                                ),
                                None,
                            )
                            if id_col:
                                id_to_name = dict(
                                    zip(groups_df[id_col], groups_df[name_col])
                                )
                                group = id_to_name.get(int(group), group)

                        if isinstance(fleet, (int, float)) and not pd.isna(fleet):
                            id_col = next(
                                (
                                    c
                                    for c in ["FleetID", "ID", "Sequence"]
                                    if c in fleet_df.columns
                                ),
                                None,
                            )
                            if id_col:
                                id_to_name = dict(
                                    zip(fleet_df[id_col], fleet_df[fleet_name_col])
                                )
                                fleet = id_to_name.get(int(fleet), fleet)

                        if (
                            group in params.model["Group"].values
                            and fleet in params.model.columns
                        ):
                            idx = params.model[params.model["Group"] == group].index[0]
                            params.model.loc[idx, fleet] = landing
                            disc = row.get(disc_col) if disc_col else None
                            disc_name = f"{fleet}.disc"
                            if (
                                disc_name in params.model.columns
                                and disc is not None
                                and pd.notna(disc)
                            ):
                                params.model.loc[idx, disc_name] = float(
                                    disc
                                ) * _discard_mortality(
                                    row.get(disc_mort_col) if disc_mort_col else None,
                                    group,
                                    fleet,
                                )

    _apply_detritus_fate(
        params,
        raw_diet_df,
        discard_fate_df,
        groups_df,
        name_col,
        fleet_df,
        scenario,
    )

    # Read multi-stanza data
    try:
        stanza_df = read_ewemdb_table(filepath, "Stanza")
        stanza_life_df = read_ewemdb_table(filepath, "StanzaLifeStage")

        if len(stanza_df) > 0 and len(stanza_life_df) > 0:
            logger.debug(
                "Found %d stanza groups, %d life stages",
                len(stanza_df),
                len(stanza_life_df),
            )

            # Get ID to name mapping
            id_col = next(
                (
                    c
                    for c in ["GroupID", "ID", "Sequence", "GroupSeq"]
                    if c in groups_df.columns
                ),
                None,
            )
            if id_col:
                id_to_name = dict(zip(groups_df[id_col].tolist(), group_names))
            else:
                id_to_name = {i + 1: name for i, name in enumerate(group_names)}

            # Build stgroups DataFrame (one row per stanza group)
            stgroups_data = []
            for _, row in stanza_df.iterrows():
                stanza_id = row.get("StanzaID", row.get("ID", 0))
                stanza_name = row.get(
                    "StanzaName", row.get("Name", f"Stanza{stanza_id}")
                )

                # Count life stages for this stanza
                life_stages = stanza_life_df[stanza_life_df["StanzaID"] == stanza_id]
                n_stanzas = len(life_stages)

                # EwE6 derives the age structure with EcopathGroup.vbK of the
                # leading life stage's group (cEcoSimModel.InitStanza);
                # StanzaLifeStage.vbK only holds the 0.3 placeholder EwE
                # writes for every stage. Fall back to it when the group has
                # no usable K.
                vbk = _stanza_group_vbk(row, life_stages, groups_df, stanza_name)

                stgroups_data.append(
                    {
                        "StGroupNum": stanza_id,
                        "StanzaGroup": stanza_name,
                        "nstanzas": n_stanzas,
                        "VBGF_Ksp": vbk,
                        # EwE fixes the VB weight exponent at 2/3;
                        # WmatWinf is the maturity weight, not d.
                        "VBGF_d": 0.66667,
                        "Wmat": row.get("WmatWinf", np.nan),
                        "RecPower": row.get("RecPower", np.nan),
                        # Spawning settings (EwE6 SplitInitialize/Update)
                        "FixedFecundity": bool(
                            _int_or_none(row.get("FixedFecundity")) or 0
                        ),
                        "RecStanza": _int_or_none(row.get("RecStanza")) or 0,
                        # Stanza.BABsplit: the group's biomass accumulation
                        # rate, added to every stage's Z in the age table
                        # and to the base recruits (CalculateStanzaParameters)
                        "BAB": _ewe_number(row.get("BABsplit")) or 0.0,
                    }
                )

            # EwE takes each life stage's total mortality Z from the stage's
            # Ecopath P/B (Rpath's EwE-derived examples carry Z == PB). The
            # StanzaLifeStage.Mortality column is often 0, and a Z of 0 gives
            # a flat age structure that puts almost no biomass in the young
            # stages (LT2022: 2e-4 against an Ecopath 15.0).
            try:
                pb_by_group = dict(
                    zip(
                        params.model["Group"].astype(str).str.strip(),
                        pd.to_numeric(params.model["PB"], errors="coerce"),
                    )
                )
            except Exception as e:
                logger.debug("stanza Z: no model PB available: %s", e)
                pb_by_group = {}

            def _stanza_z(group_name: str, mortality: Any) -> float:
                pb = pb_by_group.get(str(group_name).strip(), np.nan)
                mort = pd.to_numeric(mortality, errors="coerce")
                if pd.notna(pb) and float(pb) > 0:
                    if pd.notna(mort) and float(mort) > 0 and not np.isclose(mort, pb):
                        logger.debug(
                            "stanza %s: Mortality %s differs from PB %s; using PB as Z",
                            group_name,
                            mort,
                            pb,
                        )
                    return float(pb)
                return float(mort) if pd.notna(mort) else np.nan

            # Leading life stages per stanza group: biomass (LeadingLifeStage,
            # BaseStanza) and consumption (LeadingCB, BaseStanzaCB). Older
            # databases (e.g. ones converted from EwE5) have neither column,
            # and EwE6 then leads with the last life stage (cEcoSimModel:
            # BaseStanza <= 0 -> Nstanza; the same for BaseStanzaCB).
            leading_stage = {}
            leading_cb_stage = {}
            for _, srow in stanza_df.iterrows():
                sid = srow.get("StanzaID", srow.get("ID", 0))
                stages = stanza_life_df[stanza_life_df["StanzaID"] == sid]
                seqs = pd.to_numeric(
                    stages.get("Sequence", pd.Series(dtype=float)), errors="coerce"
                ).dropna()
                last = int(seqs.max()) if len(seqs) else len(stages)
                for column, target in (
                    ("LeadingLifeStage", leading_stage),
                    ("LeadingCB", leading_cb_stage),
                ):
                    lead = _int_or_none(srow.get(column))
                    # unset -> last stage; EwE6 also clamps it to the count
                    target[sid] = (
                        min(lead, last) if lead is not None and lead > 0 else last
                    )

            # Build stindiv DataFrame (one row per life stage)
            stindiv_data = []
            for _, row in stanza_life_df.iterrows():
                stanza_id = row.get("StanzaID", 0)
                group_id = row.get("GroupID", 0)
                group_name = id_to_name.get(group_id, f"Group{group_id}")

                # Find stanza name
                stanza_row = stanza_df[stanza_df["StanzaID"] == stanza_id]
                stanza_name = (
                    stanza_row["StanzaName"].iloc[0]
                    if len(stanza_row) > 0
                    else f"Stanza{stanza_id}"
                )

                stindiv_data.append(
                    {
                        "StGroupNum": stanza_id,
                        "StanzaGroup": stanza_name,
                        "StanzaNum": row.get("Sequence", 1),
                        "Group": group_name,
                        "First": row.get("AgeStart", 0),
                        "Last": np.nan,  # Will be calculated from next stage's First
                        "Z": _stanza_z(group_name, row.get("Mortality", np.nan)),
                        # EwE reads a missing SpawnProp as 1 (cDBDataSource)
                        "SpawnProp": (
                            1.0
                            if _ewe_number(row.get("SpawnProp")) is None
                            else _ewe_number(row.get("SpawnProp"))
                        ),
                        "Leading": (
                            _int_or_none(row.get("Sequence", 1))
                            == leading_stage.get(stanza_id)
                        ),
                        "LeadingCB": (
                            _int_or_none(row.get("Sequence", 1))
                            == leading_cb_stage.get(stanza_id)
                        ),
                    }
                )

            # Calculate Last values (First of next stage - 1, or max for last stage)
            stindiv_data_df = pd.DataFrame(stindiv_data)
            for stanza_id in stindiv_data_df["StGroupNum"].unique():
                mask = stindiv_data_df["StGroupNum"] == stanza_id
                stages = stindiv_data_df[mask].sort_values("StanzaNum")
                for i, (idx, stage) in enumerate(stages.iterrows()):
                    if i < len(stages) - 1:
                        next_first = stages.iloc[i + 1]["First"]
                        stindiv_data_df.loc[idx, "Last"] = next_first - 1
                    else:
                        stindiv_data_df.loc[idx, "Last"] = 999  # Max age for last stage

            params.stanzas.n_stanza_groups = len(stanza_df)
            params.stanzas.stgroups = pd.DataFrame(stgroups_data)
            params.stanzas.stindiv = stindiv_data_df
            _drop_stanza_stage_bioacc(params.model, stindiv_data_df["Group"])

            logger.debug(
                "Populated stanza params: %d groups",
                params.stanzas.n_stanza_groups,
            )
    except (
        EwEDatabaseError,
        FileNotFoundError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as e:
        # The model then runs without its multi-stanza age structure
        logger.warning("Could not read the multi-stanza tables: %r", e)

    # OPTIONAL: Read Ecosim scenarios and associated time-series if requested
    if include_ecosim:
        ecosim_meta: Dict[str, Any] = {"has_ecosim": False, "scenarios": []}
        ecosim_df = None
        frate_df = None
        catch_yr_df = None
        # Try common table names
        ecosim_df = _try_read_table_variants(
            filepath,
            [
                "EcosimScenario",
                "EcosimScenarios",
                "EcosimScenarioTable",
                "Ecosim Scenario",
                "Ecosim_Scenario",
            ],
        )
        if ecosim_df is not None and len(ecosim_df) > 0:
            ecosim_meta["has_ecosim"] = True
            # Try to also load auxiliary tables once using a set of common variants
            forcing_df = _try_read_table_variants(
                filepath,
                [
                    "EcosimForcing",
                    "EcosimForcings",
                    "EcosimForcingTable",
                    "Ecosim Forcing",
                    "Ecosim_Forced",
                ],
            )
            # The first of the effort table's names that the database has;
            # the name is kept for _warn_effort_table_not_applied
            fishing_table, fishing_df = None, None
            for candidate in _EFFORT_TABLE_NAMES:
                fishing_df = _try_read_table_variants(filepath, [candidate])
                if fishing_df is not None:
                    fishing_table = candidate
                    break
            # Also try annual FRate / Catch tables
            frate_df = _try_read_table_variants(
                filepath,
                [
                    "EcosimFRate",
                    "EcosimFRateTable",
                    "Ecosim_FRate",
                    "EcosimAnnualFRate",
                ],
            )
            catch_yr_df = _try_read_table_variants(
                filepath,
                [
                    "EcosimCatch",
                    "EcosimAnnualCatch",
                    "EcosimCatchTable",
                    "Ecosim_Annual_Catch",
                ],
            )
            # Ecosim scenario group settings (FtimeAdjust, MoPred, etc.)
            scenario_group_df = _try_read_table_variants(
                filepath,
                [
                    "EcosimScenarioGroup",
                    "EcosimScenarioGroups",
                    "Ecosim_Scenario_Group",
                ],
            )
            # Ecosim forcing matrix (per-link VV overrides)
            forcing_matrix_df = _try_read_table_variants(
                filepath,
                [
                    "EcosimScenarioForcingMatrix",
                    "EcosimForcingMatrix",
                    "Ecosim_Scenario_Forcing_Matrix",
                ],
            )
            # Ecospace tables: they belong to the file, not to a scenario,
            # so they are read once here (each name tried is a call of
            # mdb-export) and every scenario gets its own copy below.
            try:
                ecospace_tables = _map_ecospace_tables(filepath)
            except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError) as e:
                logger.debug("Could not read ecospace tables: %s", e)
                ecospace_tables = {}

            # EwE identifies groups by GroupID (creation order) in every
            # scenario table; the model order is EcopathGroup.Sequence.
            # (group_names already carries the fleets appended after the
            # groups, so take the names from the group table itself.)
            group_id_to_name = _ecopath_group_id_to_name(
                groups_df, groups_df[name_col].tolist()
            )
            group_vbk = _ecopath_group_vbk(groups_df)

            for _, row in ecosim_df.iterrows():
                sid = row.get("ScenarioID", row.get("ID", None))
                name = row.get("ScenarioName", row.get("Name", f"Scenario{sid}"))
                start = row.get("StartYear", row.get("Start", None))
                end = row.get("EndYear", row.get("End", None))
                num_years = row.get("NumYears") or row.get("TotalTime")
                if num_years is None and start is not None and end is not None:
                    try:
                        num_years = int(end) - int(start) + 1
                    except (ValueError, TypeError):
                        num_years = None

                scen: Dict[str, Any] = {
                    "id": sid,
                    "name": str(name) if name is not None else None,
                    "start_year": start,
                    "end_year": end,
                    "num_years": num_years,
                    "start_month": row.get("StartMonth")
                    or row.get("Start Month")
                    or row.get("Start_Month")
                    or 1,
                    "description": row.get("Description", ""),
                    "group_id_to_name": group_id_to_name,
                    "group_vbk": group_vbk,
                    # scenario-level Ecosim options (EcosimScenario columns)
                    "ecosim_settings": {
                        "UseVarPQ": row.get("UseVarPQ"),
                        "ForagingTimeLowerLimit": row.get("ForagingTimeLowerLimit"),
                        # read only to warn: PyPath does not use it yet
                        "sorwt": row.get("sorwt"),
                        # EwE6 nutrient limitation of primary production
                        "NutBaseFreeProp": row.get("NutBaseFreeProp"),
                        "NutForcingShapeID": row.get("NutForcingShapeID"),
                    },
                }

                # Parse scenario group settings (FtimeAdjust, VV overrides)
                scen["scenario_group_df"] = None
                scen["forcing_matrix_df"] = None
                if scenario_group_df is not None:
                    if sid is not None and "ScenarioID" in scenario_group_df.columns:
                        scen["scenario_group_df"] = scenario_group_df[
                            scenario_group_df["ScenarioID"] == sid
                        ].copy()
                    else:
                        scen["scenario_group_df"] = scenario_group_df.copy()
                if forcing_matrix_df is not None:
                    if sid is not None and "ScenarioID" in forcing_matrix_df.columns:
                        scen["forcing_matrix_df"] = forcing_matrix_df[
                            forcing_matrix_df["ScenarioID"] == sid
                        ].copy()
                    else:
                        scen["forcing_matrix_df"] = forcing_matrix_df.copy()

                # Filter forcing/fishing dataframes by ScenarioID if present
                if forcing_df is not None:
                    if sid is not None and "ScenarioID" in forcing_df.columns:
                        fdf = forcing_df[forcing_df["ScenarioID"] == sid].copy()
                    else:
                        fdf = forcing_df.copy()
                    scen["forcing_df"] = fdf
                    # Parse into structured time series
                    try:
                        # Detect if forcing DF uses month-label columns like M1..M12 or Month1..Month12
                        month_label_relative = any(
                            str(c).lower().startswith("m")
                            and str(c)[1:].isdigit()
                            and 1 <= int(str(c)[1:]) <= 12
                            for c in fdf.columns
                        )
                        forcing_ts = _parse_ecosim_forcing(
                            fdf,
                            start_month=int(scen.get("start_month", 1)),
                            month_label_relative=month_label_relative,
                        )
                        scen["forcing_ts"] = forcing_ts
                        # If scenario contains start_year and num_years, resample to monthly
                        if (
                            scen.get("start_year") is not None
                            and scen.get("num_years") is not None
                        ):
                            try:
                                scen["forcing_monthly"] = _resample_to_monthly(
                                    forcing_ts,
                                    int(scen["start_year"]),
                                    int(scen["num_years"]),
                                    start_month=int(scen.get("start_month", 1)),
                                    use_actual_month_lengths=False,
                                )
                                # If forcing_monthly contains single-column parameter data and the model has
                                # a single group, rename that lone column to the group's name for convenience
                                if group_names is not None and len(group_names) == 1:
                                    gname = group_names[0]
                                    for k, v in list(scen["forcing_monthly"].items()):
                                        if str(k).startswith("_"):
                                            continue
                                        if (
                                            isinstance(v, pd.DataFrame)
                                            and v.shape[1] == 1
                                        ):
                                            v.columns = [gname]
                                            scen["forcing_monthly"][k] = v
                                # Build forcing matrices aligned to model groups (if available later)
                                try:
                                    scen["forcing_matrices"] = _build_forcing_matrices(
                                        {
                                            **scen["forcing_monthly"],
                                            "_times": forcing_ts["_times"],
                                            "_monthly_times": scen["forcing_monthly"][
                                                "_monthly_times"
                                            ],
                                        },
                                        group_names,
                                        int(scen["start_year"]),
                                        int(scen["num_years"]),
                                    )
                                    # Build Rsim dataclasses if possible
                                    try:
                                        from pypath.core.ecosim import (
                                            RsimFishing,
                                            RsimForcing,
                                        )

                                        rf = scen.get("forcing_matrices", None)
                                        ff = scen.get("fishing_monthly", None)
                                        if rf is not None:
                                            # Use matrices from rf
                                            ForcedPrey = rf.get("ForcedPrey")
                                            ForcedMort = rf.get("ForcedMort")
                                            ForcedRecs = rf.get("ForcedRecs")
                                            ForcedSearch = rf.get("ForcedSearch")
                                            ForcedActresp = rf.get("ForcedActresp")
                                            ForcedMigrate = rf.get("ForcedMigrate")
                                            ForcedBio = rf.get("ForcedBio")
                                        else:
                                            ForcedPrey = ForcedMort = ForcedRecs = (
                                                ForcedSearch
                                            ) = ForcedActresp = ForcedMigrate = (
                                                ForcedBio
                                            ) = None

                                        ForcedEffort = None
                                        if ff is not None:
                                            # ff may include 'Effort' key as DataFrame
                                            Effort_df = ff.get("Effort")
                                            if isinstance(Effort_df, pd.DataFrame):
                                                # build numpy array months x (n_gears+1)
                                                months = Effort_df.shape[0]
                                                n_gears = len(Effort_df.columns)
                                                arr = np.ones(
                                                    (months, n_gears + 1), dtype=float
                                                )
                                                for i, col in enumerate(
                                                    Effort_df.columns, start=1
                                                ):
                                                    arr[:, i] = (
                                                        Effort_df[col]
                                                        .astype(float)
                                                        .values
                                                    )
                                                ForcedEffort = arr
                                            else:
                                                # scalar series
                                                try:
                                                    arr = np.asarray(ff.get("Effort"))
                                                    months = len(arr)
                                                    ForcedEffort = np.ones(
                                                        (months, 1), dtype=float
                                                    )
                                                    ForcedEffort[:, 0] = arr
                                                except (
                                                    ValueError,
                                                    TypeError,
                                                    IndexError,
                                                ):
                                                    ForcedEffort = None

                                        # create dataclasses
                                        try:
                                            rsim_forcing = RsimForcing(
                                                ForcedPrey=(
                                                    np.asarray(ForcedPrey)
                                                    if ForcedPrey is not None
                                                    else np.ones(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedMort=(
                                                    np.asarray(ForcedMort)
                                                    if ForcedMort is not None
                                                    else np.ones(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedRecs=(
                                                    np.asarray(ForcedRecs)
                                                    if ForcedRecs is not None
                                                    else np.ones(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedSearch=(
                                                    np.asarray(ForcedSearch)
                                                    if ForcedSearch is not None
                                                    else np.ones(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedActresp=(
                                                    np.asarray(ForcedActresp)
                                                    if ForcedActresp is not None
                                                    else np.ones(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedMigrate=(
                                                    np.asarray(ForcedMigrate)
                                                    if ForcedMigrate is not None
                                                    else np.zeros(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedBio=(
                                                    np.asarray(ForcedBio)
                                                    if ForcedBio is not None
                                                    else np.full(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(group_names) + 1,
                                                        ),
                                                        -1.0,
                                                    )
                                                ),
                                                ForcedEffort=ForcedEffort,
                                            )
                                            scen["rsim_forcing"] = rsim_forcing
                                        except (
                                            ValueError,
                                            TypeError,
                                            KeyError,
                                            IndexError,
                                        ) as _e:
                                            logger.debug(
                                                f"Failed to construct RsimForcing: {_e}"
                                            )

                                        # Build RsimFishing (annual matrices if available)
                                        try:
                                            n_years = (
                                                int(scen["num_years"])
                                                if scen.get("num_years") is not None
                                                else 0
                                            )
                                            n_bio = len(group_names) + 1
                                            # Parse annual FRATE and CATCH if present
                                            # Use pre-read annual tables if available, else try common variants
                                            frate_tbl = frate_df
                                            catch_tbl = catch_yr_df
                                            if frate_tbl is None:
                                                frate_tbl = _try_read_table_variants(
                                                    filepath,
                                                    [
                                                        "EcosimFRate",
                                                        "EcosimFRateTable",
                                                        "Ecosim_FRate",
                                                        "EcosimAnnualFRate",
                                                    ],
                                                )
                                            if catch_tbl is None:
                                                catch_tbl = _try_read_table_variants(
                                                    filepath,
                                                    [
                                                        "EcosimCatch",
                                                        "EcosimAnnualCatch",
                                                        "EcosimCatchTable",
                                                        "Ecosim_Annual_Catch",
                                                    ],
                                                )

                                            annual = _parse_annual_fishing(
                                                frate_tbl,
                                                catch_tbl,
                                                group_names,
                                                scen.get("start_year"),
                                                scen.get("num_years"),
                                                scenario_id=sid,
                                            )

                                            frate = annual.get(
                                                "FRate", np.zeros((n_years, n_bio))
                                            )
                                            fcatch = annual.get(
                                                "Catch", np.zeros((n_years, n_bio))
                                            )

                                            # Base effort: a column for
                                            # Outside and one for each gear,
                                            # as a scenario's own matrix has
                                            rsim_fishing = RsimFishing(
                                                ForcedEffort=(
                                                    ForcedEffort
                                                    if ForcedEffort is not None
                                                    else np.ones(
                                                        (
                                                            int(scen["num_years"]) * 12,
                                                            len(fleet_names) + 1,
                                                        )
                                                    )
                                                ),
                                                ForcedFRate=frate,
                                                ForcedCatch=fcatch,
                                            )
                                            scen["rsim_fishing"] = rsim_fishing
                                        except (
                                            ValueError,
                                            TypeError,
                                            KeyError,
                                            IndexError,
                                        ) as _e:
                                            logger.debug(
                                                f"Failed to construct RsimFishing: {_e}"
                                            )
                                    except (
                                        ImportError,
                                        ValueError,
                                        TypeError,
                                        KeyError,
                                    ) as _e:
                                        logger.debug(
                                            f"Failed to import Rsim dataclasses or construct them: {_e}"
                                        )
                                except (
                                    ValueError,
                                    TypeError,
                                    KeyError,
                                    IndexError,
                                ) as _e:
                                    logger.debug(
                                        f"Failed to build forcing matrices for scenario {sid}: {_e}"
                                    )
                            except (ValueError, TypeError, KeyError, IndexError) as _e:
                                logger.debug(
                                    f"Failed to resample forcing monthly for scenario {sid}: {_e}"
                                )
                    except (ValueError, TypeError, KeyError, IndexError) as _e:
                        logger.debug(
                            f"Failed to parse forcing for scenario {sid}: {_e}"
                        )
                if fishing_df is not None:
                    if sid is not None and "ScenarioID" in fishing_df.columns:
                        ff = fishing_df[fishing_df["ScenarioID"] == sid].copy()
                    else:
                        ff = fishing_df.copy()
                    scen["fishing_df"] = ff
                    scen["fishing_table"] = fishing_table
                    try:
                        month_label_relative_f = any(
                            str(c).lower().startswith("m")
                            and str(c)[1:].isdigit()
                            and 1 <= int(str(c)[1:]) <= 12
                            for c in ff.columns
                        )
                        fishing_ts = _parse_ecosim_fishing(
                            ff,
                            start_month=int(scen.get("start_month", 1)),
                            month_label_relative=month_label_relative_f,
                        )
                        scen["fishing_ts"] = fishing_ts
                        if (
                            scen.get("start_year") is not None
                            and scen.get("num_years") is not None
                        ):
                            try:
                                scen["fishing_monthly"] = (
                                    _resample_fishing_pivot_to_monthly(
                                        fishing_ts,
                                        int(scen["start_year"]),
                                        int(scen["num_years"]),
                                        start_month=int(scen.get("start_month", 1)),
                                        use_actual_month_lengths=False,
                                    )
                                )
                            except (ValueError, TypeError, KeyError, IndexError) as _e:
                                logger.debug(
                                    f"Failed to resample fishing monthly for scenario {sid}: {_e}"
                                )
                    except (ValueError, TypeError, KeyError, IndexError) as _e:
                        logger.debug(
                            f"Failed to parse fishing for scenario {sid}: {_e}"
                        )

                # Attach the ecospace tables if present
                if ecospace_tables:
                    scen["ecospace"] = {
                        name: table.copy() for name, table in ecospace_tables.items()
                    }

                ecosim_meta["scenarios"].append(scen)
        params.ecosim = ecosim_meta

    n_ped = _apply_ewe_pedigree(params, filepath, groups_df, name_col)
    if n_ped:
        logger.debug("Set %d pedigree CVs from the database", n_ped)

    params.compat = "ewe"  # an EwE model (roadmap decision D1)
    return params


def _parse_ecosim_forcing(
    forcing_df: Optional[pd.DataFrame],
    start_month: Optional[int] = None,
    month_label_relative: bool = False,
) -> Dict[str, Any]:
    """Parse Ecosim forcing DataFrame into a structured dict of time series.

    The function supports multiple formats:
    - Wide format: time column + numeric columns for each variable
    - Long format: rows with ['Time','Parameter','Group','Value'] which will be
      pivoted into a nested dict parameter -> series or parameter -> pivot table
    - Monthly wide formats: columns for months Jan..Dec or M1..M12 (will be melted)
    - Year+Month long formats: use Year and Month columns to compute fractional years
    """
    import numpy as _np

    if forcing_df is None or len(forcing_df) == 0:
        return {}

    df = forcing_df.copy()

    # Normalize month columns if present (wide monthly format)
    month_name_map = _MONTH_NAME_MAP

    # helper: convert a row with Year/Month or Time to fractional year
    def to_frac_year(r):
        try:
            if "Year" in r and pd.notna(r["Year"]):
                y = float(r.get("Year", 0.0))

                # If MonthIdx (from M1..M12 relative labels) is provided, compute actual month and year offset
                if pd.notna(r.get("MonthIdx")) and start_month is not None:
                    idx = int(r.get("MonthIdx"))
                    # actual month number relative to start_month
                    mnum = ((idx - 1 + (start_month - 1)) % 12) + 1
                    year_offset = (idx - 1 + (start_month - 1)) // 12
                    return (y + year_offset) + (float(mnum) - 1.0) / 12.0

                m = r.get("Month", None)
                if isinstance(m, str):
                    m_l = m.strip().lower()
                    mnum = month_name_map.get(m_l[:3], None)
                    if mnum is None:
                        try:
                            mnum = int(m)
                        except (ValueError, TypeError):
                            mnum = 1
                elif pd.notna(m):
                    mnum = int(m)
                else:
                    # default to January when month unknown
                    mnum = 1
                return y + (float(mnum) - 1.0) / 12.0
            else:
                return float(r.get("Time", 0.0))
        except (ValueError, TypeError, KeyError):
            return float(r.get("Time", 0.0))

    # detect month-style columns (e.g., 'Jan', 'M1', 'Month1')
    [c.lower() for c in df.columns]
    month_cols = []
    for i, c in enumerate(df.columns):
        cl = c.lower()
        if cl in month_name_map:
            month_cols.append((c, month_name_map[cl]))
        elif cl.startswith("m") and cl[1:].isdigit() and 1 <= int(cl[1:]) <= 12:
            month_cols.append((c, int(cl[1:])))
        elif cl.startswith("month") and cl[5:].isdigit() and 1 <= int(cl[5:]) <= 12:
            month_cols.append((c, int(cl[5:])))

    other_cols: list = []
    if month_cols:
        # Melt wide monthly format into long rows with Year and Month
        time_col = next((c for c in ["Year", "Time"] if c in df.columns), None)
        # include other identifying columns (Parameter, Group, Gear, etc.) so they are preserved
        value_vars = [c for c, _ in month_cols]
        other_cols = [c for c in df.columns if c not in value_vars and c != time_col]
        id_vars = [time_col] + other_cols if time_col is not None else other_cols
        if id_vars:
            melted = df.melt(
                id_vars=id_vars,
                value_vars=value_vars,
                var_name="MonthCol",
                value_name="Value",
            )

            # map MonthCol to month number
            def month_from_col(m):
                ml = m.lower()
                if ml in month_name_map:
                    return month_name_map[ml]
                # full-name first 3 letters
                ml3 = ml[:3]
                if ml3 in month_name_map:
                    return month_name_map[ml3]
                if ml.startswith("m") and ml[1:].isdigit():
                    return int(ml[1:])
                if ml.startswith("month") and ml[5:].isdigit():
                    return int(ml[5:])
                return None

            melted["MonthRaw"] = melted["MonthCol"].apply(month_from_col)

            # If MonthRaw are 1..12 and month_label_relative is True and start_month provided, remap M1..M12 as relative labels
            if month_label_relative and start_month is not None:

                def rel_to_actual(idx, start):
                    # idx is 1-based index within the series of M1..M12
                    # actual month number:
                    m = ((int(idx) - 1 + (start - 1)) % 12) + 1
                    return m

                # For labels like 'M1'..'M12' we try to detect indices
                def month_index_from_label(lbl):
                    label = str(lbl).lower()
                    if label.startswith("m") and label[1:].isdigit():
                        return int(label[1:])
                    if label.startswith("month") and label[5:].isdigit():
                        return int(label[5:])
                    return None

                # compute Month as actual month
                melted["MonthIdx"] = melted["MonthCol"].apply(month_index_from_label)
                melted["Month"] = melted.apply(
                    lambda r: (
                        rel_to_actual(r["MonthIdx"], start_month)
                        if pd.notna(r["MonthIdx"])
                        else r["MonthRaw"]
                    ),
                    axis=1,
                )
            else:
                melted["Month"] = melted["MonthRaw"]

            # rename time column to Year
            if id_vars:
                melted.rename(columns={id_vars[0]: "Year"}, inplace=True)
            df = melted.drop(columns=["MonthCol", "MonthRaw"]).rename(
                columns={"Value": "Value"}
            )

        df = df.copy()
        df["_TimeFrac"] = df.apply(to_frac_year, axis=1)
        time_col = "_TimeFrac"
    else:
        time_col = next(
            (c for c in ["Time", "Month", "Year", "Timestep", "T"] if c in df.columns),
            None,
        )
        if time_col is None:
            time_col = df.columns[0]

    times = sorted(df[time_col].dropna().unique().tolist())
    parsed: Dict[str, Any] = {"_times": times}

    # If Parameter present but Group column absent and no explicit group columns, map each Parameter to a single-column DataFrame
    group_candidates = [
        c for c in other_cols if c not in (time_col, "ScenarioID", "Parameter")
    ]
    if "Parameter" in df.columns and "Group" not in df.columns and not group_candidates:
        for param in df["Parameter"].unique():
            sub = df[df["Parameter"] == param]
            grouped = sub.groupby(time_col)["Value"].mean()
            pivot_values = grouped.reindex(times).fillna(_np.nan).values
            pivot = pd.DataFrame(pivot_values, index=times, columns=["Value"])
            parsed[str(param)] = pivot
        return parsed

    # If Parameter present but Group column absent, attempt to infer group column
    if "Parameter" in df.columns and "Group" not in df.columns and group_candidates:
        for param in df["Parameter"].unique():
            sub = df[df["Parameter"] == param]
            # Build a pivot where the detected group column name becomes the column header
            grp = group_candidates[0]
            grouped = sub.groupby(time_col)["Value"].mean()
            pivot_values = grouped.reindex(times).fillna(_np.nan).values
            pivot = pd.DataFrame(pivot_values, index=times, columns=[grp])
            parsed[str(param)] = pivot
        return parsed

    # If long format with Parameter/Group/Value columns, pivot per parameter
    if all(c in df.columns for c in ["Parameter", "Group", "Value"]):
        for param in df["Parameter"].unique():
            sub = df[df["Parameter"] == param]
            pivot = sub.pivot_table(
                index=time_col, columns="Group", values="Value", aggfunc="mean"
            )
            pivot = pivot.reindex(times).fillna(_np.nan)
            parsed[str(param)] = pivot
        return parsed

    # Default: treat numeric columns as series
    keys = ("ScenarioID", time_col, "Year", "Month")
    # a series holds numbers, whatever it is called
    df = number_columns(df, [col for col in df.columns if col not in keys])
    for col in df.columns:
        if col in keys:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            series = df.groupby(time_col)[col].mean()
            series = series.reindex(times).fillna(_np.nan)
            parsed[col] = series.values

    return parsed


def _parse_ecosim_fishing(
    fishing_df: Optional[pd.DataFrame],
    start_month: Optional[int] = None,
    month_label_relative: bool = False,
) -> Dict[str, Any]:
    """Parse Ecosim fishing DataFrame into structured time x gear matrices.

    Detects a time column and a gear identifier column (Gear, GearID, Fleet).
    Supports monthly wide formats (Jan..Dec columns) and Year+Month long formats.
    Returns dict with pivoted numeric columns (Effort, FRate, Catch) keyed by
    their column name and a '_times' key with the sorted times.
    """
    if fishing_df is None or len(fishing_df) == 0:
        return {}

    df = fishing_df.copy()

    # detect monthly wide columns similarly to forcing
    month_name_map = _MONTH_NAME_MAP
    month_cols = []
    for c in df.columns:
        cl = c.lower()
        if cl in month_name_map:
            month_cols.append((c, month_name_map[cl]))
        elif cl.startswith("m") and cl[1:].isdigit() and 1 <= int(cl[1:]) <= 12:
            month_cols.append((c, int(cl[1:])))
        elif cl.startswith("month") and cl[5:].isdigit() and 1 <= int(cl[5:]) <= 12:
            month_cols.append((c, int(cl[5:])))

    # If month_cols found and Year present, melt into Year+Month long format
    if month_cols and "Year" in df.columns:
        time_col = "Year"
        value_vars = [c for c, _ in month_cols]
        other_cols = [c for c in df.columns if c not in value_vars and c != time_col]
        id_vars = [time_col] + other_cols if time_col is not None else other_cols
        melted = df.melt(
            id_vars=id_vars,
            value_vars=value_vars,
            var_name="MonthCol",
            value_name="Value",
        )

        def month_from_col(m):
            ml = m.lower()
            if ml in month_name_map:
                return month_name_map[ml]
            if ml.startswith("m") and ml[1:].isdigit():
                return int(ml[1:])
            if ml.startswith("month") and ml[5:].isdigit():
                return int(ml[5:])
            return None

        melted["Month"] = melted["MonthCol"].apply(month_from_col)
        # keep other identifying columns if present (Gear etc.)
        df = melted

    # Year+Month handling
    if "Year" in df.columns and "Month" in df.columns:

        def to_frac_year(r):
            try:
                y = float(r["Year"])
                m = r["Month"]
                if isinstance(m, str):
                    m_l = m.strip().lower()
                    mnum = month_name_map.get(m_l[:3], None)
                    if mnum is None:
                        try:
                            mnum = int(m)
                        except (ValueError, TypeError):
                            mnum = 1
                else:
                    mnum = int(m)
                return y + (float(mnum) - 1.0) / 12.0
            except (ValueError, TypeError, KeyError):
                return float(r.get("Time", 0.0))

        df = df.copy()
        df["_TimeFrac"] = df.apply(to_frac_year, axis=1)
        time_col = "_TimeFrac"
    else:
        time_col = next(
            (c for c in ["Time", "Month", "Year", "Timestep", "T"] if c in df.columns),
            None,
        )
        if time_col is None:
            time_col = df.columns[0]

    gear_col = next(
        (c for c in ["Gear", "GearID", "Fleet", "FleetID"] if c in df.columns), None
    )

    times = sorted(df[time_col].dropna().unique().tolist())
    parsed: Dict[str, Any] = {"_times": times}

    if gear_col is not None:
        keys = (
            "ScenarioID",
            time_col,
            gear_col,
            "Year",
            "Month",
            "MonthCol",
            "Value",
        )
        # the other columns hold numbers, whatever they are called; the one
        # that names the gears is not among them
        df = number_columns(df, [col for col in df.columns if col not in keys])
        for col in df.columns:
            if col in keys:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                pivot = df.pivot_table(
                    index=time_col, columns=gear_col, values=col, aggfunc="mean"
                )
                pivot = pivot.reindex(times).fillna(0.0)
                parsed[col] = pivot
        # Also handle the case where values are in 'Value' column with Gear specified
        if (
            "Value" in df.columns
            and gear_col is not None
            and (
                "Catch" in df.columns or "Effort" in df.columns or "FRate" in df.columns
            )
        ):
            # already handled above via specific columns
            pass
        elif (
            "Value" in df.columns and gear_col is not None and "Parameter" in df.columns
        ):
            for param in df["Parameter"].unique():
                sub = df[df["Parameter"] == param]
                pivot = sub.pivot_table(
                    index=time_col, columns=gear_col, values="Value", aggfunc="mean"
                )
                pivot = pivot.reindex(times).fillna(0.0)
                parsed[param] = pivot
        elif (
            "Value" in df.columns
            and gear_col is not None
            and "Parameter" not in df.columns
        ):
            # Generic wide-format fishing where monthly columns contain 'Value' per gear
            pivot = df.pivot_table(
                index=time_col, columns=gear_col, values="Value", aggfunc="mean"
            )
            pivot = pivot.reindex(times).fillna(0.0)
            parsed["Effort"] = pivot
    else:
        keys = ("ScenarioID", time_col, "Year", "Month", "MonthCol")
        # a series holds numbers, whatever it is called
        df = number_columns(df, [col for col in df.columns if col not in keys])
        for col in df.columns:
            if col in keys:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                series = df.groupby(time_col)[col].mean()
                series = series.reindex(times).fillna(0.0)
                parsed[col] = series.values
        # long-format Year/Month with Value column
        if "Value" in df.columns and "Year" in df.columns and "Month" in df.columns:
            # If there's a 'Parameter' column, split by it
            if "Parameter" in df.columns:
                for param in df["Parameter"].unique():
                    sub = df[df["Parameter"] == param]
                    series = sub.groupby(time_col)["Value"].mean()
                    series = series.reindex(times).fillna(0.0)
                    parsed[param] = series.values
            else:
                series = df.groupby(time_col)["Value"].mean()
                series = series.reindex(times).fillna(0.0)
                parsed["Value"] = series.values

    return parsed


# ------------------------- Monthly resampling helpers -------------------------


def _to_absolute_years(times: list, start_year: Optional[int]) -> list:
    """Convert times to absolute years.

    Heuristic:
    - If times look like full years (>= 1900), return as floats
    - Otherwise treat them as year offsets from start_year (or 0 if None)
    """
    times_f = [float(t) for t in times]
    if any(t >= 1900 for t in times_f):
        return times_f
    base = float(start_year) if start_year is not None else 0.0
    return [base + t for t in times_f]


def _resample_to_monthly(
    parsed_ts: Dict[str, Any],
    start_year: Optional[int],
    num_years: Optional[int],
    start_month: int = 1,
    use_actual_month_lengths: bool = False,
) -> Dict[str, Any]:
    """Resample parsed time series to monthly time steps (years fractional).

    Returns dict containing '_monthly_times' (array of year.fraction) and
    arrays for each numeric series interpolated to monthly points.
    """
    import numpy as _np

    result: Dict[str, Any] = {}

    if parsed_ts is None or "_times" not in parsed_ts or not parsed_ts["_times"]:
        return result

    if num_years is None or num_years <= 0:
        # Nothing to resample to
        return result

    months = int(num_years * 12)
    monthly_years = []
    for m in range(months):
        rel = (start_month - 1 + m) % 12 + 1
        year_offset = (start_month - 1 + m) // 12
        y = float(start_year + year_offset)
        if use_actual_month_lengths:
            import calendar as _cal

            days_in_year = 366 if _cal.isleap(int(y)) else 365
            month_mid = (1 + _cal.monthrange(int(y), rel)[1]) // 2
            day_of_year = (
                sum(_cal.monthrange(int(y), mm)[1] for mm in range(1, rel)) + month_mid
            )
            frac = (day_of_year - 1) / float(days_in_year)
            monthly_years.append(y + frac)
        else:
            monthly_years.append(y + (rel - 1) / 12.0)
    monthly_years = _np.array(monthly_years)

    times = parsed_ts["_times"]
    times_abs = _to_absolute_years(times, start_year)

    result["_monthly_times"] = monthly_years

    for key, vals in parsed_ts.items():
        if key == "_times":
            continue
        # If vals is a DataFrame (pivot), interpolate each column to monthly
        if isinstance(vals, pd.DataFrame):
            cols = list(vals.columns)
            # Ensure index order matches times
            df = vals.reindex(parsed_ts["_times"]).astype(float)
            interp_cols = []
            for col in cols:
                col_vals = df[col].values
                # work with finite values for interpolation to avoid NaNs
                finite_mask = _np.isfinite(col_vals)
                if finite_mask.sum() == 0:
                    # no data: fill with NaN
                    monthly_vals = _np.full(months, _np.nan)
                elif finite_mask.sum() == 1:
                    # single value: fill all months with that value
                    monthly_vals = _np.full(months, float(col_vals[finite_mask][0]))
                else:
                    # interpolate using finite points only
                    try:
                        x_known = _np.array(parsed_ts["_times"])[finite_mask]
                        y_known = col_vals[finite_mask]
                        monthly_vals = _np.interp(
                            monthly_years,
                            x_known,
                            y_known,
                            left=y_known[0],
                            right=y_known[-1],
                        )
                    except (ValueError, IndexError):
                        monthly_vals = _np.interp(
                            monthly_years,
                            times_abs,
                            _np.nan_to_num(col_vals, nan=0.0),
                            left=0.0,
                            right=0.0,
                        )
                interp_cols.append(monthly_vals)
            dfm = pd.DataFrame(
                _np.column_stack(interp_cols), index=monthly_years, columns=cols
            )
            result[key] = dfm
            continue

        # Numeric vector (1D)
        try:
            arr = _np.asarray(vals, dtype=float)
        except (ValueError, TypeError):
            # Skip non-numeric here
            continue
        if arr.shape[0] != len(times_abs):
            # Can't align; skip
            continue
        # Interpolate with flat fill beyond bounds
        monthly_vals = _np.interp(
            monthly_years, times_abs, arr, left=arr[0], right=arr[-1]
        )
        result[key] = monthly_vals

    return result


def _resample_fishing_pivot_to_monthly(
    fishing_ts: Dict[str, Any],
    start_year: Optional[int],
    num_years: Optional[int],
    start_month: int = 1,
    use_actual_month_lengths: bool = False,
) -> Dict[str, Any]:
    """Resample fishing pivot tables (DataFrame per variable) to monthly.

    Returns dict with '_monthly_times' and for each pivot a DataFrame indexed by months.
    """
    import numpy as _np

    result: Dict[str, Any] = {}
    if fishing_ts is None or "_times" not in fishing_ts or not fishing_ts["_times"]:
        return result
    if num_years is None or num_years <= 0:
        return result

    months = int(num_years * 12)
    monthly_years = []
    for m in range(months):
        rel = (start_month - 1 + m) % 12 + 1
        year_offset = (start_month - 1 + m) // 12
        y = float(start_year + year_offset)
        if use_actual_month_lengths:
            import calendar as _cal

            days_in_year = 366 if _cal.isleap(int(y)) else 365
            month_mid = (1 + _cal.monthrange(int(y), rel)[1]) // 2
            day_of_year = (
                sum(_cal.monthrange(int(y), mm)[1] for mm in range(1, rel)) + month_mid
            )
            frac = (day_of_year - 1) / float(days_in_year)
            monthly_years.append(y + frac)
        else:
            monthly_years.append(y + (rel - 1) / 12.0)
    monthly_years = _np.array(monthly_years)
    times = fishing_ts["_times"]
    times_abs = _to_absolute_years(times, start_year)

    result["_monthly_times"] = monthly_years

    for key, pivot in fishing_ts.items():
        if key == "_times":
            continue
        # If pivot is a DataFrame, interpolate each column
        try:
            if isinstance(pivot, pd.DataFrame):
                # Ensure pivot index order matches times
                pivot2 = pivot.reindex(times).astype(float)
                interp_data = []
                cols = list(pivot2.columns)
                for col in cols:
                    col_vals = pivot2[col].values
                    finite_mask = _np.isfinite(col_vals)
                    if finite_mask.sum() == 0:
                        monthly_vals = _np.full(months, _np.nan)
                    elif finite_mask.sum() == 1:
                        monthly_vals = _np.full(months, float(col_vals[finite_mask][0]))
                    else:
                        x_known = _np.array(times)[finite_mask]
                        y_known = col_vals[finite_mask]
                        monthly_vals = _np.interp(
                            monthly_years,
                            x_known,
                            y_known,
                            left=y_known[0],
                            right=y_known[-1],
                        )
                    interp_data.append(monthly_vals)
                # Build DataFrame months x cols
                dfm = pd.DataFrame(
                    _np.column_stack(interp_data), index=monthly_years, columns=cols
                )
                # Pad with leading column 0 for 'Outside' or placeholder so gear indices start at column 1
                try:
                    pad = pd.DataFrame(
                        _np.zeros((len(monthly_years), 1)),
                        index=monthly_years,
                        columns=[0],
                    )
                    dfm = pd.concat([pad, dfm], axis=1)
                except (ValueError, TypeError):
                    logger.debug(
                        "Failed to pad forcing DataFrame with leading zero column",
                        exc_info=True,
                    )
                result[key] = dfm
            else:
                # fallback to scalar series handling
                try:
                    arr = pd.Series(pivot)
                    arr_vals = arr.astype(float).values
                    if len(arr_vals) == len(times_abs):
                        monthly_vals = _np.interp(
                            monthly_years,
                            times_abs,
                            arr_vals,
                            left=arr_vals[0],
                            right=arr_vals[-1],
                        )
                        result[key] = monthly_vals
                except (ValueError, TypeError, IndexError):
                    continue
        except (ValueError, TypeError, KeyError, IndexError):
            continue

    return result


def _build_forcing_matrices(
    forcing_ts: Dict[str, Any],
    group_names: List[str],
    start_year: Optional[int],
    num_years: Optional[int],
) -> Dict[str, Any]:
    """Construct forcing matrices aligned to PyPath groups.

    Returns a dict with keys: ForcedPrey, ForcedMort, ForcedRecs, ForcedSearch,
    ForcedActresp, ForcedMigrate, ForcedBio (each an ndarray shape months x (n_groups+1))
    and ForcedEffort (months x n_gears+1 if available).

    Works from parsed forcing_ts which may contain pivot tables per parameter
    (long format) or simple series. Missing parameters get sensible defaults.
    """
    import numpy as _np

    result: Dict[str, Any] = {}

    if "_monthly_times" not in forcing_ts or num_years is None or num_years <= 0:
        return result

    months = int(num_years * 12)
    n_groups = len(group_names)
    # Include 'Outside' as index 0
    ncols = n_groups + 1

    # Defaults
    defaults = {
        "ForcedPrey": 1.0,
        "ForcedMort": 1.0,
        "ForcedRecs": 1.0,
        "ForcedSearch": 1.0,
        "ForcedActresp": 1.0,
        "ForcedMigrate": 0.0,
        "ForcedBio": -1.0,
    }

    for param, dflt in defaults.items():
        mat = _np.full((months, ncols), dflt, dtype=float)
        # Set outside column to dflt as well (index 0)
        mat[:, 0] = dflt
        # Try to fill from forcing_ts if present: long-format pivot with group columns
        val = forcing_ts.get(param)
        if isinstance(val, pd.DataFrame):
            # val index corresponds to monthly times already
            df = val
            # Loop over group_names and copy column if exists
            for gi, g in enumerate(group_names, start=1):
                if g in df.columns:
                    col_vals = df[g].astype(float).values
                    if len(col_vals) == months:
                        mat[:, gi] = col_vals
                    else:
                        # Attempt to interpolate/repeat
                        try:
                            times = forcing_ts["_times"]
                            times_abs = _to_absolute_years(times, start_year)
                            monthly = _np.interp(
                                forcing_ts["_monthly_times"],
                                times_abs,
                                df[g].astype(float).reindex(times).fillna(dflt).values,
                                left=df[g].astype(float).values[0],
                                right=df[g].astype(float).values[-1],
                            )
                            mat[:, gi] = monthly
                        except (ValueError, IndexError):
                            logger.debug(
                                "Failed to interpolate forcing time series for group %s",
                                g,
                                exc_info=True,
                            )
        elif isinstance(val, dict) or isinstance(val, list) or val is None:
            # Skip; already handled elsewhere
            pass
        result[param] = mat

    # ForcedEffort handling: if found in forcing_ts as 'ForcedEffort' pivot
    fe = forcing_ts.get("ForcedEffort")
    if isinstance(fe, pd.DataFrame):
        # Pivot has columns as gears -> build months x (n_gears+1) with leading 1.0
        cols = list(fe.columns)
        n_gears = len(cols)
        fe_mat = _np.ones((months, n_gears + 1), dtype=float)
        for gi, g in enumerate(cols, start=1):
            vals = fe[g].astype(float).values
            if len(vals) == months:
                fe_mat[:, gi] = vals
            else:
                try:
                    times = forcing_ts["_times"]
                    times_abs = _to_absolute_years(times, start_year)
                    fe_mat[:, gi] = _np.interp(
                        forcing_ts["_monthly_times"],
                        times_abs,
                        fe[g].astype(float).reindex(times).fillna(1.0).values,
                    )
                except (ValueError, IndexError):
                    logger.debug(
                        "Failed to interpolate ForcedEffort for gear %s",
                        g,
                        exc_info=True,
                    )
        result["ForcedEffort"] = fe_mat

    return result


def _parse_annual_fishing(
    frate_df: Optional[pd.DataFrame],
    catch_df: Optional[pd.DataFrame],
    group_names: List[str],
    start_year: Optional[int],
    num_years: Optional[int],
    scenario_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse annual fishing FRate and Catch tables into matrices.

    Supports long format with columns ['Year','Group','FRate'] or wide format
    where group names are columns. Returns dict with 'FRate' and 'Catch' arrays
    shaped (n_years, n_groups+1) where first column is 'Outside' (zeros).
    """
    import numpy as _np

    result: Dict[str, Any] = {}
    if num_years is None or num_years <= 0:
        return result

    years = (
        [int(start_year + y) for y in range(int(num_years))]
        if start_year is not None
        else None
    )
    n_groups = len(group_names)
    ncols = n_groups + 1  # include 'Outside'
    nyrs = int(num_years)

    # Initialize arrays
    frate_mat = _np.zeros((nyrs, ncols), dtype=float)
    catch_mat = _np.zeros((nyrs, ncols), dtype=float)

    # Helper to map a long-format df
    def _apply_long(df, colname, mat):
        if df is None or df.empty:
            return
        if "ScenarioID" in df.columns and scenario_id is not None:
            df2 = df[df["ScenarioID"] == scenario_id]
        else:
            df2 = df
        for _, row in df2.iterrows():
            try:
                yr = int(row.get("Year", row.get("Time", None)))
                if years is not None and yr not in years:
                    continue
                year_idx = (
                    years.index(yr)
                    if years is not None
                    else int(yr) - (years[0] if years else 0)
                )
                grp = row.get("Group") or row.get("GroupName") or row.get("Name")
                if grp is None:
                    continue
                # find group index
                if grp in group_names:
                    gi = group_names.index(grp) + 1
                else:
                    # attempt numeric index
                    try:
                        gi = int(grp)
                    except (ValueError, TypeError):
                        continue
                val = row.get(colname, row.get("Value", None))
                if val is None:
                    continue
                mat[year_idx, gi] = float(val)
            except (ValueError, TypeError, KeyError, IndexError):
                continue

    # Long-format detection
    if frate_df is not None:
        if any(c in frate_df.columns for c in ["Year", "Group"]) and any(
            c in frate_df.columns for c in ["FRate", "Value"]
        ):
            _apply_long(frate_df, "FRate", frate_mat)
        else:
            # wide format: columns as groups, index or 'Year' column
            time_col = next(
                (c for c in ["Year", "Time"] if c in frate_df.columns), None
            )
            if time_col is not None:
                # a group's column holds numbers, whatever the group is called
                frate_df = number_columns(
                    frate_df, [g for g in group_names if g in frate_df.columns]
                )
                for g in group_names:
                    if g in frate_df.columns:
                        # match rows by year
                        for _, r in frate_df.iterrows():
                            yr = int(r[time_col])
                            if years is not None and yr in years:
                                yi = years.index(yr)
                                frate_mat[yi, group_names.index(g) + 1] = float(r[g])

    if catch_df is not None:
        if any(c in catch_df.columns for c in ["Year", "Group"]) and any(
            c in catch_df.columns for c in ["Catch", "Value"]
        ):
            _apply_long(catch_df, "Catch", catch_mat)
        else:
            time_col = next(
                (c for c in ["Year", "Time"] if c in catch_df.columns), None
            )
            if time_col is not None:
                catch_df = number_columns(
                    catch_df, [g for g in group_names if g in catch_df.columns]
                )
                for g in group_names:
                    if g in catch_df.columns:
                        for _, r in catch_df.iterrows():
                            yr = int(r[time_col])
                            if years is not None and yr in years:
                                yi = years.index(yr)
                                catch_mat[yi, group_names.index(g) + 1] = float(r[g])

    result["FRate"] = frate_mat
    result["Catch"] = catch_mat
    result["years"] = years

    return result


def _map_ecospace_tables(filepath: str) -> Dict[str, Any]:
    """Attempt to read Ecospace-related tables and return a dict of DataFrames.

    Uses the table-variant helper to allow multiple naming conventions. Returns only
    the tables that can be read successfully.
    """
    tables: Dict[str, Any] = {}

    grid = _try_read_table_variants(
        filepath, ["EcospaceGrid", "Ecospace_Grid", "EcospaceGridTable"]
    )
    if grid is not None:
        tables["EcospaceGrid"] = grid

    habitat = _try_read_table_variants(
        filepath,
        [
            "EcospaceHabitat",
            "EcospaceLayer",
            "Ecospace_Habitat",
            "Ecospace Habitat",
            "EcospaceLayerTable",
        ],
    )
    if habitat is not None:
        tables["EcospaceHabitat"] = habitat

    dispersal = _try_read_table_variants(
        filepath, ["EcospaceDispersal", "Ecospace_Dispersal", "EcospaceDispersalTable"]
    )
    if dispersal is not None:
        tables["EcospaceDispersal"] = dispersal

    forcing = _try_read_table_variants(
        filepath, ["EcospaceForcing", "EcospaceForcings", "EcospaceLayerForcing"]
    )
    if forcing is not None:
        tables["EcospaceForcing"] = forcing

    return tables


def _construct_ecospace_params(ecospace_tables: Dict[str, Any], group_names: List[str]):
    """Construct an EcospaceParams object from mapped tables.

    The builder is conservative and tolerant of missing fields. It only
    constructs a params object when it can infer at least patch IDs and
    habitat matrices; otherwise returns None.
    """
    if not ecospace_tables:
        return None
    try:
        import numpy as _np
        import scipy.sparse as _sps

        from pypath.spatial.ecospace_params import EcospaceGrid, EcospaceParams
    except ImportError:
        return None

    # Grid
    grid_df = ecospace_tables.get("EcospaceGrid")
    patch_ids = None
    patch_areas = None
    patch_centroids = None

    logger.info("_construct_ecospace_params: grid_df present=%s", grid_df is not None)

    if grid_df is not None and len(grid_df) > 0:
        id_col = next(
            (c for c in ["PatchID", "ID", "Patch"] if c in grid_df.columns), None
        )
        area_col = next(
            (c for c in ["Area", "PatchArea"] if c in grid_df.columns), None
        )
        lon_col = next(
            (c for c in ["Lon", "Longitude", "X"] if c in grid_df.columns), None
        )
        lat_col = next(
            (c for c in ["Lat", "Latitude", "Y"] if c in grid_df.columns), None
        )

        if id_col is not None:
            patch_ids = grid_df[id_col].tolist()
        if area_col is not None:
            patch_areas = _np.asarray(grid_df[area_col].astype(float).tolist())
        if lon_col is not None and lat_col is not None:
            patch_centroids = _np.vstack(
                (
                    grid_df[lon_col].astype(float).values,
                    grid_df[lat_col].astype(float).values,
                )
            ).T

        logger.info(
            "_construct_ecospace_params: patch_ids=%s, patch_areas_shape=%s, patch_centroids_shape=%s",
            patch_ids,
            None if patch_areas is None else patch_areas.shape,
            None if patch_centroids is None else patch_centroids.shape,
        )

    # Fallback: infer from habitat table
    habitat_df = (
        ecospace_tables.get("EcospaceHabitat")
        if ecospace_tables.get("EcospaceHabitat") is not None
        else ecospace_tables.get("EcospaceLayer")
    )
    if habitat_df is not None and len(habitat_df) > 0:
        patch_col = next(
            (c for c in ["Patch", "PatchID", "Cell"] if c in habitat_df.columns), None
        )
        group_col = next(
            (c for c in ["Group", "GroupName", "Species"] if c in habitat_df.columns),
            None,
        )
        value_col = next(
            (
                c
                for c in ["Value", "Suitability", "Preference"]
                if c in habitat_df.columns
            ),
            None,
        )
        logger.info(
            "_construct_ecospace_params: habitat_cols patch=%s, group=%s, value=%s",
            patch_col,
            group_col,
            value_col,
        )
        if patch_ids is None and patch_col is not None:
            patch_ids = sorted(habitat_df[patch_col].dropna().unique().tolist())
        # build habitat matrix if group info present
        if group_col is not None and patch_col is not None and value_col is not None:
            groups_present = sorted(habitat_df[group_col].dropna().unique().tolist())
            patches_present = sorted(habitat_df[patch_col].dropna().unique().tolist())
            logger.info(
                "_construct_ecospace_params: groups_present=%s, patches_present=%s",
                groups_present,
                patches_present,
            )
            # Map group_names to groups_present order if possible
            n_groups = len(group_names)
            n_patches = (
                len(patch_ids) if patch_ids is not None else len(patches_present)
            )

            habitat_pref = _np.zeros((n_groups, n_patches), dtype=float)
            habitat_cap = _np.ones((n_groups, n_patches), dtype=float)

            for _, row in habitat_df.iterrows():
                g = row.get(group_col)
                p = row.get(patch_col)
                v = row.get(value_col)
                if pd.isna(g) or pd.isna(p) or pd.isna(v):
                    continue
                try:
                    gi = group_names.index(str(g))
                except ValueError:
                    # skip groups not in model
                    continue
                try:
                    pi = patch_ids.index(p)
                except ValueError:
                    # try to coerce to int index
                    try:
                        pi = int(p) - 1
                    except (ValueError, TypeError):
                        continue
                habitat_pref[gi, pi] = float(v)

            # Normalize prefs to 0..1
            habitat_pref = _np.clip(habitat_pref, 0.0, 1.0)

            # Build fallback grid if necessary
            if patch_areas is None:
                n_patches = habitat_pref.shape[1]
                patch_areas = _np.ones(n_patches, dtype=float)
            if patch_centroids is None:
                patch_centroids = _np.zeros((habitat_pref.shape[1], 2), dtype=float)
            if patch_ids is None:
                patch_ids = list(range(1, habitat_pref.shape[1] + 1))

            # adjacency: attempt to infer from centroids if available
            if patch_centroids is not None and len(patch_centroids) >= 2:
                # Compute pairwise distances (in km using haversine if lat/lon looks like degrees)
                def haversine_km(lonlat1, lonlat2):
                    # lonlat arrays [lon, lat] in degrees
                    lon1, lat1 = _np.radians(lonlat1[:, 0]), _np.radians(lonlat1[:, 1])
                    lon2, lat2 = _np.radians(lonlat2[:, 0]), _np.radians(lonlat2[:, 1])
                    dlon = lon2[None, :] - lon1[:, None]
                    dlat = lat2[None, :] - lat1[:, None]
                    a = (
                        _np.sin(dlat / 2.0) ** 2
                        + _np.cos(lat1)[:, None]
                        * _np.cos(lat2)[None, :]
                        * _np.sin(dlon / 2.0) ** 2
                    )
                    c = 2 * _np.arcsin(_np.sqrt(a))
                    R = 6371.0
                    return R * c

                # If values are in plausible degree ranges, use haversine
                lonvals = patch_centroids[:, 0]
                latvals = patch_centroids[:, 1]
                use_haversine = bool(
                    (
                        _np.all(lonvals <= 180)
                        and _np.all(lonvals >= -180)
                        and _np.all(latvals <= 90)
                        and _np.all(latvals >= -90)
                    )
                )
                if use_haversine:
                    dists = haversine_km(patch_centroids, patch_centroids)
                else:
                    # fallback: euclidean distances in coordinate units
                    dists = _np.linalg.norm(
                        patch_centroids[:, None, :] - patch_centroids[None, :, :],
                        axis=2,
                    )

                n_p = dists.shape[0]
                # Build sparse adjacency by connecting each patch to up to k nearest neighbors (k= min(6, n-1))
                k = min(6, n_p - 1)
                rows = []
                cols = []
                vals = []
                edge_lengths = {}
                for i in range(n_p):
                    neigh_idx = _np.argsort(dists[i, :])
                    # skip self (first element)
                    neigh_idx = [int(j) for j in neigh_idx if j != i][:k]
                    for j in neigh_idx:
                        rows.append(i)
                        cols.append(j)
                        vals.append(1.0)
                        # store edge length using sorted tuple key to keep undirected uniqueness
                        key = (min(i, j), max(i, j))
                        edge_lengths[key] = float(dists[i, j])
                adj = _sps.csr_matrix(
                    (
                        _np.array(vals, dtype=float),
                        (_np.array(rows, dtype=int), _np.array(cols, dtype=int)),
                    ),
                    shape=(n_p, n_p),
                )
                # Ensure adjacency is symmetric by taking the maximum with its transpose
                try:
                    adj = adj.maximum(adj.transpose())
                except (ValueError, TypeError):
                    # Fallback: make dense and symmetrize
                    mat = adj.toarray()
                    mat = ((mat + mat.T) > 0).astype(float)
                    adj = _sps.csr_matrix(mat)
            else:
                adj = _sps.csr_matrix(
                    (_np.zeros((len(patch_ids), len(patch_ids)))), dtype=float
                )
                edge_lengths = {}

            grid = EcospaceGrid(
                n_patches=len(patch_ids),
                patch_ids=_np.asarray(patch_ids),
                patch_areas=patch_areas,
                patch_centroids=patch_centroids,
                adjacency_matrix=adj,
                edge_lengths=edge_lengths,
            )

            # Dispersal rates
            dispersal_df = ecospace_tables.get("EcospaceDispersal")
            if dispersal_df is not None and len(dispersal_df) > 0:
                dr_col = next(
                    (c for c in ["Dispersal", "Rate"] if c in dispersal_df.columns),
                    None,
                )
                grp_col = next(
                    (c for c in ["Group", "GroupName"] if c in dispersal_df.columns),
                    None,
                )
                dispersal_rate = _np.zeros(len(group_names), dtype=float)
                if dr_col and grp_col:
                    for _, r in dispersal_df.iterrows():
                        try:
                            gi = group_names.index(str(r[grp_col]))
                        except ValueError:
                            continue
                        dispersal_rate[gi] = float(r[dr_col])
                else:
                    dispersal_rate = _np.zeros(len(group_names), dtype=float)
            else:
                dispersal_rate = _np.zeros(len(group_names), dtype=float)

            advection_enabled = _np.zeros(len(group_names), dtype=bool)
            gravity_strength = _np.zeros(len(group_names), dtype=float)

            ecospace_params = EcospaceParams(
                grid=grid,
                habitat_preference=habitat_pref,
                habitat_capacity=habitat_cap,
                dispersal_rate=dispersal_rate,
                advection_enabled=advection_enabled,
                gravity_strength=gravity_strength,
                external_flux=None,
                environmental_drivers=None,
            )

            logger.info(
                "_construct_ecospace_params: constructed EcospaceParams n_patches=%d n_groups=%d",
                grid.n_patches,
                habitat_pref.shape[0],
            )
            return ecospace_params

    logger.info(
        "_construct_ecospace_params: Not enough data to construct EcospaceParams: grid_present=%s, habitat_present=%s",
        "EcospaceGrid" in ecospace_tables,
        "EcospaceHabitat" in ecospace_tables or "EcospaceLayer" in ecospace_tables,
    )
    return None


def _build_scenario_overrides(
    params: "RpathParams",
    scenario_meta: dict,
    group_names: list,
) -> Optional[dict]:
    """Build scenario_overrides dict from EwE database scenario tables.

    Extracts FtimeAdjust per group and VV overrides from the
    EcosimScenarioGroup and EcosimScenarioForcingMatrix tables.
    Returns direct 0-based model indices (not EcopathGroupIDs).

    Parameters
    ----------
    params : RpathParams
        Model parameters (must have model["Group"])
    scenario_meta : dict
        Scenario metadata dict containing scenario_group_df and forcing_matrix_df
    group_names : list
        List of group names from the model (0-based order)

    Returns
    -------
    dict or None
        Dict with 'ftime_adjust' and/or 'vv_overrides' keys using 0-based
        model indices, or None if no data.
    """
    overrides: Dict[str, Any] = {}

    sg_df = scenario_meta.get("scenario_group_df")
    if sg_df is None or len(sg_df) == 0:
        return None

    # EwE identifies groups by ID in creation order; the model order is
    # EcopathGroup.Sequence, and the two differ in real databases (LT2022:
    # Detritus is GroupID 1 and the last group). Only the ID -> name chain is
    # reliable; without it, settings would land on the wrong groups.
    id_to_name = scenario_meta.get("group_id_to_name") or {}
    if not id_to_name:
        logger.warning(
            "Ecosim scenario group settings skipped: no EcopathGroupID -> name map"
        )
        return None

    try:
        model_groups = params.model["Group"].tolist()
    except (AttributeError, KeyError):
        model_groups = group_names or []
    model_idx = {str(g).strip(): i for i, g in enumerate(model_groups)}

    egid_to_idx: Dict[int, int] = {}
    esim_to_idx: Dict[int, int] = {}
    for _, row in sg_df.iterrows():
        egid = _int_or_none(row.get("EcopathGroupID"))
        if egid is None:
            continue
        name = id_to_name.get(egid)
        idx = model_idx.get(str(name).strip()) if name is not None else None
        if idx is None:
            logger.warning(
                "Ecosim scenario group with EcopathGroupID %s matches no model group",
                egid,
            )
            continue
        egid_to_idx[egid] = idx
        esim_gid = _int_or_none(row.get("GroupID"))
        if esim_gid is not None:
            esim_to_idx[esim_gid] = idx

    ftime_adjust: Dict[int, float] = {}
    for _, row in sg_df.iterrows():
        egid = _int_or_none(row.get("EcopathGroupID"))
        ftadj = _ewe_number(row.get("FtimeAdjust"))
        # none of these settings can be negative (an EwE-F conversion can
        # carry EwE-F's -999 marker)
        if egid in egid_to_idx and ftadj is not None and ftadj >= 0:
            ftime_adjust[egid_to_idx[egid]] = ftadj
    if ftime_adjust:
        overrides["ftime_adjust"] = ftime_adjust

    # Other per-group Ecosim settings EwE6 applies (EcosimScenarioGroup).
    for column, key in (
        ("MoPred", "mo_pred"),
        ("FtimeMax", "ftime_max"),
        ("Pbmaxs", "pb_maxs"),
        ("SwitchPower", "switch_power"),
        # predator effect on feeding time (cEcoSimModel.vb 3309-3314, 1765)
        ("RiskTime", "risk_time"),
        # QBmax / QB0 of EwE's handling time (cEcoSimModel.vb 3286, 3379)
        ("CmCo", "cm_co"),
        # share of predation mortality that is additive (vb 3802-3816, 3074)
        ("AdditivePredMort", "padd_p"),
    ):
        if column not in sg_df.columns:
            continue
        values: Dict[int, float] = {}
        for _, row in sg_df.iterrows():
            egid = _int_or_none(row.get("EcopathGroupID"))
            val = _ewe_number(row.get(column))
            if egid in egid_to_idx and val is not None and val >= 0:
                values[egid_to_idx[egid]] = val
        if values:
            overrides[key] = values

    # Von Bertalanffy K per group (EcopathGroup.vbK), with EwE6's default for
    # consumers that have none (SetDefaultParameters).
    group_vbk = scenario_meta.get("group_vbk") or {}
    if group_vbk:
        vbk = _ewe_group_vbk(params, egid_to_idx, group_vbk)
        if vbk:
            overrides["vbk"] = vbk

    # Scenario-level options (EcosimScenario).
    settings = scenario_meta.get("ecosim_settings") or {}
    # EwE 6.7.144 always runs with UseVarPQ False: cEwEDatabase.ReadSafe treats
    # a stored Boolean True as its -9999 "ignore" value (Convert.ToBoolean of
    # -9999 is True) and returns the default, False (cDBDataSource.vb:3739).
    # Confirmed by the headless EwE run of LT2022 scenario 16. PyPath follows
    # EwE; set params.UseVarPQ = True after import to use the variable P/Q.
    use_var_pq = settings.get("UseVarPQ")
    if use_var_pq is not None and not pd.isna(use_var_pq):
        if bool(use_var_pq):
            logger.warning(
                "EcosimScenario.UseVarPQ is set, but EwE 6.7.144 loads it as "
                "False (cEwEDatabase.ReadSafe bug), so the variable P/Q is off "
                "here too; set params.UseVarPQ = True to use it"
            )
        overrides["use_var_pq"] = False
    lower = settings.get("ForagingTimeLowerLimit")
    if lower is not None and not pd.isna(lower) and float(lower) >= 0:
        overrides["foraging_time_lower_limit"] = float(lower)
    # EwE6 nutrient limitation: the free share of the nutrient at the base
    # (clamped to at least 0.1 where it is used, InitialState vb 3255)
    nut_prop = _ewe_number(settings.get("NutBaseFreeProp"))
    if nut_prop is not None and 0 <= nut_prop < 1:
        overrides["nut_base_free_prop"] = nut_prop

    # Vulnerabilities (EcosimScenarioForcingMatrix) use the Ecosim GroupID.
    fm_df = scenario_meta.get("forcing_matrix_df")
    if fm_df is not None and len(fm_df) > 0:
        vv_overrides: Dict[Tuple[int, int], float] = {}
        for _, row in fm_df.iterrows():
            prey_idx = esim_to_idx.get(_int_or_none(row.get("PreyID")))
            pred_idx = esim_to_idx.get(_int_or_none(row.get("PredID")))
            if prey_idx is None or pred_idx is None:
                logger.warning(
                    "Vulnerability for Ecosim groups prey %s -> pred %s matches no "
                    "model groups; skipped",
                    row.get("PreyID"),
                    row.get("PredID"),
                )
                continue
            vv_overrides[(prey_idx, pred_idx)] = float(row.get("vulnerability", 2.0))
        if vv_overrides:
            overrides["vv_overrides"] = vv_overrides

    return overrides if overrides else None


def _ewe_number(value: Any) -> Optional[float]:
    """A numeric table cell, or None when missing, NaN or EwE's -9999 marker."""
    try:
        if value is None or pd.isna(value):
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number <= -9998.0 else number


def _int_or_none(value: Any) -> Optional[int]:
    """Integer value of a table cell, or None for missing/NaN."""
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _ecopath_group_vbk(groups_df: pd.DataFrame) -> dict:
    """Map ``EcopathGroup.GroupID`` to the group's ``vbK`` (None when missing)."""
    id_col = next(
        (
            c
            for c in ["GroupID", "ID", "Sequence", "GroupSeq"]
            if c in groups_df.columns
        ),
        None,
    )
    if id_col is None or "vbK" not in groups_df.columns:
        return {}
    out = {}
    for gid, value in zip(groups_df[id_col].tolist(), groups_df["vbK"].tolist()):
        gid = _int_or_none(gid)
        if gid is None:
            continue
        value = pd.to_numeric(value, errors="coerce")
        out[gid] = None if pd.isna(value) else float(value)
    return out


def _ewe_group_vbk(params: "RpathParams", egid_to_idx: dict, group_vbk: dict) -> dict:
    """Per-group K the way EwE6 Ecosim uses it (0-based model index -> K).

    EwE6 keeps the stored ``vbK`` except for consumers whose value is unset
    (<= 0, or exactly 0.3, the placeholder the database writes) and that are
    not life stages of a multi-stanza group; for those it uses
    ``K* = PB / 3 * (0.6 / GE - 1)`` (cEcoSimModel.SetDefaultParameters).
    A K that comes out non-positive leaves the gross efficiency fixed.
    """
    model = params.model
    try:
        pb = pd.to_numeric(model["PB"], errors="coerce").tolist()
        qb = pd.to_numeric(model["QB"], errors="coerce").tolist()
        types = (
            pd.to_numeric(model["Type"], errors="coerce").fillna(0).astype(int).tolist()
        )
    except (KeyError, AttributeError):
        return {}
    stanza_groups = set()
    stindiv = getattr(getattr(params, "stanzas", None), "stindiv", None)
    if stindiv is not None and "Group" in getattr(stindiv, "columns", []):
        stanza_groups = {str(g).strip() for g in stindiv["Group"].tolist()}
    names = [str(g).strip() for g in model["Group"].tolist()]
    out = {}
    for egid, idx in egid_to_idx.items():
        if idx >= len(names):
            continue
        value = group_vbk.get(egid)
        is_consumer = types[idx] == 0
        unset = value is None or value <= 0 or np.isclose(value, 0.3)
        if unset and is_consumer and names[idx] not in stanza_groups:
            pb_i, qb_i = pb[idx], qb[idx]
            if pb_i is not None and qb_i and pb_i > 0 and qb_i > 0:
                ge = pb_i / qb_i
                value = pb_i / 3.0 * (0.6 / ge - 1.0) if ge > 0 else 0.0
            else:
                value = 0.0
        if value is None or not np.isfinite(value):
            continue
        out[idx] = float(max(value, 0.0))
    return out


def _ecopath_group_id_to_name(groups_df: pd.DataFrame, group_names: list) -> dict:
    """Map ``EcopathGroup.GroupID`` to the model group name (model order)."""
    id_col = next(
        (
            c
            for c in ["GroupID", "ID", "Sequence", "GroupSeq"]
            if c in groups_df.columns
        ),
        None,
    )
    if id_col is None or len(groups_df) != len(group_names):
        return {}
    out = {}
    for gid, name in zip(groups_df[id_col].tolist(), group_names):
        gid = _int_or_none(gid)
        if gid is not None:
            out[gid] = str(name)
    return out


def _stanza_group_vbk(
    stanza_row: pd.Series,
    life_stages: pd.DataFrame,
    groups_df: pd.DataFrame,
    stanza_name: str,
) -> Optional[float]:
    """VBGF K of a stanza group the way EwE6 derives its age structure.

    EwE6 uses ``EcopathGroup.vbK`` of the leading life stage's group
    (``cEcoSimModel.InitStanza``; the Ecopath-side ``cCore.CalculateStanza``
    takes the first stage's group). ``StanzaLifeStage.vbK`` carries the 0.3
    placeholder EwE writes for every stage and is only a fallback.
    """
    stage_vbk = None
    if "vbK" in life_stages.columns and len(life_stages) > 0:
        stage_vbk = life_stages["vbK"].iloc[0]

    id_col = next(
        (
            c
            for c in ["GroupID", "ID", "Sequence", "GroupSeq"]
            if c in groups_df.columns
        ),
        None,
    )
    if id_col is None or "vbK" not in groups_df.columns or len(life_stages) == 0:
        return stage_vbk

    def _group_vbk(group_id) -> Optional[float]:
        gid = _int_or_none(group_id)
        if gid is None:
            return None
        match = groups_df.loc[groups_df[id_col] == gid, "vbK"]
        if len(match) == 0:
            return None
        value = pd.to_numeric(match.iloc[0], errors="coerce")
        return float(value) if pd.notna(value) and float(value) > 0 else None

    stages = life_stages
    if "Sequence" in stages.columns:
        stages = stages.sort_values("Sequence")
    leading_seq = _int_or_none(stanza_row.get("LeadingLifeStage"))
    leading = stages
    if leading_seq is not None and "Sequence" in stages.columns:
        chosen = stages[stages["Sequence"] == leading_seq]
        if len(chosen) > 0:
            leading = chosen
    lead_vbk = _group_vbk(leading["GroupID"].iloc[-1])
    first_vbk = _group_vbk(stages["GroupID"].iloc[0])
    if lead_vbk is None:
        return first_vbk if first_vbk is not None else stage_vbk
    if first_vbk is not None and not np.isclose(first_vbk, lead_vbk):
        logger.warning(
            "Stanza %s: vbK of the first life stage's group (%s) differs from the "
            "leading stage's (%s); using the leading stage's as EwE6 Ecosim does",
            stanza_name,
            first_vbk,
            lead_vbk,
        )
    return lead_vbk


def _apply_effort_shapes(
    filepath: str,
    selected: Dict[str, Any],
    rsim: "RsimScenario",
) -> None:
    """Load each fleet's effort shape and write it into ``ForcedEffort``.

    A fleet's row of EcosimScenarioFleet names its shape (FishRateShapeID)
    and EcosimShapeFishRate.zScale holds the shape's monthly values
    (cDBDataSource.LoadEcosimFleets, LoadFishingRateShape). The fleet is
    found by its name, which EcopathFleet gives for an EcopathFleetID, so
    the order of the fleet table does not matter.

    A shape that cannot be read is reported: its fleet fishes at constant
    effort, which is another scenario than the database's.
    """
    scenario_fleet_df = _try_read_table_variants(filepath, ["EcosimScenarioFleet"])
    fish_rate_shapes_df = _try_read_table_variants(filepath, ["EcosimShapeFishRate"])
    if scenario_fleet_df is None or fish_rate_shapes_df is None:
        return
    needed = {"FishRateShapeID", "EcopathFleetID"}
    if not needed <= set(scenario_fleet_df.columns) or not {
        "ShapeID",
        "zScale",
    } <= set(fish_rate_shapes_df.columns):
        return

    sid = selected.get("id")
    if sid is not None and "ScenarioID" in scenario_fleet_df.columns:
        fleet_rows = scenario_fleet_df[scenario_fleet_df["ScenarioID"] == sid]
    else:
        fleet_rows = scenario_fleet_df

    names = [str(name).strip() for name in rsim.params.spname]
    first_fleet = int(rsim.params.NUM_LIVING) + int(rsim.params.NUM_DEAD) + 1
    gear_of = {name: i + 1 for i, name in enumerate(names[first_fleet:])}
    fleet_names = _fleet_names_by_id(filepath)
    n_months = rsim.fishing.ForcedEffort.shape[0]

    for _, frow in fleet_rows.iterrows():
        shape_id = pd.to_numeric(frow.get("FishRateShapeID"), errors="coerce")
        fleet_id = pd.to_numeric(frow.get("EcopathFleetID"), errors="coerce")
        if pd.isna(shape_id) or int(shape_id) <= 0 or pd.isna(fleet_id):
            continue  # no shape of its own: constant effort
        fleet = fleet_names.get(int(fleet_id), f"fleet {int(fleet_id)}")
        shape_row = fish_rate_shapes_df[
            pd.to_numeric(fish_rate_shapes_df["ShapeID"], errors="coerce")
            == int(shape_id)
        ]
        problem = None
        vals: List[float] = []
        if fleet not in gear_of:
            problem = "the model has no such fleet"
        elif len(shape_row) == 0:
            problem = "EcosimShapeFishRate has no such shape"
        else:
            zscale = shape_row.iloc[0]["zScale"]
            try:
                vals = (
                    [] if pd.isna(zscale) else [float(v) for v in str(zscale).split()]
                )
            except ValueError:
                problem = "its zScale is not a series of numbers"
            else:
                if not vals:
                    problem = "its zScale is empty"
        if problem:
            logger.warning(
                "The fishing effort shape %d of %s is not applied (%s): "
                "the fleet fishes at constant effort",
                int(shape_id),
                fleet,
                problem,
            )
            continue

        # Truncate, or hold the last value, to the scenario's months
        effort_arr = np.array(vals[:n_months], dtype=float)
        if len(effort_arr) < n_months:
            effort_arr = np.pad(
                effort_arr, (0, n_months - len(effort_arr)), mode="edge"
            )
        rsim.fishing.ForcedEffort[:, gear_of[fleet]] = effort_arr
        logger.info(
            "Applied effort shape %d to %s (%d months)", int(shape_id), fleet, n_months
        )


def _fleet_names_by_id(filepath: str) -> Dict[int, str]:
    """EcopathFleet's names by FleetID, as the catches are told apart."""
    fleet_df = _try_read_table_variants(filepath, ["EcopathFleet", "Fleet"])
    if fleet_df is None:
        return {}
    name_col = next(
        (c for c in ["FleetName", "Name", "Fleet"] if c in fleet_df.columns), None
    )
    id_col = next(
        (c for c in ["FleetID", "ID", "Sequence"] if c in fleet_df.columns), None
    )
    if name_col is None or id_col is None:
        return {}
    ids = pd.to_numeric(fleet_df[id_col], errors="coerce")
    return {
        int(i): str(name).strip()
        for i, name in zip(ids, fleet_df[name_col])
        if pd.notna(i)
    }


def _link_array(forcing: "RsimForcing", name: str) -> np.ndarray:
    """A (months, prey, predator) link-forcing array, created as ones if absent."""
    arr = getattr(forcing, name, None)
    if arr is None:
        n_months, n = forcing.ForcedSearch.shape
        arr = np.ones((n_months, n, n))
        setattr(forcing, name, arr)
    return arr


def _apply_forcing_shapes(
    filepath: str,
    selected: Dict[str, Any],
    rsim: "RsimScenario",
    params: "RpathParams",
) -> None:
    """Apply the scenario's forcing shapes the way EwE6 does.

    EwE6 records which shape acts on which link, and how, in
    ``EcosimScenarioPredPreyShape(ScenarioID, PredID, PreyID, ShapeID,
    FunctionType)``; ``FunctionType`` is ``eForcingFunctionApplication``
    (1 search rate, 2 vulnerability, 3 arena area, 4 vulnerability and area,
    6 production rate, 7 import, 8 other mortality). Its database layer reads
    a search-rate shape on a producer as production rate and on a detritus
    group as import (cDBDataSource.vb).

    Production forcing scales the producer's production only, so it goes to
    ``ForcedSearch`` (the producer's search rate on its production link, as
    Rpath's force_bysearch) and never to ``ForcedPrey``, which scales a prey's
    availability to its predators. Other-mortality shapes go to ``ForcedMort``.
    Under the EwE rule a vulnerability or search-rate shape on a pred-prey link
    acts on that link only, as EwE's ApplyAVmodifiers does: it goes to
    ``ForcedVulLink`` / ``ForcedSearchLink`` (months, prey, predator). Under the
    'rpath' rule they go to the group-level ``ForcedPrey`` (per prey) and
    ``ForcedSearch`` (per predator). Several shapes on one link multiply.
    """
    try:
        ppshape_df = _try_read_table_variants(filepath, ["EcosimScenarioPredPreyShape"])
        if ppshape_df is None or len(ppshape_df) == 0:
            return
        sid = selected.get("id")
        if sid is not None and "ScenarioID" in ppshape_df.columns:
            ppshape_df = ppshape_df[ppshape_df["ScenarioID"] == sid]
        if len(ppshape_df) == 0:
            return

        shape_time_df = _try_read_table_variants(filepath, ["EcosimShapeTime"])
        sg_df = selected.get("scenario_group_df")
        id_to_name = selected.get("group_id_to_name") or {}
        if shape_time_df is None or sg_df is None or not id_to_name:
            logger.warning(
                "Forcing shapes of Ecosim scenario %s skipped: shape or group "
                "tables are missing",
                sid,
            )
            return

        spname = [str(n).strip() for n in rsim.params.spname]
        esim_to_idx = _esim_group_index(selected, spname)

        shapes: Dict[int, np.ndarray] = {}
        for _, srow in shape_time_df.iterrows():
            vals = [float(v) for v in str(srow.get("zScale", "")).split() if v.strip()]
            shape_id = _int_or_none(srow.get("ShapeID"))
            if vals and shape_id is not None:
                shapes[shape_id] = np.asarray(vals, dtype=float)

        group_types = list(params.model["Type"])  # model order, 0-based
        forcing = rsim.forcing
        n_months = forcing.ForcedSearch.shape[0]
        mediation_ids = _mediation_shape_ids(filepath)
        # EwE rule: link shapes stay on their links (see _link_array)
        link_rule = bool(getattr(rsim.params, "PREY_FTIME_ARENA", False))
        for _, row in ppshape_df.iterrows():
            shape_id = _int_or_none(row.get("ShapeID"))
            pred = esim_to_idx.get(_int_or_none(row.get("PredID")))
            prey = esim_to_idx.get(_int_or_none(row.get("PreyID")))
            if pred is None or prey is None:
                logger.warning(
                    "Forcing shape %s on Ecosim groups prey %s -> pred %s matches "
                    "no model groups; skipped",
                    shape_id,
                    row.get("PreyID"),
                    row.get("PredID"),
                )
                continue
            if shape_id not in shapes:
                if shape_id in mediation_ids:
                    continue  # a mediation function (_apply_mediation)
                logger.warning(
                    "Shape %s on %s -> %s is neither a time-series forcing nor a "
                    "mediation shape; skipped",
                    shape_id,
                    spname[prey],
                    spname[pred],
                )
                continue
            arr = shapes[shape_id][:n_months]
            if len(arr) < n_months:
                arr = np.pad(arr, (0, n_months - len(arr)), mode="edge")

            appl = _int_or_none(row.get("FunctionType")) or 0
            pred_type = group_types[pred - 1] if 0 < pred <= len(group_types) else None
            if appl == _FF_SEARCH_RATE and pred_type == 1:
                appl = _FF_PRODUCTION_RATE
            elif appl == _FF_SEARCH_RATE and pred_type == 2:
                appl = _FF_IMPORT

            # EwE rule: a shape on a pred-prey link acts on that link only
            # (ApplyAVmodifiers per link), so it goes to the link arrays.
            on_link = link_rule and pred != prey

            if appl == _FF_PRODUCTION_RATE:
                forcing.ForcedSearch[:, pred] *= arr
            elif appl in (_FF_VULNERABILITY, _FF_VUL_AND_AREA):
                if on_link:
                    _link_array(forcing, "ForcedVulLink")[:, prey, pred] *= arr
                else:
                    forcing.ForcedPrey[:, prey] *= arr
                if appl == _FF_VUL_AND_AREA:
                    logger.warning(
                        "Shape %s on %s -> %s: the arena-area part of a "
                        "'vulnerability and area' application is not supported",
                        shape_id,
                        spname[prey],
                        spname[pred],
                    )
            elif appl == _FF_MORT_OTHER:
                forcing.ForcedMort[:, prey] *= arr
            elif appl == _FF_SEARCH_RATE and on_link:
                # A consumer's search rate on this link only (EwE rule)
                _link_array(forcing, "ForcedSearchLink")[:, prey, pred] *= arr
            elif appl == _FF_SEARCH_RATE:
                # 'rpath' rule: one search-rate channel per predator, so the
                # shape acts on all of the predator's links.
                forcing.ForcedSearch[:, pred] *= arr
                logger.info(
                    "Search-rate shape %s on %s -> %s applies to every prey of %s",
                    shape_id,
                    spname[prey],
                    spname[pred],
                    spname[pred],
                )
            else:
                logger.warning(
                    "Forcing application type %s (shape %s on %s -> %s) is not "
                    "supported; skipped",
                    appl,
                    shape_id,
                    spname[prey],
                    spname[pred],
                )
                continue
            logger.info(
                "Applied forcing shape %s to %s -> %s as application type %s",
                shape_id,
                spname[prey],
                spname[pred],
                appl,
            )

    except Exception as e:
        logger.debug("Failed to apply forcing shapes: %s", e)


# EwE6 eDataTypes targets of EcosimScenarioCapacityDrivers (CoreEnumerators.vb)
_ENV_SEARCH_RESPONSE = 115  # EcosimEnviroResponseFunctionManager
_ENV_MORTALITY_RESPONSE = 126  # EcosimMortalityResponseFunctionManager


def _enviro_response(points: np.ndarray, x_min: float, x_max: float, x: float) -> float:
    """A response curve read at ``x`` as EwE6 reads it
    (cMediationDataStructures.getEnviroResponse): the first point at or below
    ``x_min``, the last at or above ``x_max``, otherwise point
    ``1 + trunc((x - x_min) * N / (x_max - x_min + 1e-5))`` (1-based), with no
    interpolation. EwE's missing value (-9999) gives 1."""
    if x == -9999.0:
        return 1.0
    if x <= x_min:
        return float(points[0])
    if x >= x_max:
        return float(points[-1])
    n = len(points)
    ip = 1 + int(np.trunc((x - x_min) * n / (x_max - x_min + 1e-5)))
    return float(points[min(ip, n) - 1])


def _apply_capacity_drivers(
    filepath: str,
    selected: Dict[str, Any],
    rsim: "RsimScenario",
    params: "RpathParams",
) -> None:
    """Apply the scenario's environmental response functions as EwE6 does.

    ``EcosimScenarioCapacityDrivers(ScenarioID, GroupID, DriverID,
    ResponseID, Target)`` ties a group to a driver time series (an
    ``EcosimShapeTime`` shape) through a response curve (an
    ``EcosimShapeMediation`` shape, N points over [XAxisMin, XAxisMax];
    cDBDataSource.LoadEcosimCapacityDrivers). Each month EwE reads the curve
    at the driver's value (:func:`_enviro_response`).

    - Target 115 (the default): the response multiplies the group's search
      rate on all its prey, or a producer's production (ApplyAVmodifiers ->
      ApplyEnvironmentalResponse, cEcoSimModel.vb 4931, 2895, 3033); several
      drivers multiply. EwE's arena uses a predator's abundance only as
      search rate x abundance, so this is PyPath's group-level
      ``ForcedSearch`` (for a producer, its production forcing).
    - Target 126: the responses are proportions of mortality, summed over
      drivers and capped at 0.9999, and other mortality becomes
      mo - 12 ln(1 - p) (ApplyMortalityResponse, vb 5016-5050): a
      ``ForcedMort`` multiplier, for groups with mo > 0.

    EwE also scales a detritus group's import by a search-rate response
    (vb 3118); PyPath has no import forcing, so that is reported and
    skipped.
    """
    try:
        cap_df = _try_read_table_variants(filepath, ["EcosimScenarioCapacityDrivers"])
        if cap_df is None or len(cap_df) == 0:
            return
        sid = selected.get("id")
        if sid is not None and "ScenarioID" in cap_df.columns:
            cap_df = cap_df[cap_df["ScenarioID"] == sid]
        if len(cap_df) == 0:
            return

        shape_time_df = _try_read_table_variants(filepath, ["EcosimShapeTime"])
        med_df = _try_read_table_variants(filepath, ["EcosimShapeMediation"])
        sg_df = selected.get("scenario_group_df")
        id_to_name = selected.get("group_id_to_name") or {}
        if shape_time_df is None or med_df is None or sg_df is None or not id_to_name:
            logger.warning(
                "Environmental response functions of Ecosim scenario %s "
                "skipped: shape or group tables are missing",
                sid,
            )
            return

        spname = [str(n).strip() for n in rsim.params.spname]
        esim_to_idx: Dict[int, int] = {}
        for _, row in sg_df.iterrows():
            esim_gid = _int_or_none(row.get("GroupID"))
            name = id_to_name.get(_int_or_none(row.get("EcopathGroupID")))
            if esim_gid is None or name is None or str(name).strip() not in spname:
                continue
            esim_to_idx[esim_gid] = spname.index(str(name).strip())

        def _values(row) -> np.ndarray:
            """A shape's zScale as numbers: empty when missing, NaN for a
            token that is not a number (the row check then skips it)."""
            raw = row.get("zScale")
            if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
                return np.empty(0)
            out = []
            for token in str(raw).split():
                try:
                    out.append(float(token))
                except ValueError:
                    out.append(np.nan)
            return np.asarray(out, dtype=float)

        drivers = {
            _int_or_none(r.get("ShapeID")): _values(r)
            for _, r in shape_time_df.iterrows()
        }
        responses = {
            _int_or_none(r.get("ShapeID")): (
                _values(r),
                float(r.get("XAxisMin", 0.0)),
                float(r.get("XAxisMax", 1.0)),
            )
            for _, r in med_df.iterrows()
        }

        forcing = rsim.forcing
        n_months = forcing.ForcedSearch.shape[0]
        group_types = list(params.model["Type"])  # model order, 0-based
        mort_prop: Dict[int, np.ndarray] = {}
        for _, row in cap_df.iterrows():
            grp = esim_to_idx.get(_int_or_none(row.get("GroupID")))
            driver = drivers.get(_int_or_none(row.get("DriverID")))
            response = responses.get(_int_or_none(row.get("ResponseID")))
            if grp is None or driver is None or response is None:
                logger.warning(
                    "Environmental response (group %s, driver %s, response %s) "
                    "of Ecosim scenario %s matches no group or shape; skipped",
                    row.get("GroupID"),
                    row.get("DriverID"),
                    row.get("ResponseID"),
                    sid,
                )
                continue
            points, x_min, x_max = response
            usable = (
                len(driver) > 0
                and len(points) > 0
                and np.isfinite(driver).all()
                and np.isfinite(points).all()
                and np.isfinite([x_min, x_max]).all()
            )
            if not usable:
                # One broken shape must not poison or stop the other rows.
                logger.warning(
                    "Environmental response on %s skipped: driver %s or response "
                    "%s holds no usable numbers",
                    spname[grp],
                    row.get("DriverID"),
                    row.get("ResponseID"),
                )
                continue
            x = driver[:n_months]
            if len(x) < n_months:  # as the forcing shapes: the last value holds
                x = np.pad(x, (0, n_months - len(x)), mode="edge")
            r = np.array([_enviro_response(points, x_min, x_max, v) for v in x])
            target = _int_or_none(row.get("Target")) or _ENV_SEARCH_RESPONSE
            gtype = group_types[grp - 1] if 0 < grp <= len(group_types) else None
            if target == _ENV_MORTALITY_RESPONSE:
                mort_prop[grp] = mort_prop.get(grp, 0.0) + r
            elif target != _ENV_SEARCH_RESPONSE:
                logger.warning(
                    "Environmental response target %s on %s is not known; skipped",
                    target,
                    spname[grp],
                )
            elif gtype == 2:
                logger.warning(
                    "Environmental response on detritus group %s (it scales the "
                    "detritus import in EwE) is not modelled; skipped",
                    spname[grp],
                )
            else:
                forcing.ForcedSearch[:, grp] *= r
                logger.info(
                    "Applied environmental response %s (driver %s) to %s",
                    row.get("ResponseID"),
                    row.get("DriverID"),
                    spname[grp],
                )

        mzero = np.asarray(rsim.params.MzeroMort, dtype=float)
        for grp, p in mort_prop.items():
            mo = float(mzero[grp])
            if mo <= 0:
                continue  # EwE: a multiplier on mo = 0 has no effect
            p = np.minimum(p, 0.9999)
            forcing.ForcedMort[:, grp] *= (mo - 12.0 * np.log(1.0 - p)) / mo
            logger.info("Applied environmental mortality response to %s", spname[grp])

    except Exception as e:
        logger.warning("Failed to apply environmental response functions: %s", e)


def _shape_series(values: np.ndarray, n_months: int, seasonal: bool) -> np.ndarray:
    """A forcing shape over ``n_months`` as EwE6 extends it
    (cEcosimDatastructures, vb 1239-1260): beyond its points a seasonal shape
    repeats its first 12 months, any other holds its last value."""
    out = np.empty(n_months)
    k = min(len(values), n_months)
    out[:k] = values[:k]
    for i in range(k, n_months):
        out[i] = values[i % 12] if seasonal and len(values) >= 12 else values[-1]
    return out


def _apply_nutrient_forcing(
    filepath: str, selected: dict, rsim: "RsimScenario"
) -> None:
    """EcosimScenario.NutForcingShapeID: the shape that multiplies EwE6's
    total nutrient each month (NutFree = NutTot x shape - sum(B), Derivt vb
    2869), from EcosimShapeTime, extended as EwE extends shapes."""
    shape_id = _int_or_none(
        (selected.get("ecosim_settings") or {}).get("NutForcingShapeID")
    )
    if shape_id is None or shape_id <= 0:
        return
    shape_df = _try_read_table_variants(filepath, ["EcosimShapeTime"])
    rows = (
        shape_df[shape_df["ShapeID"] == shape_id]
        if shape_df is not None and "ShapeID" in shape_df.columns
        else None
    )
    if rows is None or len(rows) == 0:
        logger.warning(
            "Nutrient forcing shape %s is not a time shape; nutrient forcing skipped",
            shape_id,
        )
        return
    raw = rows.iloc[0].get("zScale")
    values = np.array(
        [float(v) for v in str(raw).split()] if pd.notna(raw) else [], dtype=float
    )
    if len(values) == 0:
        return
    meta = _try_read_table_variants(filepath, ["EcosimShape"])
    seasonal = False
    if meta is not None and "ShapeID" in meta.columns:
        m = meta[meta["ShapeID"] == shape_id]
        if len(m):
            seasonal = bool(_int_or_none(m.iloc[0].get("IsSeasonal")) or 0)
    n_months = rsim.forcing.ForcedBio.shape[0]
    rsim.forcing.NutForcing = _shape_series(values, n_months, seasonal)


def _apply_stanza_shapes(filepath: str, rsim: "RsimScenario", params) -> None:
    """Attach the stanza groups' egg-production and hatch-code shapes.

    ``EcosimStanzaShape(StanzaID, EggprodShapeID, HatchCodeShapeID)``
    (cDBDataSource, LoadStanzaShapes) links a stanza group to forcing shapes
    (``EcosimShapeEggProd`` or ``EcosimShapeTime``; ``EcosimShape.IsSeasonal``
    marks a seasonal one). The egg-production shape goes to ``ForcedRecs`` at
    the stanza group's last stage (where split_update reads it); a seasonal one
    also sets RscaleSplit = 12 / (sum of its first 12 months) (SplitInitialize,
    vb 3487-3498). The hatch-code shape goes to ``rsim.stanzas.hatch_forcing``.
    Under the EwE rule split_update then recruits RscaleSplit x egg x RzeroS x
    hatch, with (Eggs / BaseEggs)^RecPower only without a hatch-code shape.
    """
    try:
        st = rsim.stanzas
        link_df = _try_read_table_variants(filepath, ["EcosimStanzaShape"])
        if link_df is None or len(link_df) == 0 or st is None or int(st.n_split) < 1:
            return
        stindiv = getattr(getattr(params, "stanzas", None), "stindiv", None)
        if not isinstance(stindiv, pd.DataFrame) or len(stindiv) == 0:
            logger.warning("Stanza shapes skipped: no stanza tables to match them")
            return

        spname = [str(n).strip() for n in rsim.params.spname]
        isp_of: Dict[int, int] = {}
        for sid, rows in stindiv.groupby("StGroupNum"):
            last = str(rows.sort_values("StanzaNum")["Group"].iloc[-1]).strip()
            if last not in spname:
                continue
            g = spname.index(last)
            for isp in range(1, int(st.n_split) + 1):
                if int(st.ecopath_code[isp, int(st.n_stanzas[isp])]) == g:
                    isp_of[int(sid)] = isp

        values: Dict[int, np.ndarray] = {}
        for table in ("EcosimShapeEggProd", "EcosimShapeTime"):
            df = _try_read_table_variants(filepath, [table])
            if df is None:
                continue
            for _, r in df.iterrows():
                sid = _int_or_none(r.get("ShapeID"))
                raw = r.get("zScale")
                if (
                    sid is None
                    or raw is None
                    or (not isinstance(raw, str) and pd.isna(raw))
                ):
                    continue
                try:
                    vals = np.asarray([float(v) for v in str(raw).split()], float)
                except ValueError:
                    continue
                if len(vals) and np.isfinite(vals).all():
                    values.setdefault(sid, vals)
        seasonal: Dict[int, bool] = {}
        shape_df = _try_read_table_variants(filepath, ["EcosimShape"])
        if shape_df is not None and "IsSeasonal" in shape_df.columns:
            for _, r in shape_df.iterrows():
                sid = _int_or_none(r.get("ShapeID"))
                if sid is not None:
                    seasonal[sid] = bool(_int_or_none(r.get("IsSeasonal")) or 0)

        n_months = rsim.forcing.ForcedRecs.shape[0]
        for _, row in link_df.iterrows():
            stanza_id = _int_or_none(row.get("StanzaID"))
            isp = isp_of.get(stanza_id)
            if isp is None:
                logger.warning(
                    "Stanza shape row for stanza %s matches no stanza group; skipped",
                    stanza_id,
                )
                continue
            last_group = int(st.ecopath_code[isp, int(st.n_stanzas[isp])])
            for column in ("EggprodShapeID", "HatchCodeShapeID"):
                shape_id = _int_or_none(row.get(column))
                if shape_id is None or shape_id <= 0:
                    continue
                if shape_id not in values:
                    logger.warning(
                        "Stanza %s: %s %s is not a usable forcing shape; skipped",
                        stanza_id,
                        column,
                        shape_id,
                    )
                    continue
                is_seasonal = seasonal.get(shape_id, False)
                series = _shape_series(values[shape_id], n_months, is_seasonal)
                if column == "EggprodShapeID":
                    rsim.forcing.ForcedRecs[:, last_group] *= series
                    if is_seasonal and series[:12].sum() > 0:
                        st.r_scale_split[isp] = 12.0 / float(series[:12].sum())
                else:
                    if st.hatch_forcing is None:
                        st.hatch_forcing = np.full(
                            (n_months, int(st.n_split) + 1), np.nan
                        )
                    st.hatch_forcing[:, isp] = series
                logger.info(
                    "Applied %s %s to stanza group %s",
                    column,
                    shape_id,
                    spname[last_group],
                )
    except Exception as e:
        logger.warning("Failed to apply stanza egg-production/hatch shapes: %s", e)


# EwE6 eDataTypes.Mediation: EcosimShape.ShapeType of a pred/prey mediation shape
_SHAPE_MEDIATION = 10


def _mediation_shape_ids(filepath: str) -> set:
    """ShapeIDs of the pred/prey mediation shapes (EcosimShape.ShapeType 10)."""
    shape_df = _try_read_table_variants(filepath, ["EcosimShape"])
    if shape_df is None or "ShapeType" not in shape_df.columns:
        return set()
    ids = shape_df.loc[shape_df["ShapeType"] == _SHAPE_MEDIATION, "ShapeID"]
    return {int(i) for i in ids if _int_or_none(i) is not None}


def _apply_mediation(
    filepath: str,
    selected: Dict[str, Any],
    rsim: "RsimScenario",
    params: "RpathParams",
) -> None:
    """EwE6 pred/prey mediation functions of the scenario (deviation D3).

    A link's row in ``EcosimScenarioPredPreyShape`` whose ShapeID is a
    mediation shape (EcosimShape.ShapeType 10) makes that shape a function of
    the link (cDBDataSource.LoadPredPreyInteractions). The shape's 1200 points
    and base point come from ``EcosimShapeMediation`` (zScale, IMedBase;
    missing points are 1), its mediators and their weights from the
    scenario's ``EcosimScenarioShapeMedWeightsGroup`` and
    ``EcosimScenarioShapeMedWeightsFleet`` rows (LoadMediationWeights; a
    fleet row's FleetID is the Ecopath fleet, mapped to its gear by name).
    Ecosim then scales the link's search rate or vulnerability by the shape's
    value at the current biomass and fleet effort
    (:class:`pypath.core.mediation.EweMediation`).

    Applied under the EwE rule, to search-rate and vulnerability functions;
    other applications (arena area, production, import, other mortality) are
    reported and skipped.
    """
    from pypath.core.mediation import N_MED_POINTS, EweMediation

    try:
        mediation_ids = _mediation_shape_ids(filepath)
        if not mediation_ids:
            return
        pp = _try_read_table_variants(filepath, ["EcosimScenarioPredPreyShape"])
        if pp is None or len(pp) == 0:
            return
        sid = selected.get("id")
        if sid is not None and "ScenarioID" in pp.columns:
            pp = pp[pp["ScenarioID"] == sid]
        pp = pp[pp["ShapeID"].apply(_int_or_none).isin(mediation_ids)]
        if len(pp) == 0:
            return
        if not getattr(rsim.params, "PREY_FTIME_ARENA", False):
            logger.warning(
                "Ecosim scenario %s: %d mediation functions need the EwE rule "
                "(fast_group_rule='ewe'); skipped",
                sid,
                len(pp),
            )
            return

        spname = [str(n).strip() for n in rsim.params.spname]
        esim_to_idx = _esim_group_index(selected, spname)
        group_types = list(params.model["Type"])
        order = sorted({int(v) for v in pp["ShapeID"]})
        index = {shape_id: k for k, shape_id in enumerate(order)}
        points = np.ones((len(order), N_MED_POINTS), dtype=np.float32)
        imedbase = np.full(len(order), N_MED_POINTS // 3, dtype=int)
        med_df = _try_read_table_variants(filepath, ["EcosimShapeMediation"])
        for _, row in (med_df if med_df is not None else pd.DataFrame()).iterrows():
            k = index.get(_int_or_none(row.get("ShapeID")))
            if k is None:
                continue
            try:
                vals = [
                    float(v) for v in str(row.get("zScale", "")).split() if v.strip()
                ]
            except ValueError:
                logger.warning(
                    "Mediation shape %s has an unreadable zScale; its points stay at 1",
                    row.get("ShapeID"),
                )
                continue
            vals = vals[:N_MED_POINTS]
            points[k, : len(vals)] = vals
            base = _int_or_none(row.get("IMedBase"))
            if base is not None:
                imedbase[k] = base

        weights = np.zeros((len(order), len(spname)))
        wg = _try_read_table_variants(
            filepath,
            [
                "EcosimScenarioShapeMedWeightsGroup",
                "EcosimScenarioshapeMedWeightsGroup",
            ],
        )
        if wg is not None and sid is not None and "ScenarioID" in wg.columns:
            wg = wg[wg["ScenarioID"] == sid]
        for _, row in (wg if wg is not None else pd.DataFrame()).iterrows():
            k = index.get(_int_or_none(row.get("ShapeID")))
            j = esim_to_idx.get(_int_or_none(row.get("GroupID")))
            w = row.get("MedWeights")
            if k is not None and j is not None and pd.notna(w):
                weights[k, j] = float(w)

        fleet_weights = None
        wf = _try_read_table_variants(
            filepath,
            [
                "EcosimScenarioShapeMedWeightsFleet",
                "EcosimScenarioshapeMedWeightsFleet",
            ],
        )
        if wf is not None and sid is not None and "ScenarioID" in wf.columns:
            wf = wf[wf["ScenarioID"] == sid]
        if wf is not None and len(wf) > 0:
            gear_of = _ecopath_fleet_gear_index(filepath, rsim.params)
            fleet_weights = np.zeros(
                (len(order), int(getattr(rsim.params, "NUM_GEARS", 0) or 0) + 1)
            )
            for _, row in wf.iterrows():
                k = index.get(_int_or_none(row.get("ShapeID")))
                fid = _int_or_none(row.get("FleetID"))
                w = row.get("MedWeights")
                if k is None or pd.isna(w):
                    continue
                if fid not in gear_of:
                    # no such Ecopath fleet: EwE drops the weight too
                    logger.debug(
                        "Mediation shape %s: FleetID %s is no fleet", order[k], fid
                    )
                    continue
                g, name = gear_of[fid]
                if g is None:
                    if float(w) > 0:
                        logger.warning(
                            "Mediation shape %s: fleet %s is not among the model's "
                            "gears; its weight %s is dropped",
                            order[k],
                            name,
                            w,
                        )
                    continue
                fleet_weights[k, g] = float(w)

        links = []
        for _, row in pp.iterrows():
            shape_id = int(row["ShapeID"])
            pred = esim_to_idx.get(_int_or_none(row.get("PredID")))
            prey = esim_to_idx.get(_int_or_none(row.get("PreyID")))
            if pred is None or prey is None:
                continue
            appl = _int_or_none(row.get("FunctionType")) or 0
            pred_type = group_types[pred - 1] if 0 < pred <= len(group_types) else None
            if appl == _FF_SEARCH_RATE and pred_type == 1:
                appl = _FF_PRODUCTION_RATE
            elif appl == _FF_SEARCH_RATE and pred_type == 2:
                appl = _FF_IMPORT
            if appl not in (_FF_SEARCH_RATE, _FF_VULNERABILITY):
                logger.warning(
                    "Mediation shape %s on %s -> %s as application type %s is not "
                    "supported; skipped",
                    shape_id,
                    spname[prey],
                    spname[pred],
                    appl,
                )
                continue
            links.append((prey, pred, index[shape_id], appl))
        if not links:
            return

        med = EweMediation(
            points=points,
            imedbase=imedbase,
            weights=weights,
            links=links,
            fleet_weights=fleet_weights,
        )
        med.setup(np.asarray(rsim.params.B_BaseRef, dtype=float))
        for k in sorted({link[2] for link in links}):
            if not med.used[k]:
                logger.info(
                    "Mediation shape %s has no mediator, base or base point value; "
                    "EwE leaves its value at 1",
                    order[k],
                )
        rsim.params.EweMediation = med
        logger.info(
            "Applied %d mediation functions of %d shapes", len(links), len(order)
        )
    except Exception as e:
        logger.warning("Failed to apply mediation functions: %s", e)


def _ecopath_fleet_gear_index(
    filepath: str, rsim_params: Any
) -> Dict[int, Tuple[Optional[int], str]]:
    """EcopathFleet.FleetID -> (gear index, fleet name). The gear index is the
    column of ForcedEffort, found by the fleet's name among the model's gears
    (the last NUM_GEARS of spname), or None when the model has no such gear.
    A FleetID that is no Ecopath fleet is absent: EwE drops its weight
    (LoadMediationWeights)."""
    n_gears = int(getattr(rsim_params, "NUM_GEARS", 0) or 0)
    gear_names: Dict[str, int] = {}
    if n_gears > 0:
        spname = [str(n).strip() for n in rsim_params.spname]
        first_gear = int(rsim_params.NUM_GROUPS) - n_gears + 1  # gear 1 in spname
        gear_names = {
            name: i - first_gear + 1
            for i, name in enumerate(spname)
            if first_gear <= i < first_gear + n_gears
        }
    fleets = _try_read_table_variants(filepath, ["EcopathFleet"])
    name_col = None
    if fleets is not None and "FleetID" in fleets.columns:
        name_col = next(
            (c for c in ["FleetName", "Name", "Fleet"] if c in fleets.columns), None
        )
    if name_col is None:
        logger.warning(
            "EcopathFleet is unreadable: fleet mediation weights are dropped"
        )
        return {}
    out: Dict[int, Tuple[Optional[int], str]] = {}
    for fid, name in zip(fleets["FleetID"], fleets[name_col]):
        if _int_or_none(fid) is not None:
            name = str(name).strip()
            out[_int_or_none(fid)] = (gear_names.get(name), name)
    return out


def _esim_group_index(selected: Dict[str, Any], spname: list) -> Dict[int, int]:
    """Ecosim GroupID -> rsim index, through the scenario's EcosimScenarioGroup."""
    sg_df = selected.get("scenario_group_df")
    id_to_name = selected.get("group_id_to_name") or {}
    out: Dict[int, int] = {}
    if sg_df is None:
        return out
    for _, row in sg_df.iterrows():
        esim_gid = _int_or_none(row.get("GroupID"))
        name = id_to_name.get(_int_or_none(row.get("EcopathGroupID")))
        if esim_gid is None or name is None or str(name).strip() not in spname:
            continue
        out[esim_gid] = spname.index(str(name).strip())
    return out


# EwE6 eForcingFunctionApplication (Sources/EwECore/Core/CoreEnumerators.vb)
_FF_SEARCH_RATE = 1
_FF_VULNERABILITY = 2
_FF_ARENA_AREA = 3
_FF_VUL_AND_AREA = 4
_FF_PRODUCTION_RATE = 6
_FF_IMPORT = 7
_FF_MORT_OTHER = 8


def ecosim_scenario_from_ewemdb(
    filepath: str,
    scenario: Optional[Union[int, str]] = 1,
    balance: bool = True,
    years: Optional[range] = None,
    timeseries_dataset: Optional[int] = None,
    fast_group_rule: Optional[str] = None,
) -> "RsimScenario":
    """Convenience: create a full RsimScenario from an EwE database scenario.

    Parameters
    ----------
    filepath : str
        Path to .ewemdb file
    scenario : int or str
        Scenario ID (int) or name (str) to select
    balance : bool
        Whether to run Ecopath balancing via :func:`pypath.core.ecopath.rpath`
        to create a balanced Rpath model. If False, the input params must
        already be balanced (not recommended).
    years : range, optional
        Years to simulate. If None, derived from scenario metadata.
    timeseries_dataset : int, optional
        ``DatasetID`` of the time-series dataset whose driver series force
        the run, as the dataset loaded in EwE6 Ecosim does.
    fast_group_rule : {'ewe', 'rpath'}, optional
        Passed to :func:`pypath.core.ecosim.rsim_scenario`. Default: by the
        model's origin (``compat``): ``'ewe'`` for EwE imports, ``'rpath'``
        otherwise, so ``'ewe'`` for a database read here.

    Returns
    -------
    RsimScenario
        Ready-to-run scenario object (can be passed to :func:`rsim_run`).

    Example
    -------
    >>> scen = ecosim_scenario_from_ewemdb('model.ewemdb', scenario=1)
    >>> first = scen.start_year  # the scenario's first year, from the database
    >>> out = rsim_run(scen, method='RK4', years=range(first, first + 10))
    """
    # Local imports to avoid circular dependencies at module import time
    from pypath.core.ecopath import rpath
    from pypath.core.ecosim import rsim_scenario

    params = read_ewemdb(filepath, include_ecosim=True)

    if getattr(params, "ecosim", None) is None or not params.ecosim.get(
        "has_ecosim", False
    ):
        raise EwEDatabaseError("No Ecosim scenarios found in the database")

    # Select scenario by id or name
    selected = None
    for sc in params.ecosim["scenarios"]:
        if isinstance(scenario, int) and sc.get("id") == scenario:
            selected = sc
            break
        if isinstance(scenario, str) and sc.get("name", "").lower() == scenario.lower():
            selected = sc
            break
    if selected is None:
        raise EwEDatabaseError(f"Scenario {scenario} not found in EwE DB")

    # Use years if provided, else derive from scenario
    if years is None:
        start = (
            int(selected.get("start_year"))
            if selected.get("start_year") is not None
            else 1
        )
        num = (
            int(selected.get("num_years"))
            if selected.get("num_years") is not None
            else None
        )
        # Fallback: infer from forcing time series length
        if num is None:
            ts = selected.get("forcing_ts")
            if ts is not None:
                ts_times = ts.get("_times", [])
                if ts_times:
                    num = len(ts_times)
                    logger.info(
                        "Inferred num_years=%d from forcing time series for scenario %s",
                        num,
                        selected.get("name"),
                    )
        if num is None:
            num = 1
        # Ensure at least two years for RsimScenario compatibility
        if num < 2:
            logger.info(
                f"Raising number of years from {num} to 2 for scenario {selected.get('name')}"
            )
            num = 2
        years = range(start, start + num)

    # Balance via rpath — required to produce an Rpath object for rsim_scenario
    if not balance:
        logger.warning(
            "balance=False requested but rpath() is still needed to build the "
            "Rpath structure; the model will be balanced regardless."
        )
    try:
        balanced = rpath(params)
    except Exception as e:
        raise EwEDatabaseError(f"Failed to balance Ecopath model: {e}") from e

    # Build scenario overrides from EwE database tables
    try:
        group_names = params.model["Group"].tolist()
    except (AttributeError, KeyError):
        group_names = []
    try:
        group_types = dict(
            zip(
                [str(g).strip() for g in params.model["Group"]],
                pd.to_numeric(params.model["Type"], errors="coerce"),
            )
        )
    except (AttributeError, KeyError):
        group_types = None
    _warn_ignored_scenario_settings(
        selected, group_types=group_types, fished=_fished_groups(params)
    )
    _warn_effort_table_not_applied(selected)
    scenario_overrides = _build_scenario_overrides(params, selected, group_names)

    # Create RsimScenario with overrides applied
    rsim = rsim_scenario(
        balanced,
        params,
        years=years,
        scenario_overrides=scenario_overrides,
        fast_group_rule=fast_group_rule,
    )

    # Replace default forcing/fishing with ones parsed from the DB if available
    try:
        if "rsim_forcing" in selected:
            rsim.forcing = selected["rsim_forcing"]
        if "rsim_fishing" in selected:
            rsim.fishing = selected["rsim_fishing"]
    except (AttributeError, TypeError, ValueError):
        # Be defensive: leave defaults if replacement fails
        pass

    # Load effort shapes from EwE6 tables (EcosimShapeFishRate)
    _apply_effort_shapes(filepath, selected, rsim)

    # Load environmental forcing shapes (EcosimShapeTime, EcosimScenarioGroup)
    _apply_forcing_shapes(filepath, selected, rsim, params)

    # Pred/prey mediation functions (EcosimShapeMediation, ShapeMedWeights)
    _apply_mediation(filepath, selected, rsim, params)

    # Environmental response functions (EcosimScenarioCapacityDrivers)
    _apply_capacity_drivers(filepath, selected, rsim, params)

    # Egg-production and hatch-code shapes of the stanza groups
    _apply_stanza_shapes(filepath, rsim, params)

    # The nutrient forcing shape (EcosimScenario.NutForcingShapeID)
    _apply_nutrient_forcing(filepath, selected, rsim)

    # The time-series dataset loaded in Ecosim drives the run (forced biomass,
    # effort, fishing mortality), as in EwE6. The scenario tables do not name
    # the dataset, so the caller does.
    if timeseries_dataset is not None:
        from pypath.core.timeseries import apply_timeseries_drivers

        collection = read_timeseries(
            filepath, dataset=int(timeseries_dataset), group_names=group_names
        )
        apply_timeseries_drivers(rsim, collection)
        rsim._timeseries = collection

    # Try to construct and attach EcospaceParams if ecospace tables exist
    try:
        ecospace_tables = selected.get("ecospace") or _map_ecospace_tables(filepath)
        # Use Rsim parameter species names (which include 'Outside' at index 0) to align indices
        try:
            rsim_group_names = rsim.params.spname
        except AttributeError:
            rsim_group_names = params.model["Group"].tolist()
        ecospace_params = _construct_ecospace_params(ecospace_tables, rsim_group_names)
        if ecospace_params is not None:
            rsim.ecospace = ecospace_params
    except Exception as e:
        logger.exception("Failed to construct EcospaceParams: %s", e)
        # Leave ecospace as None if construction fails
        rsim.ecospace = None

    # Attach metadata for convenience
    rsim._from_ewemdb = {"filepath": filepath, "scenario_meta": selected}

    return rsim


def get_ewemdb_metadata(filepath: str) -> Dict[str, Any]:
    """Get metadata from an EwE database file.

    Parameters
    ----------
    filepath : str
        Path to the ewemdb file

    Returns
    -------
    dict
        Dictionary with model metadata including:
        - name: Model name
        - description: Model description
        - author: Author name
        - date: Creation date
        - version: EwE version
        - num_groups: Number of groups
        - num_fleets: Number of fleets
    """
    filepath = str(Path(filepath).resolve())

    metadata = {
        "name": Path(filepath).stem,
        "description": "",
        "author": "",
        "date": "",
        "version": "",
        "num_groups": 0,
        "num_fleets": 0,
        "num_scenarios": 0,
        "scenarios": [],
        "has_ecosim": False,
        "has_ecospace": False,
        "filepath": filepath,
    }

    try:
        # Try to read model info table
        info_tables = ["EcopathModel", "Model", "ModelInfo", "EwEModel"]
        info_df = None

        for table in info_tables:
            try:
                info_df = read_ewemdb_table(filepath, table)
                break
            except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
                continue

        if info_df is not None and len(info_df) > 0:
            row = info_df.iloc[0]

            name_cols = ["ModelName", "Name", "Title"]
            for col in name_cols:
                if col in row and row[col]:
                    metadata["name"] = str(row[col])
                    break

            desc_cols = ["Description", "Notes", "Comments"]
            for col in desc_cols:
                if col in row and row[col]:
                    metadata["description"] = str(row[col])
                    break

            author_cols = ["Author", "Creator", "Contact"]
            for col in author_cols:
                if col in row and row[col]:
                    metadata["author"] = str(row[col])
                    break

        # Count groups and fleets
        try:
            groups_df = read_ewemdb_table(filepath, "EcopathGroup")
            metadata["num_groups"] = len(groups_df)
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            logger.debug(
                "Failed to read EcopathGroup table for metadata", exc_info=True
            )

        try:
            fleet_df = read_ewemdb_table(filepath, "EcopathFleet")
            metadata["num_fleets"] = len(fleet_df)
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            logger.debug(
                "Failed to read EcopathFleet table for metadata", exc_info=True
            )

        # Check for Ecosim scenarios
        try:
            ecosim_df = read_ewemdb_table(filepath, "EcosimScenario")
            if len(ecosim_df) > 0:
                metadata["has_ecosim"] = True
                metadata["num_scenarios"] = len(ecosim_df)
                # Get scenario names
                name_col = next(
                    (c for c in ["ScenarioName", "Name"] if c in ecosim_df.columns),
                    None,
                )
                if name_col:
                    metadata["scenarios"] = ecosim_df[name_col].tolist()
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            logger.debug(
                "Failed to read EcosimScenario table for metadata", exc_info=True
            )

        # Check for Ecospace
        try:
            ecospace_df = read_ewemdb_table(filepath, "EcospaceScenario")
            if len(ecospace_df) > 0:
                metadata["has_ecospace"] = True
        except (EwEDatabaseError, FileNotFoundError, ValueError, KeyError):
            logger.debug(
                "Failed to read EcospaceScenario table for metadata", exc_info=True
            )

    except Exception as e:
        warnings.warn(f"Could not read all metadata: {e}")

    return metadata


def check_ewemdb_support() -> Dict[str, bool]:
    """Check what database drivers are available.

    Returns
    -------
    dict
        Dictionary indicating available drivers:
        - pyodbc: True if pyodbc is installed
        - pypyodbc: True if pypyodbc is installed
        - mdb_tools: True if mdb-tools is available
        - any_available: True if any of them is installed (pyodbc still
          needs an Access ODBC driver to read a database)
    """
    return {
        "pyodbc": HAS_PYODBC,
        "pypyodbc": HAS_PYPYODBC,
        "mdb_tools": HAS_MDB_TOOLS,
        "any_available": HAS_PYODBC or HAS_PYPYODBC or HAS_MDB_TOOLS,
    }


def read_timeseries(
    filepath: str,
    scenario: int = 1,
    dataset: Optional[int] = None,
    group_names: Optional[List[str]] = None,
) -> "EweTimeSeriesCollection":
    """Read an EwE time-series dataset.

    Two layouts exist. Older exports keep one row per value in
    ``EcosimTimeSeriesValues``; EwE6 databases keep the values of a series
    in ``EcosimTimeSeries.TimeValues`` (space-separated, one per data year)
    and link series to groups and fleets through ``EcosimTimeSeriesGroup``
    and ``EcosimTimeSeriesFleet``. Groups are resolved to the model order
    (``EcopathGroup.Sequence``) by name, never by ID order.

    Parameters
    ----------
    filepath : str
        Path to the EwE database file (.eweaccdb, .ewemdb, or .accdb).
    scenario : int
        Scenario ID to filter by when the tables carry one (older layout).
    dataset : int, optional
        ``DatasetID`` of the dataset to read (``EcosimTimeSeriesDataset``);
        None reads every series.
    group_names : list of str, optional
        Model group names in model order; read from the database if omitted.

    Returns
    -------
    EweTimeSeriesCollection
    """
    from pypath.core.timeseries import EweTimeSeries, EweTimeSeriesCollection

    try:
        tables = list_ewemdb_tables(filepath)
    except Exception as e:
        logger.debug("read_timeseries: cannot list tables: %s", e)
        return EweTimeSeriesCollection([])
    if "EcosimTimeSeries" not in tables:
        return EweTimeSeriesCollection([])
    try:
        meta_df = read_ewemdb_table(filepath, "EcosimTimeSeries")
    except Exception as e:
        logger.debug("read_timeseries: cannot read EcosimTimeSeries: %s", e)
        return EweTimeSeriesCollection([])
    if meta_df.empty:
        return EweTimeSeriesCollection([])

    if "ScenarioID" in meta_df.columns:
        meta_df = meta_df[meta_df["ScenarioID"] == scenario]
    if dataset is not None and "DatasetID" in meta_df.columns:
        meta_df = meta_df[meta_df["DatasetID"] == dataset]

    values_df = None
    if "EcosimTimeSeriesValues" in tables:
        try:
            values_df = read_ewemdb_table(filepath, "EcosimTimeSeriesValues")
            if "ScenarioID" in values_df.columns:
                values_df = values_df[values_df["ScenarioID"] == scenario]
        except Exception as e:
            logger.debug("read_timeseries: cannot read values table: %s", e)
            values_df = None

    # Group and fleet links (EwE6 layout), resolved to model order by name.
    ts_group: Dict[int, int] = {}
    ts_fleet: Dict[int, int] = {}
    try:
        if group_names is None:
            groups_df = read_ewemdb_table(filepath, "EcopathGroup")
            order_col = next(
                (
                    c
                    for c in ["Sequence", "sequence", "GroupID"]
                    if c in groups_df.columns
                ),
                None,
            )
            if order_col is not None:
                groups_df = groups_df.sort_values(order_col)
            name_col = next(
                (c for c in ["GroupName", "Name", "Group"] if c in groups_df.columns),
                None,
            )
            group_names = [str(n).strip() for n in groups_df[name_col].tolist()]
            gid_to_name = {
                _int_or_none(g): str(n).strip()
                for g, n in zip(
                    groups_df["GroupID"].tolist(), groups_df[name_col].tolist()
                )
            }
        else:
            groups_df = read_ewemdb_table(filepath, "EcopathGroup")
            name_col = next(
                (c for c in ["GroupName", "Name", "Group"] if c in groups_df.columns),
                None,
            )
            gid_to_name = {
                _int_or_none(g): str(n).strip()
                for g, n in zip(
                    groups_df["GroupID"].tolist(), groups_df[name_col].tolist()
                )
            }
            group_names = [str(n).strip() for n in group_names]
        name_to_idx = {n: i for i, n in enumerate(group_names)}
        if "EcosimTimeSeriesGroup" in tables:
            link = read_ewemdb_table(filepath, "EcosimTimeSeriesGroup")
            for r in link.itertuples(index=False):
                tsid = _int_or_none(getattr(r, "TimeSeriesID", None))
                name = gid_to_name.get(_int_or_none(getattr(r, "GroupID", None)))
                if tsid is not None and name in name_to_idx:
                    ts_group[tsid] = name_to_idx[name]
        if "EcosimTimeSeriesFleet" in tables:
            fleets = read_ewemdb_table(filepath, "EcopathFleet")
            forder = next(
                (c for c in ["Sequence", "sequence", "FleetID"] if c in fleets.columns),
                None,
            )
            if forder is not None:
                fleets = fleets.sort_values(forder)
            fid_to_idx = {
                _int_or_none(f): i for i, f in enumerate(fleets["FleetID"].tolist())
            }
            link = read_ewemdb_table(filepath, "EcosimTimeSeriesFleet")
            for r in link.itertuples(index=False):
                tsid = _int_or_none(getattr(r, "TimeSeriesID", None))
                fidx = fid_to_idx.get(_int_or_none(getattr(r, "FleetID", None)))
                if tsid is not None and fidx is not None:
                    ts_fleet[tsid] = fidx
    except Exception as e:
        logger.debug("read_timeseries: group/fleet links unavailable: %s", e)

    series_list = []
    for _, row in meta_df.iterrows():
        ts_id = int(row["TimeSeriesID"])
        name = str(row.get("DatName", row.get("Name", f"Series_{ts_id}")))
        dat_type = int(row.get("DatType", 0))
        dataset_id = (
            int(row.get("DatasetID", 0)) if pd.notna(row.get("DatasetID")) else 0
        )
        # WtType is the series' weight in EwE6's sum of squares (Single,
        # loaded as TimeSeriesWeight; cDBDataSource.vb 6985). Older layouts
        # without the column weigh every series 1.
        wt = _ewe_number(row.get("WtType")) if "WtType" in meta_df.columns else 1.0
        weight = max(wt, 0.0) if wt is not None else 1.0

        group_idx = ts_group.get(ts_id)
        fleet_idx = ts_fleet.get(ts_id)
        if group_idx is None and "GroupID" in meta_df.columns:
            gid = _int_or_none(row.get("GroupID"))
            if gid is not None and gid > 0:
                group_idx = gid - 1  # older layout: ID order
        if fleet_idx is None and "FleetID" in meta_df.columns:
            fid = _int_or_none(row.get("FleetID"))
            if fid is not None and fid > 0:
                fleet_idx = fid - 1

        if values_df is not None and "TimeSeriesID" in values_df.columns:
            ts_vals = values_df[values_df["TimeSeriesID"] == ts_id].sort_values(
                "TimeStep"
            )
            values = ts_vals["Value"].to_numpy(dtype=float)
        else:
            raw = row.get("TimeValues", "")
            values = np.array(
                [float(v) for v in str(raw).split()] if pd.notna(raw) else [],
                dtype=float,
            )
        if len(values) == 0:
            continue

        series_list.append(
            EweTimeSeries(
                series_id=ts_id,
                name=name,
                dat_type=dat_type,
                group_idx=group_idx,
                fleet_idx=fleet_idx,
                values=values,
                weight=weight,
                dataset_id=dataset_id,
            )
        )

    # EwE6: when no loaded series has a weight above 0, the reference series
    # of these types get weight 1 (cTimeSeriesDataStructures.vb 1053-1064).
    if series_list and not any(s.weight > 0 for s in series_list):
        for s in series_list:
            if s.dat_type in (0, 1, 5, 6, -6, 7):
                s.weight = 1.0

    # EcosimTimeSeriesDataset.DataInterval: 0 annual, 1 time step
    # (eTSDataSetInterval); it sets when the data are compared with the run.
    # Without a dataset, the loaded series' datasets decide; mixed intervals
    # cannot share one comparison and are reported.
    interval = "annual"
    loaded = {dataset} if dataset is not None else {s.dataset_id for s in series_list}
    if loaded and "EcosimTimeSeriesDataset" in tables:
        try:
            ds_df = read_ewemdb_table(filepath, "EcosimTimeSeriesDataset")
            intervals = {
                int(r["DatasetID"]): _int_or_none(r.get("DataInterval")) == 1
                for _, r in ds_df.iterrows()
                if _int_or_none(r.get("DatasetID")) in loaded
            }
            if len(set(intervals.values())) > 1:
                logger.warning(
                    "Time series from datasets with different data intervals "
                    "(%s); they are compared as annual data. Read one dataset "
                    "with read_timeseries(..., dataset=ID)",
                    ", ".join(
                        f"{k}: {'time step' if v else 'annual'}"
                        for k, v in sorted(intervals.items())
                    ),
                )
            elif intervals and all(intervals.values()):
                interval = "timestep"
        except Exception as e:
            logger.debug("read_timeseries: dataset interval unavailable: %s", e)

    return EweTimeSeriesCollection(series_list, interval=interval)


def _ewe_mediation_applied(db_path: str) -> int:
    """How many of EwE's own mediation functions the database applies: the
    rows of EcosimScenarioPredPreyShape whose shape is a mediation shape."""
    mediation_ids = _mediation_shape_ids(db_path)
    if not mediation_ids:
        return 0
    applied = _try_read_table_variants(db_path, ["EcosimScenarioPredPreyShape"])
    if applied is None or "ShapeID" not in applied.columns:
        return 0
    return int(applied["ShapeID"].apply(_int_or_none).isin(mediation_ids).sum())


def read_mediation(db_path: str) -> "MediationCollection":
    """Read a mediation collection that PyPath exported.

    ``export_model_to_ewe(mediation=)`` writes a
    :class:`~pypath.core.mediation.MediationCollection` to tables that have
    the names of EwE's mediation tables and columns of PyPath's own: a shape
    is up to nine values (``YY1`` to ``YY9``) at even steps of the
    mediator's relative biomass from 0 to 2, and a link is one mediator with
    the pair, fleet or landing it acts on. Groups and fleets are named by
    their place in the model, from 1. This reads those tables back.

    EwE's own mediation functions are not read here. One has several
    weighted mediators and 1200 points, which a collection cannot hold;
    :func:`ecosim_scenario_from_ewemdb` reads them into the scenario it
    builds (under the EwE rule).

    Parameters
    ----------
    db_path : str
        Path to the database file or CSV bundle.

    Returns
    -------
    MediationCollection
        Empty for a database without mediation tables, and for one of EwE's
        that applies no mediation function.

    Raises
    ------
    EwEDatabaseError
        If the database cannot be read, or is one of EwE's that applies
        mediation functions.
    """
    from pypath.core.mediation import MediationCollection, MediationLink, MediationShape

    tables = list_ewemdb_tables(db_path)
    if "EcosimShapeMediation" not in tables:
        return MediationCollection(shapes=[], links=[])
    shape_df = read_ewemdb_table(db_path, "EcosimShapeMediation")
    if len(shape_df) == 0:
        return MediationCollection(shapes=[], links=[])
    if "YY1" not in shape_df.columns:
        # EwE's table: its shapes are in zScale, and they are also the
        # response functions of capacity drivers
        n_applied = _ewe_mediation_applied(db_path)
        if n_applied:
            raise EwEDatabaseError(
                f"{db_path} applies {n_applied} of EwE's mediation functions, "
                "which read_mediation cannot return: such a function has "
                "several weighted mediators and 1200 points, a "
                "MediationCollection one mediator a link. "
                "ecosim_scenario_from_ewemdb reads them into its scenario."
            )
        return MediationCollection(shapes=[], links=[])

    def number(row: pd.Series, column: str, default: float) -> float:
        value = pd.to_numeric(row.get(column), errors="coerce")
        return default if pd.isna(value) else float(value)

    shapes = []
    for _, row in shape_df.iterrows():
        shape_id = int(row["ShapeID"])
        n_points = min(9, max(0, int(number(row, "nPoints", 9))))
        y_vals = [number(row, f"YY{i}", 1.0) for i in range(1, n_points + 1)]
        shapes.append(
            MediationShape(
                shape_id=shape_id,
                name=str(row.get("Title", f"Shape_{shape_id}")),
                x_points=np.linspace(0.0, 2.0, len(y_vals)),
                y_points=np.array(y_vals),
            )
        )
    shape_ids = {shape.shape_id for shape in shapes}

    def rows_of(*names: str):
        """The rows of the first of the tables there is, of known shapes."""
        name = next((n for n in names if n in tables), None)
        if name is None:
            return
        for _, row in read_ewemdb_table(db_path, name).iterrows():
            if int(row["ShapeID"]) in shape_ids:
                yield name, row

    def place(table: str, row: pd.Series, column: str) -> int:
        if column not in row.index or pd.isna(row[column]):
            raise EwEDatabaseError(
                f"{table} has no {column} for shape {int(row['ShapeID'])}: "
                "PyPath did not write this table as read_mediation reads it"
            )
        return int(row[column]) - 1

    links = []
    for table, row in rows_of("EcosimScenarioshapeMedWeightsGroup"):
        links.append(
            MediationLink(
                shape_id=int(row["ShapeID"]),
                mediator_idx=place(table, row, "GroupID"),
                prey_idx=place(table, row, "PreyID"),
                pred_idx=place(table, row, "PredID"),
                weight=number(row, "AppliedWeight", 1.0),
            )
        )
    for table, row in rows_of(
        "EcosimScenarioShapeMedWeightsFleet", "EcosimScenarioshapeMedWeightsFleet"
    ):
        links.append(
            MediationLink(
                shape_id=int(row["ShapeID"]),
                mediator_idx=place(table, row, "GroupID"),
                fleet_idx=place(table, row, "FleetID"),
                weight=number(row, "AppliedWeight", 1.0),
            )
        )
    for table, row in rows_of("EcosimScenarioshapeMedWeightsLandings"):
        links.append(
            MediationLink(
                shape_id=int(row["ShapeID"]),
                mediator_idx=place(table, row, "GroupID"),
                landing_group_idx=place(table, row, "LandedGroupID"),
                landing_fleet_idx=place(table, row, "FleetID"),
                weight=number(row, "AppliedWeight", 1.0),
            )
        )

    return MediationCollection(shapes=shapes, links=links)


def read_pedigree(db_path: str) -> tuple:
    """Read pedigree tables from an EwE database.

    EwE's ``Pedigree`` table defines, for each input variable (``VarName``),
    a set of levels.  Each level has an ``IndexValue`` (the data-quality
    index, 0-1, higher is better: it feeds EwE's pedigree index) and a
    ``Confidence`` (a +/- confidence interval in percent).  EwE's Monte Carlo
    samples between ``mean +/- 2 * CV * mean`` (EwE User Guide, Monte Carlo),
    so the +/- Confidence range corresponds to ``CV = Confidence / 200``
    (e.g. a guesstimate at +/-70% gives CV 0.35).

    Parameters
    ----------
    db_path : str
        Path to the .eweaccdb database file.

    Returns
    -------
    tuple[PedigreeConfig, pd.DataFrame]
        (config, group_pedigree) where:
        - config: PedigreeConfig with level_to_cv mapping
        - group_pedigree: DataFrame with columns [GroupID, VarName, CV,
          IndexValue] (IndexValue: the level's pedigree index value, for the
          model pedigree index); assignments whose level has no confidence
          are left out
    """
    from pypath.core.pedigree import PedigreeConfig

    empty = pd.DataFrame(columns=["GroupID", "VarName", "CV"])
    try:
        tables = list_ewemdb_tables(db_path)
    except (
        EwEDatabaseError,
        FileNotFoundError,
        OSError,
        ValueError,
        subprocess.TimeoutExpired,
    ) as e:
        logger.debug("Could not list tables for pedigree: %s", e)
        return PedigreeConfig(), empty

    config = PedigreeConfig()

    # Level definitions: (VarName, LevelID) -> Confidence / 100
    if "Pedigree" in tables:
        try:
            ped_df = read_ewemdb_table(db_path, "Pedigree")
        except (
            EwEDatabaseError,
            OSError,
            ValueError,
            KeyError,
            subprocess.TimeoutExpired,
        ) as e:
            logger.debug("Could not read Pedigree table: %s", e)
            ped_df = pd.DataFrame()
        for _, row in ped_df.iterrows():
            level_id = _int_or_none(row.get("LevelID"))
            if level_id is None:
                continue
            var_name = str(row.get("VarName", ""))
            index_val = pd.to_numeric(row.get("IndexValue"), errors="coerce")
            if not pd.isna(index_val):
                config.level_to_index.setdefault(var_name, {})[level_id] = float(
                    index_val
                )
            conf = pd.to_numeric(row.get("Confidence"), errors="coerce")
            if pd.isna(conf):
                continue
            config.level_to_cv.setdefault(var_name, {})[level_id] = float(conf) / 200.0

    # Per-group assignments
    group_records = []
    if "EcopathGroupPedigree" in tables:
        try:
            gp_df = read_ewemdb_table(db_path, "EcopathGroupPedigree")
        except (
            EwEDatabaseError,
            OSError,
            ValueError,
            KeyError,
            subprocess.TimeoutExpired,
        ) as e:
            logger.debug("Could not read EcopathGroupPedigree table: %s", e)
            gp_df = pd.DataFrame()
        for _, row in gp_df.iterrows():
            group_id = _int_or_none(row.get("GroupID"))
            level_id = _int_or_none(row.get("LevelID"))
            var_name = str(row.get("VarName", ""))
            cv = config.level_to_cv.get(var_name, {}).get(level_id)
            index_val = config.level_to_index.get(var_name, {}).get(level_id)
            if group_id is None or cv is None:
                logger.debug(
                    "Pedigree assignment skipped: group %s, %s, level %s",
                    group_id,
                    var_name,
                    level_id,
                )
                continue
            group_records.append(
                {
                    "GroupID": group_id,
                    "VarName": var_name,
                    "CV": cv,
                    "IndexValue": index_val,
                }
            )

    if not group_records:
        return config, empty
    return config, pd.DataFrame(
        group_records, columns=["GroupID", "VarName", "CV", "IndexValue"]
    )


#: EwE pedigree variable -> column of ``RpathParams.pedigree``.
_PEDIGREE_VAR_TO_COLUMN = {
    "BiomassAreaInput": "Biomass",
    "PBInput": "PB",
    "QBInput": "QB",
    "DietComp": "Diet",
}


def _apply_ewe_pedigree(
    params: RpathParams, filepath, groups_df: pd.DataFrame, name_col: str
) -> int:
    """Put the database's pedigree CVs into ``params.pedigree``.

    Entries the database does not assign keep their default.  The catch
    pedigree (``TCatchInput``) goes into every fleet column of the group's
    row.  Also stores the levels' pedigree index values in
    ``params.pedigree_index_values`` (for ``model_pedigree_index``).
    Returns the number of CV entries set.
    """
    if params.pedigree is None:
        return 0
    _, group_ped = read_pedigree(filepath)
    if group_ped.empty:
        return 0
    id_to_name = _ecopath_group_id_to_name(groups_df, groups_df[name_col].tolist())
    ped = params.pedigree
    row_of = {str(g): i for i, g in enumerate(ped["Group"].tolist())}
    fleet_cols = [
        c
        for c in ped.columns
        if c not in ("Group", "Biomass", "PB", "QB", "EE", "Diet")
    ]
    n_set = 0
    index_cols = {**_PEDIGREE_VAR_TO_COLUMN, "TCatchInput": "Catch"}
    index_values = pd.DataFrame(
        {"Group": ped["Group"].tolist()},
    )
    for col in index_cols.values():
        index_values[col] = np.nan
    for rec in group_ped.itertuples(index=False):
        gid, var, cv = rec.GroupID, rec.VarName, rec.CV
        row = row_of.get(id_to_name.get(int(gid), ""))
        if row is None:
            logger.debug("Pedigree for unknown GroupID %s skipped", gid)
            continue
        index_val = getattr(rec, "IndexValue", None)
        if var in index_cols and index_val is not None and not pd.isna(index_val):
            index_values.loc[row, index_cols[var]] = float(index_val)
        if var == "TCatchInput":
            cols = fleet_cols
        else:
            col = _PEDIGREE_VAR_TO_COLUMN.get(var)
            cols = [col] if col in ped.columns else []
        for col in cols:
            ped.loc[row, col] = float(cv)
            n_set += 1
    params.pedigree_index_values = index_values
    return n_set


def _group_position_by_id(filepath: str) -> Dict[int, int]:
    """EcopathGroup.GroupID -> the group's place in the model (0-based).

    The groups come in the order of their Sequence, as ``read_ewemdb`` takes
    them. An id is a key of the database: after groups were added, deleted
    or reordered in EwE it says nothing about the place.
    """
    groups_df = read_ewemdb_table(filepath, "EcopathGroup")
    id_col = next((c for c in ["GroupID", "ID"] if c in groups_df.columns), None)
    if id_col is None:
        raise EwEDatabaseError("EcopathGroup has no GroupID column")
    seq_col = next(
        (c for c in ["Sequence", "sequence", "GroupID"] if c in groups_df.columns),
        None,
    )
    if seq_col is not None:
        groups_df = groups_df.sort_values(seq_col, kind="stable")
    ids = pd.to_numeric(groups_df[id_col], errors="coerce")
    return {int(gid): place for place, gid in enumerate(ids) if pd.notna(gid)}


def _one_scenario(
    table: pd.DataFrame, scenario: Optional[int], what: str
) -> Optional[int]:
    """The ScenarioID to read from ``table``: the one asked for, else the first.

    Returns None for a table without a ScenarioID column (one scenario).
    """
    if "ScenarioID" not in table.columns:
        return None
    ids = sorted(int(i) for i in pd.to_numeric(table["ScenarioID"]).dropna().unique())
    if scenario is None:
        return ids[0] if ids else None
    if int(scenario) not in ids:
        raise EwEDatabaseError(
            f"{what} scenario {scenario} not found; the database has "
            f"{', '.join(str(i) for i in ids) or 'none'}"
        )
    return int(scenario)


def read_ecotracer(
    db_path: str, n_groups: int, scenario: Optional[int] = None
) -> "EcotracerParams":
    """Read Ecotracer parameters from an EwE database.

    Parameters
    ----------
    db_path : str
        Path to the database file.
    n_groups : int
        Number of groups (NUM_LIVING + NUM_DEAD).
    scenario : int, optional
        ScenarioID of the Ecotracer scenario to read. Default: the first.

    Returns
    -------
    EcotracerParams
        A value per group, in the model's group order: the scenario's
        Czero, Cinflow and Cdecay, and over them the group's own row of
        EcotracerScenarioGroup, found by its EcopathGroupID. The defaults
        for a database without an Ecotracer scenario.

    Raises
    ------
    EwEDatabaseError
        If the database cannot be read, or has no such scenario.
    """
    from pypath.core.ecotracer import create_ecotracer_params

    tables = list_ewemdb_tables(db_path)
    params = create_ecotracer_params(n_groups)
    if "EcotracerScenario" not in tables:
        return params
    sc_df = read_ewemdb_table(db_path, "EcotracerScenario")
    if len(sc_df) == 0:
        return params
    chosen = _one_scenario(sc_df, scenario, "Ecotracer")

    def of_scenario(table: pd.DataFrame) -> pd.DataFrame:
        if chosen is None or "ScenarioID" not in table.columns:
            return table
        return table[pd.to_numeric(table["ScenarioID"], errors="coerce") == chosen]

    def number(row: pd.Series, column: str) -> Optional[float]:
        value = pd.to_numeric(row.get(column), errors="coerce")
        return None if pd.isna(value) else float(value)

    # The scenario's values hold for every group that has no row of its own
    row = of_scenario(sc_df).iloc[0]
    for column, target in (
        ("Czero", params.czero),
        ("Cinflow", params.cimmig),
        ("Cdecay", params.cdecay),
    ):
        value = number(row, column)
        if value is not None:
            target[:] = value

    if "EcotracerScenarioGroup" not in tables:
        return params
    gp_df = of_scenario(read_ewemdb_table(db_path, "EcotracerScenarioGroup"))
    if len(gp_df) == 0:
        return params
    place_of = _group_position_by_id(db_path)
    unknown = []
    for _, row in gp_df.iterrows():
        group_id = number(row, "EcopathGroupID")
        idx = place_of.get(int(group_id)) if group_id is not None else None
        if idx is None or idx >= n_groups:
            unknown.append("?" if group_id is None else str(int(group_id)))
            continue
        for column, target in (
            ("Czero", params.czero),
            ("Cimmig", params.cimmig),
            ("Cenv", params.cenv),
            ("Cdecay", params.cdecay),
            ("CassimProp", params.cassim),
            ("CmetabolismRate", params.cmetab),
        ):
            value = number(row, column)
            if value is not None:
                target[idx] = value
    if unknown:
        logger.warning(
            "Ecotracer rows of groups the model does not have are not read "
            "(EcopathGroupID %s)",
            ", ".join(unknown),
        )

    return params


def _fishing_link_array(fishing_links: Any, name: str) -> Optional[np.ndarray]:
    """A scenario's link array by name, from a mapping or from its params."""
    if isinstance(fishing_links, Mapping):
        values = fishing_links.get(name)
    else:
        values = getattr(fishing_links, name, None)
    return None if values is None else np.asarray(values)


def read_fleet_dynamics(
    db_path: str,
    n_fleets: int,
    n_links: int,
    n_groups: int,
    fleet_ids: list[int],
    fishing_links: Any,
    scenario: Optional[int] = None,
) -> "FleetEconParams":
    """Read the fleets' prices, costs and capacity rates from an EwE database.

    The result is the parameters of PyPath's own fleet dynamics
    (:mod:`pypath.core.fleet_dynamics`), which is not EwE's effort model.
    What an EwE database holds is turned into them as follows.

    - ``price``: a link that lands its catch gets the price of its group in
      its fleet (``EcopathCatch.Price``). A discard has no price.
    - ``fixed_cost``, ``variable_cost``, ``sailing_cost``: ``EcopathFleet``
      holds a fleet's fixed, effort-related and sailing costs as
      percentages of the value of its landings, and EwE makes each a cost
      as ``value * percentage / 100``, with the value summed over the living
      groups (cEcoPathModel.vb). ``fixed_cost`` is that cost for a year.
      ``variable_cost`` and ``sailing_cost`` are a twelfth of theirs: the
      cost of a month at the base effort, because ``fleet_dynamics_step``
      charges them every month, by the fleet's capacity.
    - ``cap_depreciate``, ``cap_base_growth``: the scenario's
      ``CapDepreciate`` and ``CapBaseGrowth`` as they stand.

    Not read, because PyPath has nothing they would mean: ``Epower`` and
    ``PCapBase`` of ``EcosimScenarioFleet`` shape EwE's response of effort
    to income (``eff_power``, the power of capacity, stays 1), and
    ``EcosimScenarioQuota`` holds each fleet's share of a quota and its F
    weight, not a catch (``tac`` stays None).

    Parameters
    ----------
    db_path : str
        Path to the database file.
    n_fleets : int
        Number of fleets.
    n_links : int
        Length of the scenario's FishFrom array (its index 0 is not a link).
    n_groups : int
        Number of groups that are not fleets (NUM_LIVING + NUM_DEAD).
    fleet_ids : list[int]
        The fleets' EcopathFleet.FleetID values, in the model's fleet order.
    fishing_links : mapping or RsimParams
        The scenario's fishing links: ``FishFrom`` (a link's group, by its
        place in the model, from 1), ``FishThrough`` (its gear: the fleet's
        place after the groups) and ``FishDiscard`` (True for a discard).
        Without ``FishDiscard``, ``FishTo`` is used: a link to Outside (0)
        counts as a landing, which also prices the discards no detritus
        fate routes.
    scenario : int, optional
        ScenarioID of the Ecosim scenario whose capacity rates are read.
        Default: the first.

    Returns
    -------
    FleetEconParams
        The defaults (no price, no cost, no change of capacity) where the
        database has no value.

    Raises
    ------
    EwEDatabaseError
        If the database cannot be read, or has no such scenario.
    ValueError
        If the links do not say which of them are discards, or name a group
        or a gear that the database or the fleets do not have.
    """
    from pypath.core.fleet_dynamics import create_fleet_econ_params

    tables = list_ewemdb_tables(db_path)
    params = create_fleet_econ_params(n_fleets, n_links)
    fleet_ids = [int(fid) for fid in fleet_ids]
    place_of_fleet = {fid: place for place, fid in enumerate(fleet_ids)}

    def number(row: pd.Series, column: str) -> Optional[float]:
        value = pd.to_numeric(row.get(column), errors="coerce")
        return None if pd.isna(value) else float(value)

    # (group id, fleet id) -> what the fleet lands of the group, and its price
    landing: Dict[Tuple[int, int], float] = {}
    price: Dict[Tuple[int, int], float] = {}
    if "EcopathCatch" in tables:
        for _, row in read_ewemdb_table(db_path, "EcopathCatch").iterrows():
            group_id = number(row, "GroupID")
            fleet_id = number(row, "FleetID")
            if group_id is None or fleet_id is None:
                continue
            key = (int(group_id), int(fleet_id))
            landing[key] = number(row, "Landing") or 0.0
            value = number(row, "Price")
            if value is not None:
                price[key] = value

    if price:
        fish_from = _fishing_link_array(fishing_links, "FishFrom")
        fish_through = _fishing_link_array(fishing_links, "FishThrough")
        if fish_from is None or fish_through is None:
            raise ValueError("fishing_links needs FishFrom and FishThrough")
        discard = _fishing_link_array(fishing_links, "FishDiscard")
        fish_to = _fishing_link_array(fishing_links, "FishTo")
        if discard is not None:
            landed = ~discard.astype(bool)
        elif fish_to is not None:
            landed = fish_to == 0
        else:
            raise ValueError(
                "fishing_links needs FishDiscard (or FishTo) to tell the links "
                "that land their catch from the discards, which have no price"
            )
        id_at_place = {
            place: gid for gid, place in _group_position_by_id(db_path).items()
        }
        for i in range(1, min(len(fish_from), len(fish_through), len(landed), n_links)):
            if not landed[i]:
                continue
            group_id = id_at_place.get(int(fish_from[i]) - 1)
            fleet = int(fish_through[i]) - n_groups - 1
            if group_id is None or not 0 <= fleet < len(fleet_ids):
                raise ValueError(
                    f"fishing link {i} takes group {int(fish_from[i])} through "
                    f"gear {int(fish_through[i])}: not a group of the database "
                    f"and one of the {len(fleet_ids)} fleets after {n_groups} "
                    "groups"
                )
            value = price.get((group_id, fleet_ids[fleet]))
            if value is not None:
                params.price[i] = value

    if "EcopathFleet" in tables:
        living: set = set()
        if landing:
            groups_df = read_ewemdb_table(db_path, "EcopathGroup")
            if "Type" in groups_df.columns:
                types = pd.to_numeric(groups_df["Type"], errors="coerce")
                ids = pd.to_numeric(groups_df["GroupID"], errors="coerce")
                living = {
                    int(gid) for gid, t in zip(ids, types) if pd.notna(gid) and t != 2
                }
        for _, row in read_ewemdb_table(db_path, "EcopathFleet").iterrows():
            fleet_id = number(row, "FleetID")
            idx = place_of_fleet.get(int(fleet_id)) if fleet_id is not None else None
            if idx is None or idx >= n_fleets:
                continue
            value = sum(
                amount * price.get(key, 0.0)
                for key, amount in landing.items()
                if key[1] == fleet_ids[idx] and key[0] in living and amount > 0
            )
            params.fixed_cost[idx] = value * (number(row, "FixedCost") or 0.0) / 100
            params.variable_cost[idx] = (
                value * (number(row, "VariableCost") or 0.0) / 100 / 12
            )
            params.sailing_cost[idx] = (
                value * (number(row, "SailingCost") or 0.0) / 100 / 12
            )

    if "EcosimScenarioFleet" in tables:
        sf_df = read_ewemdb_table(db_path, "EcosimScenarioFleet")
        if len(sf_df) > 0:
            chosen = _one_scenario(sf_df, scenario, "Ecosim")
            if chosen is not None:
                sf_df = sf_df[
                    pd.to_numeric(sf_df["ScenarioID"], errors="coerce") == chosen
                ]
            for _, row in sf_df.iterrows():
                fleet_id = number(row, "EcopathFleetID")
                idx = (
                    place_of_fleet.get(int(fleet_id)) if fleet_id is not None else None
                )
                if idx is None or idx >= n_fleets:
                    continue
                for column, target in (
                    ("CapDepreciate", params.cap_depreciate),
                    ("CapBaseGrowth", params.cap_base_growth),
                ):
                    value = number(row, column)
                    if value is not None:
                        target[idx] = value

    return params


@dataclass
class EcospaceReadResult:
    """Result of reading Ecospace configuration from an EwE database."""

    ecospace: "EcospaceParams"
    habitat_types: dict
    fleet_info: Optional[pd.DataFrame]
    capacity_drivers: Optional[pd.DataFrame]
    scenario_meta: dict
    # Advanced Ecospace tables (Phase 6)
    driver_layers: Optional[pd.DataFrame] = None
    migration_maps: Optional[pd.DataFrame] = None
    monthly_maps: Optional[pd.DataFrame] = None
    weight_layers: Optional[pd.DataFrame] = None
    data_connections: Optional[pd.DataFrame] = None
    disabled_connections: Optional[pd.DataFrame] = None
    disabled_drivers: Optional[pd.DataFrame] = None
    habitat_fishery: Optional[pd.DataFrame] = None


def _uses_new_multi_stanza(model_type) -> bool:
    """EwE's stanza model for an EcospaceScenario ModelType.

    0 is the old multi-stanza model and 1 the IBM; any other value, and
    a new scenario (2), is the NewMultiStanza model (cDBDataSource.vb
    7569-7579). PyPath runs the old model and the IBM as its own
    patch-share rule.
    """
    try:
        return int(model_type) not in (0, 1)
    except (TypeError, ValueError):
        return True


def read_ecospace(
    db_path: str,
    n_groups: int,
    scenario_id: int = 1,
    grid: "Optional[EcospaceGrid]" = None,
    ecopath_pb: Optional[Sequence[float]] = None,
    grid_corner: str = "north_west",
    geometry: bool = False,
    max_cells: Optional[int] = None,
    cell_placement: str = "ewe",
    relative_pp: bool = False,
) -> EcospaceReadResult:
    """Read Ecospace configuration from an EwE database.

    Groups are placed as EwE places them: each EcospaceScenarioGroup row at
    the position of its EcopathGroupID among the Ecopath groups in Sequence
    order (``_ecospace_group_index``), so a database's later scenarios and
    reordered groups land on the right rows.

    Parameters
    ----------
    db_path : str
        Path to the .eweaccdb database file.
    n_groups : int
        Number of living + dead groups (from Ecopath model).
    scenario_id : int
        Scenario ID to filter by (default 1).
    grid : EcospaceGrid, optional
        User-provided spatial grid. If None, a regular grid is constructed
        from Inrow/Incol/CellLength in EcospaceScenario, holding the water
        cells of EwE's depth map (DepthMap with ExclusionMap applied; see
        ``_ewe_depth_map``). Patches are those cells in row order, and
        ``cell_metadata`` keeps each one's EwE row and column (0-based) and
        depth. On that grid ``habitat_capacity`` is EwE's habitat capacity
        (``_ewe_habitat_capacity``: input capacity maps, habitat
        preferences and shares, normalised, with EwE's low-capacity
        gradient), without environmental responses or migration maps. With
        a user grid it is 1.
    ecopath_pb : sequence of float, optional
        Balanced Ecopath PB, one per group in model order (index 0 = group
        1), which EwE's low-capacity gradient uses. Defaults to the input PB
        in EcopathGroup.ProdBiom; a living group without one gets a warning.
        Detritus groups keep EwE's NULL PB whatever is passed, as EwE's
        Ecopath leaves it.
    grid_corner : {"north_west", "south_west"}
        Which corner of the grid EcospaceScenario.MinLat / MinLon give, for
        the grid built without a user grid. EwE's basemap reads them as the
        north-west corner (default). Some databases store the south-west
        corner instead (the Black Sea EwE-F test case): "south_west" places
        their grid where it belongs. Only the position changes, not the
        cells or the dynamics.
    geometry : bool
        Keep the cells of the grid built here as polygons, for maps (needs
        geopandas and shapely). A user grid is left as it is.
    max_cells : int, optional
        Refuse a scenario whose grid has more cells than this (Inrow x
        Incol, land included), before its maps are read: for a database
        from someone else, whose size is not known. Not applied with a user
        grid.
    cell_placement : {"ewe", "ground"}
        Where the cells of the grid built here are put. "ewe" (default)
        takes a cell as CellLength / DegreeToKm degrees each way, as EwE's
        basemap does. "ground" spreads the columns by 1 / cos(latitude), so
        that cells of CellLength km lie where they are on the ground: a
        grid of km cells is otherwise drawn too narrow east to west (the
        Curonian Lagoon scenarios by 0.57, the Black Sea test case by
        0.72). Only the position changes: the distances a run reads stay
        those of EwE's placement, so the run is the same.
    relative_pp : bool
        Keep the scenario's relative primary production map
        (EcospaceScenario.RelPPMap) as ``EcospaceParams.relative_pp`` when
        it varies over the water cells, so that a run applies it as EwE
        does. Off by default: a run then treats the map as 1 everywhere,
        as before, and a map that varies is named in a warning. No EwE run
        with such a map has been compared with PyPath's. Only for the grid
        built here: with ``grid`` given it raises ValueError.

    Returns
    -------
    EcospaceReadResult
        Its ``ecospace`` has a row for each living and detritus group; a
        run also needs the fleets' rows:
        ``result.ecospace.with_group_rows(scenario.params.NUM_GROUPS)``.

    Raises
    ------
    EwEDatabaseError
        If EcospaceScenario table is missing, a depth or exclusion map
        cannot be read, the maps leave no water cell, or the grid has more
        than ``max_cells`` cells.
    """
    from pypath.spatial.ecospace_params import EcospaceParams

    tables = list_ewemdb_tables(db_path)

    # 1. Read EcospaceScenario (required)
    if "EcospaceScenario" not in tables:
        raise EwEDatabaseError("EcospaceScenario table not found in database")

    scenario_df = read_ewemdb_table(db_path, "EcospaceScenario")
    scenario_df = scenario_df[scenario_df["ScenarioID"] == scenario_id]
    if len(scenario_df) == 0:
        raise EwEDatabaseError(f"No EcospaceScenario with ScenarioID={scenario_id}")
    scenario_row = scenario_df.iloc[0]

    scenario_meta = {}
    for col in [
        "ScenarioName",
        "Description",
        "Inrow",
        "Incol",
        "CellLength",
        "CellSize",
        "MinLon",
        "MinLat",
        "TotalTime",
        "TimeStep",
        "ModelType",
    ]:
        if col in scenario_row.index:
            scenario_meta[col] = scenario_row[col]

    # 2. Grid construction
    ewe_depth = None
    if relative_pp and grid is not None:
        raise ValueError(
            "relative_pp=True needs the grid built from the database (leave "
            "grid out): the relative primary production map is stored per "
            "EwE cell and has no place on another grid"
        )
    if grid is None:
        n_rows = int(scenario_row.get("Inrow", 1))
        n_cols = int(scenario_row.get("Incol", 1))
        cell_length = float(scenario_row.get("CellLength", 1.0))
        min_lon = float(scenario_row.get("MinLon", 0.0))
        min_lat = float(scenario_row.get("MinLat", 0.0))
        if n_rows * n_cols <= 0:
            raise EwEDatabaseError(
                f"Ecospace scenario {scenario_id} has no grid "
                f"(Inrow x Incol = {n_rows} x {n_cols}); pass grid="
            )
        if max_cells is not None and n_rows * n_cols > int(max_cells):
            raise EwEDatabaseError(
                f"Ecospace scenario {scenario_id} has a grid of "
                f"{n_rows * n_cols:,} cells ({n_rows} x {n_cols}); up to "
                f"{int(max_cells):,} cells are read"
            )
        depth_input = _ewe_depth_input(scenario_row, n_rows, n_cols)
        depth = _ewe_depth_map(scenario_row, n_rows, n_cols, depth_input)
        n_water = int((depth > 0).sum())
        if n_water == 0:
            raise EwEDatabaseError(
                f"Ecospace scenario {scenario_id} has no water cells "
                "(DepthMap and ExclusionMap leave no cell with depth > 0)"
            )
        logger.info(
            "No grid provided; built %d water cells of the %dx%d EwE grid "
            "from DepthMap and ExclusionMap.",
            n_water,
            n_rows,
            n_cols,
        )
        grid = _build_fallback_grid(
            n_rows,
            n_cols,
            cell_length,
            min_lon,
            min_lat,
            depth=depth,
            corner=grid_corner,
            geometry=geometry,
            placement=cell_placement,
        )
        ewe_depth = depth
        ewe_water_input = depth_input > 0

    n_patches = grid.n_patches

    # Ecospace GroupID -> model index, through EcopathGroupID as EwE does
    if ecopath_pb is not None and len(ecopath_pb) != n_groups:
        raise ValueError(
            f"ecopath_pb has {len(ecopath_pb)} values; expected one per group "
            f"({n_groups})"
        )
    try:
        group_index = _ecospace_group_index(db_path, tables, scenario_id, n_groups)
    except (EwEDatabaseError, KeyError, ValueError, TypeError) as e:
        logger.warning("Failed to map Ecospace groups: %s", e)
        group_index = {}

    # 3. Read habitat types
    habitat_types: dict = {}  # 0-based ID -> name
    if "EcospaceScenarioHabitat" in tables:
        try:
            hab_df = read_ewemdb_table(db_path, "EcospaceScenarioHabitat")
            hab_df = hab_df[hab_df["ScenarioID"] == scenario_id]
            for _, row in hab_df.iterrows():
                hid = int(row["HabitatID"]) - 1  # 1-based -> 0-based
                name = str(row.get("HabitatName", f"Habitat{hid}"))
                habitat_types[hid] = name
        except Exception as e:
            logger.warning("Failed to read EcospaceScenarioHabitat: %s", e)

    # 4. Build habitat_preference [n_groups, n_patches]
    habitat_preference = np.ones((n_groups, n_patches))
    if "EcospaceScenarioGroupHabitat" in tables and habitat_types:
        try:
            gh_df = read_ewemdb_table(db_path, "EcospaceScenarioGroupHabitat")
            gh_df = gh_df[gh_df["ScenarioID"] == scenario_id]

            group_hab_pref: dict = {}
            for _, row in gh_df.iterrows():
                gid = _group_of(group_index, row["GroupID"], n_groups)
                hid = int(row["HabitatID"]) - 1  # 0-based
                pref = float(row.get("Preference", 1.0))
                if gid is not None:
                    group_hab_pref.setdefault(gid, {})[hid] = pref

            if (
                grid.cell_metadata is not None
                and "habitat_type_id" in grid.cell_metadata.columns
            ):
                patch_hab_types = grid.cell_metadata["habitat_type_id"].values
            else:
                patch_hab_types = np.zeros(n_patches, dtype=int)

            for gid, hab_prefs in group_hab_pref.items():
                for p in range(n_patches):
                    hab_type = int(patch_hab_types[p])
                    if hab_type in hab_prefs:
                        habitat_preference[gid, p] = hab_prefs[hab_type]
        except Exception as e:
            logger.warning("Failed to read EcospaceScenarioGroupHabitat: %s", e)

    # 4b. Habitat capacity, as EwE sets it, on EwE's own grid
    if ewe_depth is not None:
        try:
            capacity_maps = _read_ewe_habitat_capacity(
                db_path,
                tables,
                scenario_id,
                scenario_row,
                ewe_depth,
                ewe_water_input,
                n_groups,
                group_index,
                ecopath_pb,
            )
            meta = grid.cell_metadata
            habitat_capacity = capacity_maps[
                :, meta["row"].to_numpy(), meta["col"].to_numpy()
            ]
        except (EwEDatabaseError, KeyError, ValueError, TypeError) as e:
            logger.warning(
                "Failed to read the habitat capacity: %s; capacity set to 1", e
            )
            habitat_capacity = np.ones((n_groups, n_patches))
    else:
        habitat_capacity = np.ones((n_groups, n_patches))

    # 5. Read group spatial params
    dispersal_rate = np.zeros(n_groups)
    advection_enabled = np.zeros(n_groups, dtype=bool)
    gravity_strength = np.zeros(n_groups)

    if "EcospaceScenarioGroup" in tables:
        try:
            grp_df = read_ewemdb_table(db_path, "EcospaceScenarioGroup")
            grp_df = grp_df[grp_df["ScenarioID"] == scenario_id]
            # the grid's default without CellLength (step 2)
            ewe_cell_length = float(scenario_row.get("CellLength", 1.0))
            for _, row in grp_df.iterrows():
                gid = _group_of(group_index, row["GroupID"], n_groups)
                if gid is not None:
                    dispersal_rate[gid] = _ewe_movement_rate(
                        float(row.get("Mvel", 0.0)),
                        ewe_cell_length,
                        _yes(row.get("IsMigratory"), False),
                    )
                    is_adv = row.get("IsAdvected", False)
                    if isinstance(is_adv, str):
                        is_adv = is_adv.lower() in ("yes", "true", "1")
                    elif isinstance(is_adv, (int, float)):
                        is_adv = bool(is_adv)
                    advection_enabled[gid] = is_adv
        except Exception as e:
            logger.warning("Failed to read EcospaceScenarioGroup: %s", e)

    # 6. Read fleet info
    fleet_info: Optional[pd.DataFrame] = None
    if "EcospaceScenarioFleet" in tables:
        try:
            fleet_df = read_ewemdb_table(db_path, "EcospaceScenarioFleet")
            fleet_df = fleet_df[fleet_df["ScenarioID"] == scenario_id]
            fleet_info = fleet_df
        except Exception as e:
            logger.warning("Failed to read EcospaceScenarioFleet: %s", e)

    # 7. Read capacity drivers
    capacity_drivers: Optional[pd.DataFrame] = None
    if "EcospaceScenarioCapacityDrivers" in tables:
        try:
            cap_df = read_ewemdb_table(db_path, "EcospaceScenarioCapacityDrivers")
            cap_df = cap_df[cap_df["ScenarioID"] == scenario_id]
            if len(cap_df) > 0:
                capacity_drivers = cap_df
        except Exception as e:
            logger.warning("Failed to read EcospaceScenarioCapacityDrivers: %s", e)

    # 7b. Read additional Ecospace tables (raw DataFrames, binary maps preserved)
    _optional_tables = {
        "driver_layers": "EcospaceScenarioDriverLayer",
        "migration_maps": "EcospaceScenarioGroupMigration",
        "monthly_maps": "EcospaceScenarioMonth",
        "weight_layers": "EcospaceScenarioWeightLayer",
        "data_connections": "EcospaceScenarioDataConnection",
        "disabled_connections": "EcospaceScenarioDataConnectionDisabled",
        "disabled_drivers": "EcospaceScenarioDriverDisabled",
        "habitat_fishery": "EcospaceScenarioHabitatFishery",
    }
    extra_fields: dict = {}
    for field_name, table_name in _optional_tables.items():
        if table_name in tables:
            try:
                df = read_ewemdb_table(db_path, table_name)
                df = df[df["ScenarioID"] == scenario_id]
                extra_fields[field_name] = df if len(df) > 0 else None
            except EwEDatabaseError:
                extra_fields[field_name] = None
        else:
            extra_fields[field_name] = None

    # 7c. Apply capacity driver weights to habitat_capacity
    # Capacity drivers link groups to environmental layers via weight layers.
    # When Target=0 (habitat capacity), the weight layer's scalar Weight value
    # is applied as a uniform multiplier across all patches for that group.
    # Binary LayerMap spatial data is preserved as raw bytes but not parsed here.
    weight_layers_df = extra_fields.get("weight_layers")
    if capacity_drivers is not None and weight_layers_df is not None:
        for _, row in capacity_drivers.iterrows():
            if int(row.get("Target", -1)) != 0:
                continue
            gid = _group_of(group_index, row["GroupID"], n_groups)
            layer_id = int(row.get("VarDBID", -1))
            if gid is None:
                continue
            # Find matching weight layers for this driver
            matching = weight_layers_df[weight_layers_df["LayerID"] == layer_id]
            for _, wl in matching.iterrows():
                weight = float(wl.get("Weight", 1.0))
                if weight != 1.0:
                    habitat_capacity[gid, :] *= weight
                    logger.debug(
                        "Capacity driver: group %d, layer %d, weight %.3f",
                        gid + 1,
                        layer_id,
                        weight,
                    )

    # 7d. Relative primary production (RelPPMap), stored for the water cells
    # like the capacity maps, 1 where the string has no value
    relative_pp_map = None
    if ewe_depth is not None and not _is_missing(scenario_row.get("RelPPMap")):
        try:
            rel = _ewe_map_from_string(
                scenario_row.get("RelPPMap"),
                ewe_depth.shape[0],
                ewe_depth.shape[1],
                fill=1.0,
                name="RelPPMap",
                water=ewe_water_input,
            )
            meta = grid.cell_metadata
            cells = rel[meta["row"].to_numpy(), meta["col"].to_numpy()]
            if cells.size and not np.all(cells == cells[0]):
                if relative_pp:
                    relative_pp_map = np.maximum(cells, 0.0)
                else:
                    logger.warning(
                        "Ecospace scenario %s stores a relative primary "
                        "production map that varies between cells (%.3g to "
                        "%.3g); it is not applied. Pass relative_pp=True to "
                        "read_ecospace to keep it.",
                        scenario_id,
                        float(cells.min()),
                        float(cells.max()),
                    )
        except (EwEDatabaseError, KeyError, ValueError, TypeError) as e:
            logger.warning("Failed to read the relative primary production map: %s", e)

    # 8. Build EcospaceParams
    ecospace = EcospaceParams(
        grid=grid,
        habitat_preference=habitat_preference,
        habitat_capacity=habitat_capacity,
        dispersal_rate=dispersal_rate,
        advection_enabled=advection_enabled,
        gravity_strength=gravity_strength,
        new_multi_stanza=_uses_new_multi_stanza(scenario_row.get("ModelType")),
        relative_pp=relative_pp_map,
    )

    return EcospaceReadResult(
        ecospace=ecospace,
        habitat_types=habitat_types,
        fleet_info=fleet_info,
        capacity_drivers=capacity_drivers,
        scenario_meta=scenario_meta,
        **extra_fields,
    )


_EWE_NULL_VALUE = -9999.0  # cCore.NULL_VALUE
# km per degree: cEcospaceDataStructures.DegreeToKm = c_sEquatorLength / 360
_EWE_DEGREE_KM = 40007.862917 / 360
_EWE_NUMBER = re.compile(r"\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$")


def _ewe_map_from_string(
    text,
    n_rows: int,
    n_cols: int,
    fill,
    dtype=float,
    name: str = "map",
    water: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Read an EwE map string into an ``(n_rows, n_cols)`` array.

    Follows EwE 6.7.144's ``cStringUtils.StringToArray``. A ``gzip:``
    prefix marks a base64 gzip string (EwE 6.7 saves maps compressed);
    quotes are dropped; rows are separated by ';' and values by ','. Row i
    (1-based) is read only when i < the number of ';'-pieces, so EwE's
    closing ';' matters. Cells the string does not cover, and empty
    values, keep ``fill``: the value EwE pre-filled. Boolean maps read "1"
    as True and any other value as False.

    With ``water`` (EwE's land layer, DepthInput > 0) a row's values go to
    its water cells only, in order; other cells keep ``fill``. EwE stores
    habitat and capacity maps that way.

    Numbers are read in single precision, as EwE holds them. A value that
    is not a plain decimal number (and "-", "_" or a "nan" spelling) is
    NULL_VALUE (-9999), as ``cStringUtils.ConvertToSingle`` returns when
    its parse fails; PyPath warns once per map. EwE's .NET parser accepts
    a few more forms, such as "(5)" for -5, which EwE never writes.

    Raises
    ------
    EwEDatabaseError
        On a compressed string that cannot be read; EwE then fails to load
        the scenario.
    """
    import zlib

    out = np.full((n_rows, n_cols), fill, dtype=dtype)
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return out
    try:
        if isinstance(text, (bytes, bytearray)):
            text = text.decode("utf-8-sig")
        text = str(text)
        if text.startswith("gzip:"):
            import base64
            import gzip

            text = gzip.decompress(base64.b64decode(text[5:])).decode("utf-8-sig")
    except (ValueError, OSError, EOFError, zlib.error) as e:
        raise EwEDatabaseError(f"{name}: cannot decode: {e}") from e
    lines = text.replace('"', "").split(";")
    n_null = 0
    for i in range(min(n_rows, len(lines) - 1)):
        values = lines[i].split(",")
        cols = range(n_cols) if water is None else np.flatnonzero(water[i])
        for j, token in zip(cols, values):
            if token == "":
                continue
            if dtype is bool:
                out[i, j] = token == "1"
                continue
            if _EWE_NUMBER.match(token):
                out[i, j] = float(np.float32(float(token)))
            else:
                out[i, j] = _EWE_NULL_VALUE
                n_null += 1
    if n_null:
        logger.warning(
            "%s: %d unreadable value(s) read as NULL (-9999), as EwE reads them.",
            name,
            n_null,
        )
    return out


def _ewe_depth_input(scenario_row, n_rows: int, n_cols: int) -> np.ndarray:
    """EwE's DepthInput: DepthMap read over a pre-fill of 1 (water)."""
    return _ewe_map_from_string(
        scenario_row.get("DepthMap"), n_rows, n_cols, fill=1.0, name="DepthMap"
    )


def _ewe_depth_map(
    scenario_row, n_rows: int, n_cols: int, depth_input: Optional[np.ndarray] = None
) -> np.ndarray:
    """EwE's Ecospace depth map for an EcospaceScenario row.

    EwE fills DepthInput with 1 (water) before reading DepthMap
    (``cEcospaceDataStructures.ReDimMapDims``), and reads ExclusionMap
    over all-False. ``cEcoSpace.UpdateDepthMap`` then sets the Depth the
    model uses: NULL_VALUE (-9999) where a cell is excluded or DepthInput
    is NULL_VALUE, else max(0, DepthInput). Water cells have Depth > 0.
    """
    if depth_input is None:
        depth_input = _ewe_depth_input(scenario_row, n_rows, n_cols)
    excluded = _ewe_map_from_string(
        scenario_row.get("ExclusionMap"),
        n_rows,
        n_cols,
        fill=False,
        dtype=bool,
        name="ExclusionMap",
    )
    depth = np.maximum(0.0, depth_input)
    depth[excluded | (depth_input == _EWE_NULL_VALUE)] = _EWE_NULL_VALUE
    return depth


_EWE_MIN_HABCAP = 1e-6  # cEcoSpace.MIN_HABCAP
_EWE_MIN_HABCAP_INPUT = 0.01  # cEcospaceDataStructures.MinHabCap (not stored)
_EWE_HABCAP_DIST_FAC = 0.4  # AdjustLowHabCapsThreaded DistFac
_EWE_CAPCAL_ENV = 1  # eEcospaceCapacityCalType.EnvResponses
_EWE_CAPCAL_HABITAT = 2  # eEcospaceCapacityCalType.Habitat


def _ewe_habcap_sweeps(mvel: float, pb: float, cell_length: float, max_dist: int):
    """Distance sweeps of EwE's low-capacity gradient for one group.

    ``CInt(Mvel / PB / (CellLength / 2))`` in single precision, at most
    ``max_dist``. A group whose PB is EwE's NULL (-9999, detritus) gets
    none. On an infinite or huge ratio (PB 0 or tiny) EwE throws an
    OverflowException that skips this group's adjustment and that of later
    groups in the same worker thread; PyPath gives this group no sweeps
    (infinite) or ``max_dist`` sweeps (huge).
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Every operand float32: NumPy 1.x turns float32 / int into float64.
        half_cell = np.float32(cell_length) / np.float32(2)
        v = np.float32(mvel) / np.float32(pb) / half_cell
    if not np.isfinite(v):
        return 0
    return max(0, min(int(round(float(v))), max_dist))  # CInt: half to even


def _ewe_adjust_low_habcap(cap, water, sweeps: int, gradient: bool) -> np.ndarray:
    """``cEcoSpace.AdjustLowHabCapsThreaded`` for one normalised Single map."""
    f32 = np.float32
    hab_min = max(f32(_EWE_MIN_HABCAP_INPUT), f32(_EWE_MIN_HABCAP))
    n_rows, n_cols = cap.shape
    max_dist = max(n_rows, n_cols)
    bad = water & (cap < hab_min)
    if not bad.any():
        return cap
    cap = cap.copy()
    cap[bad] = hab_min
    if not gradient:
        return cap
    dist = np.where(bad, max_dist, 0)
    low = [(int(i), int(j)) for i, j in zip(*np.nonzero(water & (cap <= hab_min)))]
    for _ in range(sweeps):
        changed = False
        # Row-major sweep that reuses this sweep's distances, as EwE's does.
        for i, j in low:
            d = max_dist
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < n_rows and 0 <= b < n_cols and water[a, b]:
                    d = min(d, dist[a, b] + 1)
            if d != dist[i, j]:
                dist[i, j] = d
                changed = True
        if not changed:  # a fixed point: the remaining sweeps change nothing
            break
    for i, j in low:
        # HabCapMin * Exp(-DistFac * DistMin): Single exponent, Double Exp,
        # stored as Single.
        e = np.exp(np.float64(f32(-_EWE_HABCAP_DIST_FAC) * f32(dist[i, j])))
        cap[i, j] = max(f32(np.float64(hab_min) * e), f32(_EWE_MIN_HABCAP))
    return cap


def _ewe_habitat_capacity(
    depth,
    capacity_input,
    cal_type,
    preference,
    habitat_share,
    mvel,
    pb,
    cell_length: float,
    gradient: bool = True,
    names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Habitat capacity maps as EwE 6.7.144's ``cEcoSpace.SetHabCap`` sets them.

    In single precision, as EwE computes. Leaves out environmental
    responses (``setHabCapFromMaps``) and the migration-map normalisation
    of migratory groups.

    Parameters
    ----------
    depth : (rows, cols) EwE Depth map; water cells have depth > 0.
    capacity_input : (groups, rows, cols) input capacity maps (HabCapInput).
    cal_type : (groups,) CapacityCalType bits (1 environment, 2 habitat).
    preference : (groups, habitats) EwE's PrefHab by habitat position
        (Sequence order); column 0 is also the all-habitats flag.
    habitat_share : (habitats, rows, cols) share of each habitat (PHabType).
    mvel, pb : (groups,) dispersal rate and Ecopath PB.
    cell_length : cell length (km).
    gradient : UseHabCapGradientCorrections.

    Returns
    -------
    (groups, rows, cols) capacity, 0 on land.
    """
    f32 = np.float32
    depth = np.asarray(depth, dtype=float)
    water = depth > 0
    capacity_input = np.asarray(capacity_input, dtype=f32)
    preference = np.asarray(preference, dtype=f32)
    share = np.asarray(habitat_share, dtype=f32)
    n_groups = capacity_input.shape[0]
    max_dist = max(depth.shape)
    zero = f32(0.0)
    out = np.zeros((n_groups,) + depth.shape)
    for g in range(n_groups):
        # setHabCapFromCapInputMap
        base = capacity_input[g]
        use_input = bool((base[water] > 0).any())
        cap = np.where(water, base if use_input else f32(1.0), zero)
        # setHabCapFromHabitat: habitats after the first, by position, summed
        # in order as EwE accumulates them
        if int(cal_type[g]) & _EWE_CAPCAL_HABITAT and preference[g, 0] == 0:
            habitat_sum = np.zeros(depth.shape, dtype=f32)
            for k in range(1, share.shape[0]):
                habitat_sum += preference[g, k] * share[k]
            cap = np.where(water, cap * habitat_sum, zero)
        # normalizeCapacityMap
        top = cap[water].max() if water.any() else zero
        if not top > 0:
            name = names[g] if names is not None else f"group {g + 1}"
            logger.warning(
                "Ecospace group %s has no habitat capacity in any water cell; "
                "its capacity is set to 1 (EwE divides by the zero maximum).",
                name,
            )
            out[g] = np.where(water, 1.0, 0.0)
            continue
        cap = np.where(water, np.maximum(cap / top, f32(_EWE_MIN_HABCAP)), zero)
        sweeps = _ewe_habcap_sweeps(mvel[g], pb[g], cell_length, max_dist)
        cap = _ewe_adjust_low_habcap(cap, water, sweeps, gradient)
        out[g] = np.where(water, np.maximum(cap, f32(_EWE_MIN_HABCAP)), zero)
    return out


def _ewe_movement_rate(mvel: float, cell_length: float, migratory: bool) -> float:
    """EwE's movement rate per year across a cell side (cEcoSpace's Mrate).

    ``Mvel / (3.14159 * CellLength)``, or ``Mvel / sqrt(CellLength)`` for a
    migratory group (cEcoSpace.vb:2432), in single precision. It is PyPath's
    ``dispersal_rate``: on EwE's grid, neighbours CellLength apart across a
    side of CellLength, diffusion exchanges ``rate x (B_p - B_q)`` per year.
    0 without a positive CellLength.
    """
    if not cell_length > 0:
        return 0.0
    mvel32, length32 = np.float32(mvel), np.float32(cell_length)
    if migratory:
        return float(mvel32 / np.sqrt(length32))
    return float(mvel32 / (np.float32(3.14159) * length32))


def _ewe_mvel_from_rate(rate: float, cell_length: float, migratory: bool) -> float:
    """The Mvel (km/yr) that ``_ewe_movement_rate`` reads back as ``rate``.

    For writers: an EcospaceParams' ``dispersal_rate`` is EwE's Mrate, so
    the Mvel stored with a CellLength must convert back to it. 0 without a
    positive CellLength.
    """
    if not cell_length > 0:
        return 0.0
    if migratory:
        return float(rate) * float(np.sqrt(cell_length))
    return float(rate) * 3.14159 * float(cell_length)


def _yes(value, default: bool) -> bool:
    """An EwE YESNO / integer flag, ``default`` when missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("yes", "true", "1", "-1")
    return bool(value)


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def _ecopath_groups_in_order(db_path: str, tables: Sequence[str]):
    """EcopathGroup rows in model order (Sequence), as EwE loads them."""
    if "EcopathGroup" not in tables:
        return None
    eg = read_ewemdb_table(db_path, "EcopathGroup")
    order = "Sequence" if "Sequence" in eg.columns else "GroupID"
    return eg.sort_values(order, kind="stable").reset_index(drop=True)


def _ecospace_group_index(
    db_path: str, tables: Sequence[str], scenario_id: int, n_groups: int
) -> Dict[int, Optional[int]]:
    """Model index (0 = the first Ecopath group) of each Ecospace GroupID.

    EwE puts an EcospaceScenarioGroup row at the position of its
    EcopathGroupID among the Ecopath groups in Sequence order
    (``cDBDataSource``), which is PyPath's model order. Ecospace GroupIDs
    run over the whole table, so a second scenario's start after the
    first's, and groups can be reordered after a scenario is made: GroupID
    - 1 is used only without EcopathGroup or EcopathGroupID. A group that
    maps beyond the model is None. See ``_group_of`` for the lookup.
    """
    if "EcospaceScenarioGroup" not in tables:
        return {}
    groups = read_ewemdb_table(db_path, "EcospaceScenarioGroup")
    groups = groups[groups["ScenarioID"] == scenario_id]
    ecopath = _ecopath_groups_in_order(db_path, tables)
    position = (
        {int(gid): k for k, gid in enumerate(ecopath["GroupID"])}
        if ecopath is not None
        else {}
    )
    index: Dict[int, Optional[int]] = {}
    for _, row in groups.iterrows():
        if _is_missing(row.get("GroupID")):
            continue
        gid = int(row["GroupID"])
        eid = row.get("EcopathGroupID")
        if not _is_missing(eid) and int(eid) in position:
            k = position[int(eid)]
        else:
            k = gid - 1
        if not 0 <= k < n_groups:
            logger.warning(
                "EcospaceScenarioGroup GroupID=%d maps beyond the %d model "
                "groups; skipped",
                gid,
                n_groups,
            )
            k = None
        index[gid] = k
    return index


def _group_of(group_index: Dict[int, Optional[int]], gid, n_groups: int):
    """Model index of an Ecospace GroupID, or None.

    GroupIDs listed for the scenario map as ``_ecospace_group_index`` found;
    others (no EcospaceScenarioGroup row) fall back to GroupID - 1.
    """
    if _is_missing(gid):
        return None
    gid = int(gid)
    if gid in group_index:
        return group_index[gid]
    return gid - 1 if 0 <= gid - 1 < n_groups else None


def _read_ewe_habitat_capacity(
    db_path: str,
    tables: Sequence[str],
    scenario_id: int,
    scenario_row,
    depth: np.ndarray,
    water_input: np.ndarray,
    n_groups: int,
    group_index: Dict[int, Optional[int]],
    ecopath_pb: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Read an Ecospace scenario's capacity inputs and compute EwE's HabCap.

    Inputs as ``cDBDataSource`` loads them: CapacityMap and HabitatMap
    stored for water cells (``water_input``: DepthInput > 0), habitats in
    Sequence order, preferences per (group, habitat), CapacityCalType
    defaulting to Habitat. Groups are placed by ``group_index``
    (``_ecospace_group_index``). A detritus group's PB stays EwE's NULL,
    as EwE's Ecopath leaves it. Returns ``(n_groups, rows, cols)`` maps.
    """
    n_rows, n_cols = depth.shape

    def _table(name):
        if name not in tables:
            return None
        df = read_ewemdb_table(db_path, name)
        if "ScenarioID" in df.columns:
            df = df[df["ScenarioID"] == scenario_id]
        return df

    capacity_input = np.ones((n_groups, n_rows, n_cols))
    cal_type = np.full(n_groups, _EWE_CAPCAL_HABITAT, dtype=int)
    mvel = np.zeros(n_groups)
    migratory = np.zeros(n_groups, dtype=bool)
    groups = _table("EcospaceScenarioGroup")
    if groups is not None:
        for _, row in groups.iterrows():
            g = _group_of(group_index, row.get("GroupID"), n_groups)
            if g is None:
                continue
            mvel[g] = float(row.get("Mvel", 0.0))
            cct = row.get("CapacityCalType")
            if not _is_missing(cct):
                cal_type[g] = int(cct)
            migratory[g] = _yes(row.get("IsMigratory"), False)
            capacity_input[g] = _ewe_map_from_string(
                row.get("CapacityMap"),
                n_rows,
                n_cols,
                fill=1.0,
                name=f"CapacityMap of group {g + 1}",
                water=water_input,
            )

    # Ecopath names, types and PB, in model order
    names = [f"group {g + 1}" for g in range(n_groups)]
    detritus = np.zeros(n_groups, dtype=bool)
    input_pb = np.full(n_groups, _EWE_NULL_VALUE)
    ecopath = _ecopath_groups_in_order(db_path, tables)
    if ecopath is not None:
        for k, row in ecopath.head(n_groups).iterrows():
            if not _is_missing(row.get("GroupName")):
                names[k] = str(row["GroupName"]).strip()
            detritus[k] = not _is_missing(row.get("Type")) and int(row["Type"]) == 2
            value = row.get("ProdBiom")
            if not _is_missing(value) and float(value) != _EWE_NULL_VALUE:
                input_pb[k] = float(value)
    if ecopath_pb is not None:
        pb = np.asarray(ecopath_pb, dtype=float).copy()
    else:
        pb = input_pb
        for g in np.flatnonzero((pb == _EWE_NULL_VALUE) & ~detritus):
            logger.warning(
                "Ecospace group %s has no input PB; its habitat-capacity "
                "gradient gets no distance sweeps. Pass the balanced PB "
                "as ecopath_pb to follow EwE.",
                names[g],
            )
    pb[detritus] = _EWE_NULL_VALUE  # EwE's Ecopath leaves detritus PB at NULL

    # Habitats in Sequence order, their shares, and the preferences
    habitats = _table("EcospaceScenarioHabitat")
    habitat_share = np.zeros((1, n_rows, n_cols))
    position = {}
    if habitats is not None and len(habitats) > 0:
        if "Sequence" in habitats.columns:
            habitats = habitats.sort_values("Sequence", kind="stable")
        habitat_share = np.zeros((len(habitats), n_rows, n_cols))
        for k, (_, row) in enumerate(habitats.iterrows()):
            if _is_missing(row.get("HabitatID")):
                continue
            position[int(row["HabitatID"])] = k
            habitat_share[k] = _ewe_map_from_string(
                row.get("HabitatMap"),
                n_rows,
                n_cols,
                fill=0.0,
                name=f"HabitatMap of habitat {int(row['HabitatID'])}",
                water=water_input,
            )
    preference = np.zeros((n_groups, habitat_share.shape[0]))
    preference[:, 0] = 1.0  # all habitats, until a preference says otherwise
    prefs = _table("EcospaceScenarioGroupHabitat")
    if prefs is not None:
        for _, row in prefs.iterrows():
            if _is_missing(row.get("HabitatID")):
                continue
            g = _group_of(group_index, row.get("GroupID"), n_groups)
            k = position.get(int(row["HabitatID"]))
            if g is None or k is None:
                continue
            value = row.get("Preference", 1.0)
            preference[g, 0] = 0.0
            preference[g, k] = 1.0 if _is_missing(value) else float(value)

    # What the reader leaves out
    drivers = _table("EcospaceScenarioCapacityDrivers")
    driven = set()
    if drivers is not None:
        for _, row in drivers.iterrows():
            target = row.get("Target", 0)
            if not _is_missing(target) and int(target) != 0:
                continue
            g = _group_of(group_index, row.get("GroupID"), n_groups)
            if g is not None:
                driven.add(g)
    for g in range(n_groups):
        if cal_type[g] & _EWE_CAPCAL_ENV and g in driven:
            logger.warning(
                "Ecospace group %s: capacity environmental responses are not "
                "applied to the habitat capacity read from EwE.",
                names[g],
            )
        if migratory[g]:
            logger.warning(
                "Ecospace group %s is migratory: its habitat capacity is "
                "normalised as a resident group's (migration maps are not read).",
                names[g],
            )

    return _ewe_habitat_capacity(
        depth,
        capacity_input,
        cal_type,
        preference,
        habitat_share,
        mvel,
        pb,
        float(scenario_row.get("CellLength", 1.0)),
        gradient=_yes(scenario_row.get("UseHabCapGradientCorrections"), True),
        names=names,
    )


def _build_fallback_grid(
    n_rows: int,
    n_cols: int,
    cell_length: float,
    min_lon: float = 0.0,
    min_lat: float = 0.0,
    depth: Optional[np.ndarray] = None,
    corner: str = "north_west",
    geometry: bool = False,
    placement: str = "ewe",
) -> "EcospaceGrid":
    """Build a regular raster grid from EwE scenario dimensions.

    Creates square cells in a row-major layout. With ``depth`` (an
    ``(n_rows, n_cols)`` EwE depth map, see ``_ewe_depth_map``) only the
    water cells, depth > 0, become patches, numbered in row order;
    without it every cell is water. Adjacency uses rook neighborhood
    (shared edges, no diagonals) between patches. Areas are
    ``cell_length``² km² and edges ``cell_length`` km.

    Centroids are (lon, lat) in degrees, placed as EwE's basemap places
    cells (cEcospaceBasemap.RowToLat / ColToLon): ``min_lat`` / ``min_lon``
    (EcospaceScenario.MinLat / MinLon) are the top-left (NW) corner, row 0
    is the northern row, and a cell is ``cell_length / DegreeToKm`` degrees
    on each side (cEcospaceDataStructures.ToCellSize). EwE takes map units
    as meters when AssumeSquareCells is set; PyPath's grid is in degrees,
    so the corner is read as degrees either way.

    ``corner="south_west"`` reads ``min_lat`` / ``min_lon`` as the grid's
    south-west corner instead, as some databases store them (the Black Sea
    EwE-F test case): the grid then lies ``n_rows`` cells further north.
    Cells, links, areas and distances are the same either way.

    With ``geometry`` the cells' squares are kept as polygons (longitude,
    latitude), for maps; it needs geopandas and shapely.

    ``placement="ground"`` puts the cells where they lie on the ground when
    they are ``cell_length`` km on each side: a degree of longitude is
    shorter than one of latitude, so a column is ``cell_length /
    (DegreeToKm x cos(latitude))`` degrees wide, at the latitude of the
    grid's middle row. EwE's placement (the default) takes a cell as the
    same number of degrees each way, which draws a grid of km cells too
    narrow east to west: by cos(latitude), 0.57 at 55 N. Only the position
    changes. The distances a run reads are carried on the grid as they are
    under EwE's placement (``edge_distances``, bit for bit, and
    ``centroid_km``, the same plane in km), so a run on either placement
    is the same run.

    One helper that no run reads does differ:
    ``pypath.spatial.build_distance_matrix(method="haversine")`` (and
    ``find_k_nearest_neighbors``, which uses it) measures great circles
    between the centroids of a grid without ``centroid_km``, and returns
    the carried plane for one with it. Under EwE's placement it therefore
    gives the squeezed map's distances (a 10 km cell's east neighbour at
    5.6 km at 55 N), under the ground placement the cell's own 10 km.
    """
    import scipy.sparse

    from pypath.spatial.ecospace_params import EcospaceGrid

    if corner not in ("north_west", "south_west"):
        raise ValueError(
            f"corner must be 'north_west' (EwE) or 'south_west', got {corner!r}"
        )
    if placement not in ("ewe", "ground"):
        raise ValueError(f"placement must be 'ewe' or 'ground', got {placement!r}")

    if depth is None:
        water = np.ones((n_rows, n_cols), dtype=bool)
    else:
        water = np.asarray(depth) > 0
    rows_arr, cols_arr = np.nonzero(water)  # row-major order
    n_patches = len(rows_arr)
    patch_of = np.full((n_rows, n_cols), -1, dtype=int)
    patch_of[rows_arr, cols_arr] = np.arange(n_patches)
    cell_area = cell_length**2

    # Patch IDs, areas
    patch_ids = np.arange(n_patches)
    patch_areas = np.full(n_patches, cell_area)

    # Centroids in degrees from the top-left corner, rows running south
    cell_size = cell_length / _EWE_DEGREE_KM
    top_lat = min_lat if corner == "north_west" else min_lat + n_rows * cell_size
    lon = min_lon + (cols_arr + 0.5) * cell_size
    lat = top_lat - (rows_arr + 0.5) * cell_size
    centroids = np.column_stack([lon, lat])

    # Rook adjacency and edge lengths
    row_idx = []
    col_idx = []
    edge_lengths = {}
    for p, (r, c) in enumerate(zip(rows_arr, cols_arr)):
        # Right and below neighbours, when they are water
        for rr, cc in ((r, c + 1), (r + 1, c)):
            if rr < n_rows and cc < n_cols and water[rr, cc]:
                q = int(patch_of[rr, cc])
                row_idx.extend([p, q])
                col_idx.extend([q, p])
                edge_lengths[(min(p, q), max(p, q))] = cell_length

    data = np.ones(len(row_idx), dtype=int)
    adjacency = scipy.sparse.csr_matrix(
        (data, (row_idx, col_idx)), shape=(n_patches, n_patches)
    )

    # Where the cells lie on the ground: the columns spread by 1 / cos of the
    # grid's middle latitude. The distances are kept as EwE's placement gives
    # them: each neighbour pair's with the arithmetic the dispersal uses for a
    # grid without them (pypath.spatial.dispersal._edge_distances), and the
    # plane the fishing and connectivity distances are taken on.
    half_lon = cell_size / 2.0
    centroid_km = edge_distances = None
    if placement == "ground":
        ewe_centroids = centroids
        mid_lat = top_lat - n_rows * cell_size / 2.0
        stretch = 1.0 / np.cos(np.radians(mid_lat))
        centroids = np.column_stack(
            [min_lon + (cols_arr + 0.5) * cell_size * stretch, lat]
        )
        half_lon = cell_size * stretch / 2.0
        centroid_km = ewe_centroids * 111.0
        edge_distances = {}
        if edge_lengths:
            pairs = np.array(list(edge_lengths), dtype=int)
            delta = ewe_centroids[pairs[:, 0]] - ewe_centroids[pairs[:, 1]]
            lengths = np.sqrt((delta * delta).sum(axis=1)) * 111.0
            for (a, b), km in zip(pairs, lengths):
                edge_distances[(int(a), int(b))] = float(km)
                edge_distances[(int(b), int(a))] = float(km)

    # Cell metadata for round-tripping
    meta = pd.DataFrame(
        {
            "row": rows_arr,
            "col": cols_arr,
            "depth": (
                np.zeros(n_patches)
                if depth is None
                else np.asarray(depth, dtype=float)[rows_arr, cols_arr]
            ),
            "habitat_type_id": np.zeros(n_patches, dtype=int),
        }
    )

    geo = None
    if geometry:
        try:
            import geopandas as gpd
            from shapely.geometry import box
        except ImportError as e:
            raise ImportError(
                "geometry=True needs geopandas and shapely: pip install "
                "geopandas shapely"
            ) from e
        half = cell_size / 2.0
        geo = gpd.GeoDataFrame(
            {"id": patch_ids},
            geometry=[
                box(x - half_lon, y - half, x + half_lon, y + half)
                for x, y in centroids
            ],
            crs="EPSG:4326",
        )

    return EcospaceGrid(
        n_patches=n_patches,
        patch_ids=patch_ids,
        patch_areas=patch_areas,
        patch_centroids=centroids,
        adjacency_matrix=adjacency,
        edge_lengths=edge_lengths,
        geometry=geo,
        cell_metadata=meta,
        centroid_km=centroid_km,
        edge_distances=edge_distances,
    )


def _twelve_months(value: Any) -> Tuple[bool, ...]:
    """Twelve marks of a year's months, as a table holds them: a string of
    0 and 1, January first. A CSV table gives such a string back as a number,
    without its leading zeros; a month the string does not reach is 0."""
    if _is_missing(value):
        text = ""
    elif isinstance(value, (int, np.integer)) or (
        isinstance(value, (float, np.floating)) and float(value).is_integer()
    ):
        text = str(int(value)).zfill(12)
    else:
        text = str(value).strip()
    return tuple(text[i : i + 1] == "1" for i in range(12))


def _column(table: pd.DataFrame, name: str) -> Optional[str]:
    """The table's column of that name, whatever its case."""
    return next((c for c in table.columns if str(c).lower() == name.lower()), None)


def read_mpa_config(
    db_path: str,
    n_patches: int,
    fleet_ids: list[int],
    scenario_id: int = 1,
) -> "MPAConfig":
    """Read the protected areas of an Ecospace scenario.

    From a database of EwE, an area becomes a zone as follows.

    - Its patches are the water cells of its map (``MPAMap``), on the grid
      ``read_ecospace`` builds from the same scenario: the cells with depth
      above 0 that the model does not exclude, numbered along the rows.
    - EwE keeps twelve marks for an area, 1 for a month of the year in which
      it is open to fishing (``MPAmonth``). The zone is in force in the
      others (``active_months``; None when that is all twelve).
    - A row of ``EcospaceScenarioMPAFishery`` lets a fleet fish in an area.
      The zone excludes the fleets that have none (``excluded_fleets``; None
      when that is every fleet).

    From a bundle PyPath exported (``export_model_to_ewe(mpa_config=)``) the
    zones are read back as they were written.

    Parameters
    ----------
    db_path : str
        Path to the database file.
    n_patches : int
        Number of patches of the grid the zones are for.
    fleet_ids : list[int]
        The fleets' EcopathFleet.FleetID values, in the model's fleet order.
    scenario_id : int
        ScenarioID of the Ecospace scenario (default 1).

    Returns
    -------
    MPAConfig
        Its zones in the order of the areas' Sequence. Empty for a scenario
        without protected areas.

    Raises
    ------
    EwEDatabaseError
        If the database cannot be read, or lacks what its areas refer to.
    ValueError
        If ``n_patches`` is not the number of water cells of the scenario's
        grid (an area of EwE is cells of that grid, and has no place on
        another), or a zone names a patch the grid does not have.
    """
    from pypath.spatial.mpa import MPAConfig, MPAZone

    tables = list_ewemdb_tables(db_path)
    if "EcospaceScenarioMPA" not in tables:
        return MPAConfig(zones=[])

    def of_scenario(table: pd.DataFrame) -> pd.DataFrame:
        if "ScenarioID" not in table.columns:
            return table
        ids = pd.to_numeric(table["ScenarioID"], errors="coerce")
        return table[ids == scenario_id]

    mpa_df = of_scenario(read_ewemdb_table(db_path, "EcospaceScenarioMPA"))
    if len(mpa_df) == 0:
        return MPAConfig(zones=[])
    if "Sequence" in mpa_df.columns:
        mpa_df = mpa_df.sort_values("Sequence", kind="stable")
    name_col = _column(mpa_df, "MPAname")
    fishery = (
        of_scenario(read_ewemdb_table(db_path, "EcospaceScenarioMPAFishery"))
        if "EcospaceScenarioMPAFishery" in tables
        else pd.DataFrame(columns=["MPAID", "FleetID"])
    )
    fleet_ids = [int(fid) for fid in fleet_ids]

    def name_of(row: pd.Series) -> str:
        if name_col is None or _is_missing(row[name_col]):
            return f"MPA{int(row['MPAID'])}"
        return str(row[name_col])

    def checked(patches: List[int], name: str) -> List[int]:
        outside = [p for p in patches if not 0 <= p < n_patches]
        if outside:
            raise ValueError(
                f"MPA '{name}' has patch {outside[0]}; the grid has {n_patches} patches"
            )
        return patches

    map_col = _column(mpa_df, "MPAMap")
    if map_col is None:
        # A bundle of PyPath's: the zones as write_mpa wrote them
        if "Patches" not in mpa_df.columns:
            raise EwEDatabaseError(
                "EcospaceScenarioMPA has neither EwE's MPAMap nor the Patches "
                "PyPath writes: the PyPath that exported it did not write the "
                "zones' patches"
            )
        zones = []
        for _, row in mpa_df.iterrows():
            mpa_id = int(row["MPAID"])
            excluded: Optional[List[int]] = None
            if not _as_bool(row.get("NoTake")):
                rows = fishery[pd.to_numeric(fishery["MPAID"]) == mpa_id]
                excluded = sorted(
                    int(r["FleetID"]) - 1
                    for _, r in rows.iterrows()
                    if _as_bool(r.get("Excluded"))
                )
            months = row.get("ActiveMonths")
            start = pd.to_numeric(row.get("StartMonth"), errors="coerce")
            end = pd.to_numeric(row.get("EndMonth"), errors="coerce")
            bonus = pd.to_numeric(row.get("CapacityBonus"), errors="coerce")
            patches = (
                []
                if _is_missing(row["Patches"])
                else [int(float(p)) for p in str(row["Patches"]).split()]
            )
            zones.append(
                MPAZone(
                    mpa_id=mpa_id,
                    name=name_of(row),
                    patches=checked(patches, name_of(row)),
                    start_month=0 if pd.isna(start) else int(start),
                    end_month=None if pd.isna(end) else int(end),
                    excluded_fleets=excluded,
                    capacity_bonus=1.0 if pd.isna(bonus) else float(bonus),
                    active_months=(
                        None if _is_missing(months) else _twelve_months(months)
                    ),
                )
            )
        return MPAConfig(zones=zones)

    # A database of EwE. The grid, as read_ecospace builds it
    scenarios = of_scenario(read_ewemdb_table(db_path, "EcospaceScenario"))
    if len(scenarios) == 0:
        raise EwEDatabaseError(
            f"Ecospace scenario {scenario_id} has protected areas but no row "
            "in EcospaceScenario"
        )
    scenario_row = scenarios.iloc[0]
    n_rows = int(scenario_row.get("Inrow", 1))
    n_cols = int(scenario_row.get("Incol", 1))
    depth_input = _ewe_depth_input(scenario_row, n_rows, n_cols)
    water = _ewe_depth_map(scenario_row, n_rows, n_cols, depth_input) > 0
    if int(water.sum()) != int(n_patches):
        raise ValueError(
            f"Ecospace scenario {scenario_id} has {int(water.sum())} water cells "
            f"and n_patches is {n_patches}: a protected area of EwE is cells of "
            "the scenario's own grid, the one read_ecospace builds without "
            "grid="
        )
    patch_of_cell = np.full(water.shape, -1)
    patch_of_cell[water] = np.arange(int(water.sum()))  # along the rows

    # A fishery row names the fleet by its id in the Ecospace scenario
    ecopath_fleet: Dict[int, int] = {}
    if len(fishery) > 0:
        if "EcospaceScenarioFleet" not in tables:
            raise EwEDatabaseError(
                "EcospaceScenarioMPAFishery names fleets of EcospaceScenarioFleet, "
                "which the database does not have"
            )
        fleets = of_scenario(read_ewemdb_table(db_path, "EcospaceScenarioFleet"))
        ecopath_fleet = {
            int(row["FleetID"]): int(row["EcopathFleetID"])
            for _, row in fleets.iterrows()
        }

    month_col = _column(mpa_df, "MPAmonth")
    zones = []
    for _, row in mpa_df.iterrows():
        mpa_id = int(row["MPAID"])
        name = name_of(row)
        cells = _ewe_map_from_string(
            row[map_col],
            n_rows,
            n_cols,
            fill=False,
            dtype=bool,
            name=f"MPAMap of {name}",
            water=depth_input > 0,
        )
        rows = fishery[pd.to_numeric(fishery["MPAID"], errors="coerce") == mpa_id]
        may_fish = {
            ecopath_fleet.get(int(fleet_id))
            for fleet_id in pd.to_numeric(rows["FleetID"], errors="coerce").dropna()
        }
        excluded = [place for place, fid in enumerate(fleet_ids) if fid not in may_fish]
        closed = tuple(
            not is_open
            for is_open in _twelve_months(None if month_col is None else row[month_col])
        )
        zones.append(
            MPAZone(
                mpa_id=mpa_id,
                name=name,
                patches=[int(p) for p in patch_of_cell[cells & water]],
                excluded_fleets=None if len(excluded) == len(fleet_ids) else excluded,
                active_months=None if all(closed) else closed,
            )
        )

    return MPAConfig(zones=zones)


def _as_bool(value: Any) -> bool:
    """A yes/no cell: a bool, a number, or the word a CSV table holds."""
    if _is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("yes", "true", "1")
    return bool(value)


# ---------------------------------------------------------------------------
# Taxonomy reader
# ---------------------------------------------------------------------------

# Column name -> key mapping for TaxonomyRecord construction
_TAXON_EXTERNAL_KEYS = {
    "CodeAphia": "aphia_id",
    "CodeFB": "fishbase_code",
    "CodeSLB": "sealifebase_code",
    "CodeOBIS": "obis_code",
    "CodeSAUP": "saup_code",
    "CodeFAO": "fao_code",
    "CodeAquaMaps": "aquamaps_code",
    "CodeLCID": "lsid",
}

_TAXON_TRAITS = {
    "Winf": "winf",
    "vbgfK": "vbgf_k",
    "MeanWeight": "mean_weight",
    "MeanLength": "mean_length",
    "MaxLength": "max_length",
    "MeanLifeSpan": "mean_lifespan",
    "VulnerabiltyIndex": "vulnerability_index",
}

_TAXON_METADATA = {
    "EcologyType": "ecology_type",
    "OrganismType": "organism_type",
    "Exploited": "exploited",
    "ConservationStatus": "conservation_status",
    "OccurrenceStatus": "occurrence_status",
    "ExploitationStatus": "exploitation_status",
    "LastUpdated": "last_updated",
}


def _sentinel_to_none(value, sentinel=-9999):
    """Convert EwE sentinel values to None."""
    if isinstance(value, (int, float)) and value == sentinel:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _none_to_sentinel(value, sql_type, sentinel=-9999):
    """Convert None back to EwE sentinel for writing."""
    if value is None:
        return "" if sql_type == "TEXT" else sentinel
    return value


def read_taxonomy(db_path: str) -> TaxonomyData:
    """Read taxonomy tables from an EwE database.

    Parameters
    ----------
    db_path : str
        Path to the .eweaccdb database file.

    Returns
    -------
    TaxonomyData
        Taxonomy records, group assignments, and stanza assignments.
        Empty defaults if tables are missing.
    """
    try:
        tables = list_ewemdb_tables(db_path)
    except Exception:
        return TaxonomyData(
            taxa=[],
            group_assignments=pd.DataFrame(
                columns=["TaxonID", "EcopathGroupID", "Proportion", "PropCatch"]
            ),
            stanza_assignments=pd.DataFrame(columns=["TaxonID", "StanzaID"]),
        )

    # Read EcopathTaxon
    taxa = []
    if "EcopathTaxon" in tables:
        try:
            df = read_ewemdb_table(db_path, "EcopathTaxon")
            for _, row in df.iterrows():
                genus = str(row.get("GenusName", "") or "").strip()
                species = str(row.get("SpeciesName", "") or "").strip()
                sci_name = f"{genus} {species}".strip()

                taxonomy = {
                    "class_name": str(row.get("ClassName", "") or "").strip(),
                    "order_name": str(row.get("OrderName", "") or "").strip(),
                    "family_name": str(row.get("FamilyName", "") or "").strip(),
                    "genus_name": genus,
                    "species_name": species,
                }

                external_keys = {}
                for col, key in _TAXON_EXTERNAL_KEYS.items():
                    val = row.get(col)
                    external_keys[key] = _sentinel_to_none(val)

                traits = {}
                for col, key in _TAXON_TRAITS.items():
                    val = row.get(col)
                    traits[key] = _sentinel_to_none(val)

                metadata = {}
                for col, key in _TAXON_METADATA.items():
                    val = row.get(col)
                    metadata[key] = _sentinel_to_none(val)

                taxa.append(
                    TaxonomyRecord(
                        taxon_id=int(row["TaxonID"]),
                        scientific_name=sci_name,
                        common_name=str(row.get("CommonName", "") or "").strip(),
                        taxonomy=taxonomy,
                        external_keys=external_keys,
                        traits=traits,
                        metadata=metadata,
                        source_name=str(row.get("SourceName", "") or "").strip(),
                        source_key=str(row.get("SourceKey", "") or "").strip(),
                    )
                )
        except Exception as e:
            logger.warning("Failed to read EcopathTaxon: %s", e)

    # Read EcopathGroupTaxon
    group_cols = ["TaxonID", "EcopathGroupID", "Proportion", "PropCatch"]
    if "EcopathGroupTaxon" in tables:
        try:
            group_assignments = read_ewemdb_table(db_path, "EcopathGroupTaxon")
        except Exception:
            group_assignments = pd.DataFrame(columns=group_cols)
    else:
        group_assignments = pd.DataFrame(columns=group_cols)

    # Read EcopathStanzaTaxon
    stanza_cols = ["TaxonID", "StanzaID"]
    if "EcopathStanzaTaxon" in tables:
        try:
            stanza_assignments = read_ewemdb_table(db_path, "EcopathStanzaTaxon")
        except Exception:
            stanza_assignments = pd.DataFrame(columns=stanza_cols)
    else:
        stanza_assignments = pd.DataFrame(columns=stanza_cols)

    return TaxonomyData(
        taxa=taxa,
        group_assignments=group_assignments,
        stanza_assignments=stanza_assignments,
    )


def read_value_chain(db_path: str) -> ValueChainData | None:
    """Read value chain economics tables from an EwE database.

    Parameters
    ----------
    db_path : str
        Path to the EwE database file.

    Returns
    -------
    ValueChainData or None
        Populated dataclass if value chain tables exist, None otherwise.
    """
    # Check if cOOPStorable exists (sentinel for value chain data)
    try:
        oop_df = read_ewemdb_table(db_path, "cOOPStorable")
        if oop_df is None or len(oop_df) == 0:
            return None
    except (EwEDatabaseError, Exception):
        return None

    fields: dict[str, pd.DataFrame | None] = {}
    for attr_name, table_name in _VALUE_CHAIN_TABLES.items():
        candidates = [table_name]
        legacy_name = _VALUE_CHAIN_TABLE_ALIASES.get(table_name)
        if legacy_name is not None:
            candidates.append(legacy_name)

        value_df: pd.DataFrame | None = None
        for candidate in candidates:
            try:
                df = read_ewemdb_table(db_path, candidate)
                if df is not None and len(df) > 0:
                    value_df = df
                break
            except (EwEDatabaseError, Exception):
                continue

        fields[attr_name] = value_df

    return ValueChainData(**fields)


def _sample_columns(
    table: pd.DataFrame,
    name: str,
    keys: Sequence[str],
    column: str,
    sample_ids: Sequence[int],
) -> Dict[Any, np.ndarray]:
    """One column of a sample table, as an array over the samples for each
    key (a group, a diet link, a catch).

    A sample without a row for a key has EwE's -9999 there, "not given": EwE
    writes a diet link's row only where the diet is above 0, and where a
    sample gives nothing the model keeps its own value.
    """
    missing = [c for c in ("SampleID", *keys, column) if c not in table.columns]
    if missing:
        raise EwEDatabaseError(f"{name} has no {missing[0]} column")
    rows = table[["SampleID", *keys, column]].apply(pd.to_numeric, errors="coerce")
    rows = rows.dropna(subset=["SampleID", *keys])
    rows = rows[rows["SampleID"].isin(sample_ids)]
    # as EwE reads them: a later row of the same sample and key replaces
    rows = rows.drop_duplicates(subset=["SampleID", *keys], keep="last")
    if len(rows) == 0:
        return {}
    wide = rows.pivot(index="SampleID", columns=list(keys), values=column)
    wide = wide.reindex(sample_ids).fillna(float(EWE_MISSING))
    return {key: wide[key].to_numpy(dtype=float) for key in wide.columns}


def read_ewe_samples(
    filepath: Union[str, Path],
    sample_id: Optional[int] = None,
) -> SampleContainer:
    """Read the samples EwE's Ecosampler recorded in a database.

    A sample of EwE is one whole set of Ecopath inputs that balanced: a row
    of ``EcopathSample``, and under its SampleID a row for each group
    (``EcopathGroupSample``), each diet link (``EcopathDietCompSample``) and
    each catch (``EcopathGroupCatchSample``). The samples come back as one
    container with a replicate for each, ready for ``run_ensemble_rpath``.

    Parameters
    ----------
    filepath : str or Path
        Path to the EwE database file (.eweaccdb or .ewemdb).
    sample_id : int, optional
        The SampleID of one sample to read. By default every sample is.

    Returns
    -------
    SampleContainer
        A replicate for each sample, in the order of their SampleID, which
        ``sample_ids`` lists. With ``sample_id``, that sample alone, as one
        replicate.

        - A group has its biomass, P/B, Q/B and EE, and its biomass
          accumulation rate (``ba_rate_samples``) where the table has one.
        - A catch has the landings (``catch_samples``) and the discards
          (``discard_samples``).
        - A value is as EwE recorded it. -9999 marks what the sample does
          not give: a parameter that is not an input of the model, or a
          diet link the sample has no row for. ``run_ensemble_rpath`` then
          keeps the model's own.
        - Rows of a sample that ``EcopathSample`` does not list, and of a
          group or fleet the model does not have, are left out, as EwE
          leaves them.

    Raises
    ------
    EwEDatabaseError
        If the database cannot be read, has no samples, or a sample table
        lacks a column.
    ValueError
        If ``sample_id`` is not a sample of the database.

    Notes
    -----
    Before, every sample came as a container of its own, in a dictionary by
    SampleID. ``read_ewe_samples(path, sample_id=k)`` still gives one.

    Examples
    --------
    >>> samples = read_ewe_samples("model.eweaccdb")
    >>> print(samples.n_replicates, samples.sample_ids[:3])
    >>> result = run_ensemble_rpath(params, samples)
    """
    from pypath.core.sampling import (
        EcopathDietCompSample,
        EcopathGroupCatchSample,
        EcopathGroupSample,
        SampleContainer,
    )

    db_path = str(Path(filepath).resolve())
    tables = list_ewemdb_tables(db_path)

    if not any("Sample" in t for t in tables):
        raise EwEDatabaseError(f"No sample tables found in {db_path}")
    if "EcopathSample" not in tables:
        raise EwEDatabaseError("EcopathSample table not found")
    sample_meta_df = read_ewemdb_table(db_path, "EcopathSample")
    if sample_meta_df is None or len(sample_meta_df) == 0:
        raise EwEDatabaseError("EcopathSample table is empty")
    if "SampleID" not in sample_meta_df.columns:
        raise EwEDatabaseError("EcopathSample has no SampleID column")
    listed = pd.to_numeric(sample_meta_df["SampleID"], errors="coerce").dropna()
    sample_ids = sorted({int(i) for i in listed})
    if sample_id is not None:
        if int(sample_id) not in sample_ids:
            raise ValueError(f"Sample ID {sample_id} not found in database")
        sample_ids = [int(sample_id)]

    def names(table: str, id_column: str, name_column: str) -> Dict[int, str]:
        if table not in tables:
            return {}
        frame = read_ewemdb_table(db_path, table)
        return {
            int(row[id_column]): str(row[name_column]) for _, row in frame.iterrows()
        }

    group_names = names("EcopathGroup", "GroupID", "GroupName")
    fleet_names = names("EcopathFleet", "FleetID", "FleetName")
    left_out: List[str] = []

    def named(key, lookups) -> Optional[tuple]:
        """The names of a key's ids, or None (and a note) for an unknown id."""
        ids = key if isinstance(key, tuple) else (key,)
        found = tuple(lookup.get(int(i)) for i, lookup in zip(ids, lookups))
        if None in found:
            left_out.append("/".join(str(int(i)) for i in ids))
            return None
        return found

    container = SampleContainer(
        n_replicates=len(sample_ids), sample_ids=list(sample_ids)
    )

    if "EcopathGroupSample" in tables:
        name = "EcopathGroupSample"
        table = read_ewemdb_table(db_path, name)
        columns = {
            column: _sample_columns(table, name, ["GroupID"], column, sample_ids)
            for column in ("Biomass", "ProdBiom", "ConsBiom", "EcoEfficiency")
        }
        rates = (
            _sample_columns(table, name, ["GroupID"], "BiomAccRate", sample_ids)
            if "BiomAccRate" in table.columns
            else {}
        )
        for group_id in columns["Biomass"]:
            found = named(group_id, (group_names,))
            if found is None:
                continue
            container.add_group_sample(
                EcopathGroupSample(
                    group_name=found[0],
                    biomass_samples=columns["Biomass"][group_id],
                    pb_samples=columns["ProdBiom"][group_id],
                    qb_samples=columns["ConsBiom"][group_id],
                    ee_samples=columns["EcoEfficiency"][group_id],
                    ba_rate_samples=rates.get(group_id),
                )
            )

    if "EcopathDietCompSample" in tables:
        name = "EcopathDietCompSample"
        table = read_ewemdb_table(db_path, name)
        diets = _sample_columns(table, name, ["PredID", "PreyID"], "Diet", sample_ids)
        for link, fractions in diets.items():
            found = named(link, (group_names, group_names))
            if found is None:
                continue
            container.add_diet_sample(
                EcopathDietCompSample(
                    predator_name=found[0],
                    prey_name=found[1],
                    diet_fraction_samples=fractions,
                )
            )

    if "EcopathGroupCatchSample" in tables:
        name = "EcopathGroupCatchSample"
        table = read_ewemdb_table(db_path, name)
        keys = ["GroupID", "FleetID"]
        landings = _sample_columns(table, name, keys, "Landing", sample_ids)
        discards = (
            _sample_columns(table, name, keys, "Discards", sample_ids)
            if "Discards" in table.columns
            else {}
        )
        for catch, landed in landings.items():
            found = named(catch, (group_names, fleet_names))
            if found is None:
                continue
            container.add_catch_sample(
                EcopathGroupCatchSample(
                    group_name=found[0],
                    fleet_name=found[1],
                    catch_samples=landed,
                    discard_samples=discards.get(catch),
                )
            )

    if left_out:
        logger.warning(
            "The samples of %s name %d groups, links or catches the model does "
            "not have (ids %s); left out, as EwE leaves them",
            db_path,
            len(left_out),
            ", ".join(left_out[:5]) + (", ..." if len(left_out) > 5 else ""),
        )
    logger.info(
        "Loaded %d samples: %d groups, %d diet links, %d catches",
        container.n_replicates,
        len(container.group_samples),
        len(container.diet_samples),
        len(container.catch_samples),
    )
    return container

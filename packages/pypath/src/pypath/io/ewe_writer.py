"""EwE database writer for PyPath.

Export PyPath models back to native EwE format.

Functions:
- write_ewemdb(params, path, ...): Write an EwE database file from RpathParams
- export_model_to_ewe(model, path, ...): High-level export for Rpath/RpathParams
"""

from __future__ import annotations

import datetime
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pypath.core.constants import EWE_MISSING

if TYPE_CHECKING:
    from pypath.core.ecopath import Rpath
    from pypath.core.params import RpathParams
    from pypath.core.sampling import SampleContainer
    from pypath.io._access_writer import AccessWriter
    from pypath.io._csv_bundle_writer import CsvBundleWriter

logger = logging.getLogger(__name__)


def _datetime_to_excel_serial(dt: datetime.datetime | None = None) -> float | None:
    """Convert datetime to Excel serial date format.

    Excel stores dates as floats: number of days since 1900-01-01.
    Access REAL columns for dates expect this format.

    Parameters
    ----------
    dt : datetime.datetime, optional
        Datetime to convert. If None, returns None.

    Returns
    -------
    float or None
        Excel serial date (e.g., 45700.5 for noon on 2025-01-01), or None.
    """
    if dt is None:
        return None

    # Excel epoch: 1900-01-01. Note: Excel has a leap year bug on 1900,
    # but we use the standard interpretation for consistency.
    excel_epoch = datetime.datetime(1900, 1, 1)

    # Handle datetime vs date
    if isinstance(dt, datetime.date) and not isinstance(dt, datetime.datetime):
        dt = datetime.datetime.combine(dt, datetime.time())

    delta = dt - excel_epoch
    # Add 1 to match Excel's 1-based date system (1900-01-01 is day 1, not 0)
    # and 1 more for the leap year bug
    serial = delta.days + 2 + (delta.seconds / 86400.0)
    return serial


def _odbc_available() -> bool:
    try:
        from pypath.io._access_writer import _find_access_driver

        _find_access_driver()
        return True
    except (ImportError, RuntimeError):
        return False


def _rpath_to_params(model: "Rpath") -> "RpathParams":
    """Rebuild the parameters a balanced Rpath model can be solved from.

    Everything the balanced model holds comes back: the groups and their
    types, biomass, P/B and Q/B, the diets with their imports, the landings
    and discards of every fleet, the detritus fates, the detritus import,
    the biomass accumulation and the migration.

    EE is left for Ecopath to compute. With all four basic inputs entered a
    balance has nothing to solve, so a flow lost on the way would not show;
    EwE computes EE again in that case too (cEcoPathModel, EstimateWhat
    NotSet). P/Q is left out likewise: P/B and Q/B give it.

    Notes
    -----
    A balanced model does not hold the multi-stanza structure or the
    pedigree, and does not say which basic input was the unknown one. Pass
    the original RpathParams when they are available.
    """
    from pypath.core.params import create_rpath_params

    groups = [str(g) for g in model.Group.tolist()]
    # 0, 1, 2 or 3, or a mixotroph's share of primary production in between
    types = [int(t) if float(t).is_integer() else float(t) for t in model.type]
    n = len(groups)
    living = [i for i, t in enumerate(types) if t < 2]
    prey = [i for i, t in enumerate(types) if t < 3]
    pools = [i for i, t in enumerate(types) if t == 2]
    fleets = [i for i, t in enumerate(types) if t == 3]
    is_fleet = np.isin(np.arange(n), fleets)
    is_pool = np.isin(np.arange(n), pools)
    consumes = np.array([t < 1 for t in types])  # consumers and mixotrophs

    def held(name: str, shape: tuple) -> np.ndarray:
        values = np.asarray(getattr(model, name), dtype=float)
        if values.shape != shape:
            raise ValueError(
                f"The balanced model's {name} has shape {values.shape}, "
                f"expected {shape} for its {n} groups: it cannot be exported"
            )
        return values

    def of_groups(name: str) -> np.ndarray:
        """A value per group; a fleet has none."""
        return np.where(is_fleet, np.nan, held(name, (n,)))

    params = create_rpath_params(groups=groups, types=types)
    params.compat = getattr(model, "compat", "rpath")
    params.emig_rate_in_ecosim = bool(getattr(model, "emig_rate_in_ecosim", False))
    table = params.model

    table["Biomass"] = of_groups("Biomass")
    table["PB"] = np.where(is_pool, np.nan, of_groups("PB"))  # a pool's is derived
    table["QB"] = np.where(consumes, of_groups("QB"), np.nan)
    table["EE"] = np.nan
    table["ProdCons"] = np.nan
    table["BioAcc"] = of_groups("BA")  # a flow: a rate is already in it
    table["Unassim"] = of_groups("Unassim")
    det_input = np.asarray(getattr(model, "DetInput", np.zeros(0)), dtype=float)
    if len(det_input) == n:
        table["DetInput"] = np.where(is_pool, det_input, np.nan)
    for name in ("Immigration", "Emigration", "EmigRate"):
        if len(np.asarray(getattr(model, name, ()))) == n:  # absent on old models
            table[name] = of_groups(name)

    # Where each group's detritus, and each fleet's discards, go
    fate = held("DetFate", (n, len(pools)))
    for column, pool in enumerate(pools):
        table[groups[pool]] = fate[:, column]

    landings = held("Landings", (n, len(fleets)))
    discards = held("Discards", (n, len(fleets)))
    for gear, fleet in enumerate(fleets):
        table[groups[fleet]] = np.where(is_fleet, np.nan, landings[:, gear])
        table[f"{groups[fleet]}.disc"] = np.where(is_fleet, np.nan, discards[:, gear])

    # The diet: a row per group and the import, a column per living group.
    # Ecopath holds a mixotroph's diet scaled by the part of it that feeds
    # (1 - type) and scales the entered diet again at the next balance.
    diet = held("DC", (n + 1, len(living))).copy()
    for column, group in enumerate(living):
        if 0 < types[group] < 1:
            diet[:, column] /= 1.0 - types[group]
    params.diet[[groups[i] for i in living]] = diet[prey + [n], :]

    return params


def export_model_to_ewe(
    model: "Rpath | RpathParams",
    path: str,
    *,
    params: "RpathParams | None" = None,
    scenarios: list[Any] | None = None,
    ecospace: Any | None = None,
    mpa_config: Any | None = None,
    timeseries: Any | None = None,
    mediation: Any | None = None,
    taxonomy: Any | None = None,
    value_chain: Any | None = None,
    backend: str = "access",
    scenario_id: int = 1,
    source_db: str | None = None,
) -> None:
    """Export a PyPath model to EwE format.

    Parameters
    ----------
    model : Rpath or RpathParams
        Model to export. A balanced ``Rpath`` given without ``params`` is
        exported with everything it holds (groups, basic inputs, diets,
        catches, detritus fates, migration) and EE left for Ecopath to
        compute; its multi-stanza structure and pedigree are not on it.
    path : str
        Output file path.
    params : RpathParams, optional
        Original parameter object for faithful export when ``model`` is Rpath.
    backend : str
        "access" (native .eweaccdb), "auto", or "csv".
    """
    from pypath.core.ecopath import Rpath
    from pypath.core.params import RpathParams

    if isinstance(model, RpathParams):
        resolved_params = model
    elif isinstance(model, Rpath):
        if params is not None:
            resolved_params = params
        else:
            logger.warning(
                "Exporting a balanced model without its parameters: its "
                "multi-stanza structure and pedigree are not on it and are "
                "not exported. Pass the original parameters as params= to "
                "export them."
            )
            resolved_params = _rpath_to_params(model)
    else:
        raise TypeError("model must be an Rpath or RpathParams instance")

    out_path = str(Path(path).resolve())
    if backend == "access" and not out_path.lower().endswith(".eweaccdb"):
        raise ValueError(
            "Native Access export requires an output path ending with '.eweaccdb'."
        )

    if backend == "access" and not _odbc_available():
        raise RuntimeError(
            "Native EwE export requires a Microsoft Access ODBC driver. "
            "Install the Access Database Engine, or use backend='csv'."
        )

    write_ewemdb(
        resolved_params,
        out_path,
        scenarios=scenarios,
        ecospace=ecospace,
        mpa_config=mpa_config,
        timeseries=timeseries,
        mediation=mediation,
        taxonomy=taxonomy,
        value_chain=value_chain,
        backend=backend,
        scenario_id=scenario_id,
        source_db=source_db,
    )


def write_ewemdb(
    params: "RpathParams",
    path: str,
    *,
    scenarios: list[Any] | None = None,
    ecospace: Any | None = None,
    mpa_config: Any | None = None,
    timeseries: Any | None = None,
    mediation: Any | None = None,
    taxonomy: Any | None = None,
    value_chain: Any | None = None,
    backend: str = "auto",
    scenario_id: int = 1,
    source_db: str | None = None,
) -> None:
    """Write an EwE database file from PyPath model parameters.

    Parameters
    ----------
    params : RpathParams
        Ecopath model parameters.
    path : str
        Output file path.
    scenarios : list of RsimScenario, optional
        Ecosim scenarios to include.
    ecospace : EcospaceParams or EcospaceReadResult, optional
        Ecospace spatial parameters.
    mpa_config : MPAConfig, optional
        Protected-area zones to include. Written to a CSV bundle only, in
        columns of PyPath's own (a zone is patches of PyPath's grid), for
        ``read_mpa_config`` to read back; left out of an Access database
        with a warning.
    timeseries : EweTimeSeriesCollection, optional
        Time series data to include.
    mediation : MediationCollection, optional
        Mediation shapes and link assignments to include. Written to a CSV
        bundle only, in columns of PyPath's own, for ``read_mediation`` to
        read back; left out of an Access database with a warning.
    taxonomy : TaxonomyData, optional
        Taxonomy species records and group assignments to include.
    value_chain : ValueChainData, optional
        Value chain economics data (21 c-prefix tables) to include.
    backend : str
        "auto" (detect ODBC), "access" (require ODBC), or "csv" (CSV bundle).
    scenario_id : int
        ScenarioID for all tables (default 1).
    source_db : str, optional
        Path to an existing EwE database to use as template. The file is
        copied and its data tables are cleared then re-populated. This
        preserves all EwE system tables so the output is recognized as a
        native EwE database. **Recommended for Access backend.**
    """
    if params.model is None or len(params.model) == 0:
        raise ValueError("Cannot export empty model (params.model is empty)")

    path = str(Path(path).resolve())

    if backend == "auto":
        backend = "access" if _odbc_available() else "csv"
        logger.info("Auto-detected backend: %s", backend)

    if backend == "access":
        from pypath.io._access_writer import AccessWriter

        writer: AccessWriter | CsvBundleWriter = AccessWriter(
            params, path, scenario_id=scenario_id, source_db=source_db
        )
    elif backend == "csv":
        from pypath.io._csv_bundle_writer import CsvBundleWriter

        writer = CsvBundleWriter(params, path, scenario_id=scenario_id)
    else:
        raise ValueError(
            f"Unknown backend: {backend!r}. Use 'auto', 'access', or 'csv'."
        )

    try:
        writer.write_ecopath()
        writer.write_ecosim(scenarios)
        writer.write_ecospace(ecospace)
        writer.write_mpa(mpa_config)
        writer.write_timeseries(timeseries)
        writer.write_mediation(mediation)
        writer.write_taxonomy(taxonomy)
        writer.write_value_chain(value_chain)
        writer.close()
    except Exception:
        import os

        # Close connection first (Access writer holds a file lock)
        conn = getattr(writer, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception as error:
                logger.debug("The connection did not close: %s", error)
            setattr(writer, "_conn", None)
        tmp = getattr(writer, "_tmp_path", None)
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


# EwE's mark for a value a sample does not give
_NOT_GIVEN = float(EWE_MISSING)


def _sample_value(samples, replicate: int) -> float:
    """A replicate's value as a sample table of EwE holds it.

    -9999 where the container holds none (no such array, or NaN, PyPath's
    mark for a parameter the balance finds). When EwE loads a sample it
    takes every value above -9999 as an input of the model, 0 included, and
    its loader fails on an empty cell.
    """
    if samples is None:
        return _NOT_GIVEN
    value = float(samples[replicate])
    return _NOT_GIVEN if np.isnan(value) else value


def write_ewe_samples(
    sample_container: "SampleContainer",
    db_path: str | Path,
    model_id: int = 1,
    sample_id: int | None = None,
    truncate: bool = False,
) -> int:
    """Export sampling data to an EwE database.

    Parameters
    ----------
    sample_container : SampleContainer
        Sampling container with group, diet, and catch samples.
    db_path : str | Path
        Path to .eweaccdb database file.
    model_id : int
        Model ID in database (default 1). Used only for metadata.
    sample_id : int, optional
        Sample ID to assign. If None, generates a new one (max existing + 1).
    truncate : bool
        If True, delete all existing samples before writing (default False).

    Returns
    -------
    int
        The starting sample_id assigned to the first replicate.

    Raises
    ------
    FileNotFoundError
        If database file not found.
    RuntimeError
        If pyodbc or Access driver is unavailable.
    ValueError
        If sample_container is empty or has inconsistent replicate counts.

    Notes
    -----
    Creates n_replicates rows in EcopathSample, with one row per group/diet/catch
    link in the corresponding detail tables. For example:
    - n_replicates=100: 100 EcopathSample rows + (100 × n_groups) EcopathGroupSample rows

    What the container does not hold is written as -9999, EwE's mark for
    "not given": a parameter that is NaN (the balance's to find), a group's
    biomass accumulation and its diet import, and the accumulation rate
    and the discards where the samples have none. When EwE loads a sample
    it keeps the model's own value there. A diet link that is not given in
    a replicate gets no row.

    The samples carry a hash of PyPath's own. EwE compares a sample's hash
    with that of the model, and when the model is saved it offers to delete
    the samples that do not match.
    """
    from pypath.io.ewemdb import list_ewemdb_tables, read_ewemdb_table

    # Validate inputs before touching the database driver, so bad input is
    # reported the same way whether or not pyodbc is installed.
    if not sample_container.group_samples and not sample_container.diet_samples:
        raise ValueError("SampleContainer must have at least group or diet samples")

    n_replicates = sample_container.n_replicates
    if n_replicates <= 0:
        raise ValueError("SampleContainer must have n_replicates > 0")

    db_path = str(Path(db_path).resolve())
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    try:
        import pyodbc
    except ImportError as e:
        raise RuntimeError(
            "write_ewe_samples requires pyodbc. "
            "Install pyodbc or use a different export backend."
        ) from e

    # Find Access driver
    try:
        from pypath.io._access_writer import _find_access_driver

        driver = _find_access_driver()
    except RuntimeError as e:
        raise RuntimeError(f"Cannot access EwE database: {e}") from e

    # Connect to database
    conn_str = f"DRIVER={{{driver}}};DBQ={db_path};"
    try:
        conn = pyodbc.connect(conn_str)
        conn.autocommit = True
        cursor = conn.cursor()
    except pyodbc.Error as e:
        raise RuntimeError(f"Failed to connect to database: {e}") from e

    try:
        # Read group and fleet ID mappings
        group_name_to_id = {}
        fleet_name_to_id = {}
        tables = list_ewemdb_tables(db_path)

        if "EcopathGroup" in tables:
            try:
                group_df = read_ewemdb_table(db_path, "EcopathGroup")
                if group_df is not None:
                    for _, row in group_df.iterrows():
                        gid = int(row.get("GroupID", 0))
                        gname = str(row.get("GroupName", ""))
                        if gid > 0 and gname:
                            group_name_to_id[gname] = gid
            except Exception as e:
                logger.warning("Could not read EcopathGroup table: %s", e)

        if "EcopathFleet" in tables:
            try:
                fleet_df = read_ewemdb_table(db_path, "EcopathFleet")
                if fleet_df is not None:
                    for _, row in fleet_df.iterrows():
                        fid = int(row.get("FleetID", 0))
                        fname = str(row.get("FleetName", ""))
                        if fid > 0 and fname:
                            fleet_name_to_id[fname] = fid
            except Exception as e:
                logger.warning("Could not read EcopathFleet table: %s", e)

        # Determine starting sample_id if not provided
        if sample_id is None:
            if "EcopathSample" in tables:
                try:
                    sample_df = read_ewemdb_table(db_path, "EcopathSample")
                    if sample_df is not None and len(sample_df) > 0:
                        sample_id = int(sample_df["SampleID"].max()) + 1
                    else:
                        sample_id = 1
                except Exception:
                    sample_id = 1
            else:
                sample_id = 1

        starting_sample_id = sample_id

        # Truncate existing samples if requested
        if truncate:
            for table in [
                "EcopathGroupCatchSample",
                "EcopathDietCompSample",
                "EcopathGroupSample",
                "EcopathSample",
            ]:
                if table in tables:
                    try:
                        cursor.execute(f"DELETE FROM [{table}]")
                        logger.debug("Cleared table: %s", table)
                    except pyodbc.Error as e:
                        logger.warning("Could not clear table %s: %s", table, e)

        # SQL templates for batch inserts
        sql_sample = (
            "INSERT INTO [EcopathSample] "
            "(SampleID, Hash, Source, Generated, Rating, SS) "
            "VALUES (?, ?, ?, ?, ?, ?)"
        )
        sql_group = (
            "INSERT INTO [EcopathGroupSample] "
            "(SampleID, GroupID, Biomass, ProdBiom, ConsBiom, "
            "EcoEfficiency, BiomAcc, ImpVar, BiomAccRate) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        sql_diet = (
            "INSERT INTO [EcopathDietCompSample] "
            "(SampleID, PredID, PreyID, Diet) "
            "VALUES (?, ?, ?, ?)"
        )
        sql_catch = (
            "INSERT INTO [EcopathGroupCatchSample] "
            "(SampleID, GroupID, FleetID, Landing, Discards) "
            "VALUES (?, ?, ?, ?, ?)"
        )

        total_sample_rows = 0
        total_group_rows = 0
        total_diet_rows = 0
        total_catch_rows = 0

        # Loop through replicates: each replicate gets its own SampleID
        for i in range(n_replicates):
            current_sample_id = starting_sample_id + i

            # Create metadata record for this replicate
            hash_val = hashlib.md5(
                f"{current_sample_id}_{i}_{len(sample_container.group_samples)}".encode()
            ).hexdigest()
            generated = _datetime_to_excel_serial(datetime.datetime.now())

            sample_row = (current_sample_id, hash_val, "PyPath", generated, 0.0, 0.0)
            try:
                cursor.execute(sql_sample, sample_row)
                total_sample_rows += 1
                logger.debug(
                    "Inserted EcopathSample record (SampleID=%d, replicate=%d)",
                    current_sample_id,
                    i,
                )
            except pyodbc.Error as e:
                logger.error(
                    "Failed to insert EcopathSample for replicate %d: %s", i, e
                )
                raise

            # Insert group samples for this replicate
            for group_name, group_sample in sample_container.group_samples.items():
                group_id = group_name_to_id.get(group_name)
                if group_id is None:
                    logger.warning("Unknown group name: %s", group_name)
                    continue

                row = (
                    current_sample_id,
                    group_id,
                    _sample_value(group_sample.biomass_samples, i),
                    _sample_value(group_sample.pb_samples, i),
                    _sample_value(group_sample.qb_samples, i),
                    _sample_value(group_sample.ee_samples, i),
                    _NOT_GIVEN,  # BiomAcc
                    _NOT_GIVEN,  # ImpVar
                    _sample_value(
                        getattr(group_sample, "ba_rate_samples", None), i
                    ),  # BiomAccRate
                )
                try:
                    cursor.execute(sql_group, row)
                    total_group_rows += 1
                except pyodbc.Error as e:
                    logger.error(
                        "Failed to insert EcopathGroupSample (SampleID=%d, GroupID=%d): %s",
                        current_sample_id,
                        group_id,
                        e,
                    )
                    raise

            # Insert diet samples for this replicate
            for (
                pred_name,
                prey_name,
            ), diet_sample in sample_container.diet_samples.items():
                pred_id = group_name_to_id.get(pred_name)
                prey_id = group_name_to_id.get(prey_name)
                if pred_id is None:
                    logger.warning("Unknown predator name: %s", pred_name)
                    continue
                if prey_id is None:
                    logger.warning("Unknown prey name: %s", prey_name)
                    continue

                fraction = _sample_value(diet_sample.diet_fraction_samples, i)
                if fraction == _NOT_GIVEN:
                    continue  # a link the sample does not give has no row
                row = (current_sample_id, pred_id, prey_id, fraction)
                try:
                    cursor.execute(sql_diet, row)
                    total_diet_rows += 1
                except pyodbc.Error as e:
                    logger.error(
                        "Failed to insert EcopathDietCompSample (SampleID=%d, PredID=%d, PreyID=%d): %s",
                        current_sample_id,
                        pred_id,
                        prey_id,
                        e,
                    )
                    raise

            # Insert catch samples for this replicate
            for (
                group_name,
                fleet_name,
            ), catch_sample in sample_container.catch_samples.items():
                group_id = group_name_to_id.get(group_name)
                fleet_id = fleet_name_to_id.get(fleet_name)
                if group_id is None:
                    logger.warning("Unknown group name: %s", group_name)
                    continue
                if fleet_id is None:
                    logger.warning("Unknown fleet name: %s", fleet_name)
                    continue

                row = (
                    current_sample_id,
                    group_id,
                    fleet_id,
                    _sample_value(catch_sample.catch_samples, i),
                    _sample_value(getattr(catch_sample, "discard_samples", None), i),
                )
                try:
                    cursor.execute(sql_catch, row)
                    total_catch_rows += 1
                except pyodbc.Error as e:
                    logger.error(
                        "Failed to insert EcopathGroupCatchSample (SampleID=%d, GroupID=%d, FleetID=%d): %s",
                        current_sample_id,
                        group_id,
                        fleet_id,
                        e,
                    )
                    raise

        logger.info(
            "Wrote %d samples: %d EcopathSample + %d group + %d diet + %d catch rows",
            n_replicates,
            total_sample_rows,
            total_group_rows,
            total_diet_rows,
            total_catch_rows,
        )
        return starting_sample_id

    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception as error:
                logger.debug("The connection did not close: %s", error)
